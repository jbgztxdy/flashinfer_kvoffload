"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from dataclasses import dataclass
import functools
from typing import List, Literal, Optional, Tuple, Union, overload

import torch

from ..api_logging import flashinfer_api
from ..jit import gen_batch_mla_module, gen_trtllm_gen_fmha_module, setup_cubin_loader
from ..jit.mla import gen_mla_module
from ..utils import (
    MaskMode,
    _check_block_tables_shape,
    check_shape_dtype_device,
    determine_mla_backend,
    device_support_pdl,
    get_compute_capability,
    get_device_sm_count,
    log2e,
)
from ..xqa import xqa_mla


def _check_cutlass_shape(q_nope_pe, ckv_kpe_cache, kv_len, page_table):
    if q_nope_pe.ndim != 3:
        raise ValueError(f"Expected q_nope_pe.ndim == 3, got {q_nope_pe.ndim}")
    if ckv_kpe_cache.ndim != 3:
        raise ValueError(f"Expected ckv_kpe_cache.ndim == 3, got {ckv_kpe_cache.ndim}")
    if kv_len.ndim != 1:
        raise ValueError(f"Expected kv_len.ndim == 1, got {kv_len.ndim}")
    if page_table.ndim != 2:
        raise ValueError(f"Expected page_table.ndim == 2, got {page_table.ndim}")
    B_q, H, D_q = q_nope_pe.shape
    D_ckv = ckv_kpe_cache.shape[2]
    if H != 128:
        raise ValueError(f"Expected 128 heads for q_nope_pe, got {H}")
    if D_q != D_ckv or D_q != 576:
        raise ValueError(
            f"Expected head dim 576 for q_nope_pe and ckv_kpe_cache, got {D_q} and {D_ckv}"
        )
    B_block_table, block_num = page_table.shape
    block_size = ckv_kpe_cache.shape[1]
    if B_q != B_block_table:
        raise ValueError(
            f"Expected batch size {B_q} for q_nope_pe and block_table, got {B_q} and {B_block_table}"
        )
    if block_num % (128 / block_size) != 0:
        raise ValueError(
            f"Expected block_num % (128 / block_size) == 0, got {block_num=} and {block_size=}"
        )


@dataclass(frozen=True)
class MLAHeadDimensions:
    """
    The dimensions of a single MLA head.

    Args:
        qk_nope_head_dim (int): The number of input channels without positional information in non-absorb mode.
        qk_rope_head_dim (int): The number of channels carrying positional information for both absorb and non-absorb modes.
        v_head_dim (int): The number of value channels, which is also the output head dimension in non-absorb mode.
        kv_lora_rank (int): The dimension of the compressed key-value representation across heads.
    """

    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_lora_rank: int


deepseek_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=512,
)

smaller_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=256,
)

supported_mla_head_dimensions = [deepseek_mla_dimensions, smaller_mla_dimensions]


@dataclass(frozen=True)
class MLALayerDimensions:
    """
    The dimensions of an MLA layer.

    Args:
        head_dimensions (MLAHeadDimensions): The dimensions of a single MLA head.
        num_heads (int): The number of heads in the MLA layer.
    """

    head_dimensions: MLAHeadDimensions
    num_heads: int


supported_mla_layer_dimensions = [
    MLALayerDimensions(
        head_dimensions=deepseek_mla_dimensions, num_heads=128
    ),  # DSR1 dimensions
    MLALayerDimensions(
        head_dimensions=deepseek_mla_dimensions, num_heads=64
    ),  # GLM-5 dimensions
    MLALayerDimensions(
        head_dimensions=smaller_mla_dimensions, num_heads=32
    ),  # Smaller model dimensions
]


def _check_trtllm_gen_mla_shape(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    sparse_mla_top_k: int,
    page_table: torch.Tensor,
    page_size: int,
    uses_shared_paged_kv_idx: bool = True,
) -> torch.Tensor:
    if query.ndim != 4:
        raise ValueError(f"Expected query.ndim == 4, got {query.ndim}")

    # Support both 3D and 4D kv_cache for backward compatibility
    if kv_cache.ndim == 3:
        # [num_pages, page_size, head_dim_ckv + head_dim_kpe] -> [num_pages, 1, page_size, head_dim_ckv + head_dim_kpe]
        kv_cache = kv_cache.unsqueeze(1)
    elif kv_cache.ndim != 4:
        raise ValueError(f"Expected kv_cache.ndim == 3 or 4, got {kv_cache.ndim}")

    is_deepseek_dimensions = (
        kv_lora_rank == deepseek_mla_dimensions.kv_lora_rank
        and qk_rope_head_dim == deepseek_mla_dimensions.qk_rope_head_dim
    )
    is_smaller_mla_dimensions = (
        kv_lora_rank == smaller_mla_dimensions.kv_lora_rank
        and qk_rope_head_dim == smaller_mla_dimensions.qk_rope_head_dim
    )
    if not (is_deepseek_dimensions or is_smaller_mla_dimensions):
        raise ValueError(
            f"Unsupported MLA dimensions, got kv_lora_rank={kv_lora_rank} and qk_rope_head_dim={qk_rope_head_dim}, supported dimensions are: {supported_mla_head_dimensions}"
        )

    num_seqs, num_tokens, _, qk_head_dim = query.shape
    ckv_dim = kv_cache.shape[3]
    expected_qk_head_dim = kv_lora_rank + qk_rope_head_dim
    if qk_head_dim != expected_qk_head_dim or ckv_dim != expected_qk_head_dim:
        raise ValueError(
            f"Expected head dim {expected_qk_head_dim} for query and kv_cache, got {qk_head_dim} and {ckv_dim}"
        )

    if sparse_mla_top_k > 0:
        page_table_shape = page_table.shape
        if page_table_shape != (num_seqs, num_tokens, sparse_mla_top_k):
            raise ValueError(
                f"Expected page_table.shape == (num_seqs, num_tokens, sparse_mla_top_k), got {page_table_shape}"
            )
    else:
        _check_block_tables_shape(page_table, uses_shared_paged_kv_idx)
        B_block_table = page_table.shape[0]
        block_num = page_table.shape[-1]
        block_size = page_size
        if num_seqs != B_block_table:
            raise ValueError(
                f"Expected batch size {num_seqs} for query and block_table, got {num_seqs} and {B_block_table}"
            )
        if block_num % (128 / block_size) != 0:
            raise ValueError(
                f"Expected block_num % (128 / block_size) == 0, got {block_num=} and {block_size=}"
            )

    return kv_cache


@functools.cache
def get_trtllm_gen_fmha_module():
    mod = gen_trtllm_gen_fmha_module()
    op = mod.build_and_load()
    setup_cubin_loader(mod.get_library_path())
    return op


@functools.cache
def get_mla_module():
    return gen_mla_module().build_and_load()


@functools.cache
def get_batch_mla_module(backend, *args, host_prefetch=False):
    return gen_batch_mla_module(
        backend, *args, host_prefetch=host_prefetch
    ).build_and_load()


_SHARED_HOST_STORES = {}


class BatchMLAPagedAttentionWrapper:
    r"""Wrapper class for MLA (`Multi-head Latent Attention <https://arxiv.org/abs/2405.04434>`_)
    PagedAttention on DeepSeek models. This kernel can be used in decode, and incremental prefill
    and should be used together with `Matrix Absorption trick
    <https://github.com/madsys-dev/deepseekv2-profile/blob/main/workspace/blog/optimizing-mla.md>`_:
    where :math:`W_{UQ}` is absorbed with :math:`W_{UK}`, and :math:`W_{UV}` is
    absorbed with :math:`W_{O}`.
    For MLA attention without Matrix Absorption (``head_dim_qk=192`` and ``head_dim_vo=128``, which is
    used in prefilling self-attention stage), please use
    :class:`flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper`.

    More information about The Paged KV-Cache layout in MLA is explained in our tutorial
    :ref:`MLA Page Layout <mla-page-layout>`.

    For more details about the MLA computation, Matrix Absorption and FlashInfer's MLA implementation,
    please refer to our `blog post <http://flashinfer.ai/2025/02/10/flashinfer-deepseek-mla.html>`_.

    Example
    -------
    >>> import torch
    >>> import flashinfer
    >>> num_local_heads = 128
    >>> batch_size = 114
    >>> head_dim_ckv = 512
    >>> head_dim_kpe = 64
    >>> page_size = 1
    >>> mla_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
    ...     torch.empty(128 * 1024 * 1024, dtype=torch.int8).to(0),
    ...     backend="fa2"
    ... )
    >>> q_indptr = torch.arange(0, batch_size + 1).to(0).int() # for decode, each query length is 1
    >>> kv_lens = torch.full((batch_size,), 999, dtype=torch.int32).to(0)
    >>> kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * 999
    >>> kv_indices = torch.arange(0, batch_size * 999).to(0).int()
    >>> q_nope = torch.randn(
    ...     batch_size * 1, num_local_heads, head_dim_ckv, dtype=torch.bfloat16, device="cuda"
    ... )
    >>> q_pe = torch.zeros(
    ...     batch_size * 1, num_local_heads, head_dim_kpe, dtype=torch.bfloat16, device="cuda"
    ... )
    >>> ckv = torch.randn(
    ...     batch_size * 999, 1, head_dim_ckv, dtype=torch.bfloat16, device="cuda"
    ... )
    >>> kpe = torch.zeros(
    ...     batch_size * 999, 1, head_dim_kpe, dtype=torch.bfloat16, device="cuda"
    ... )
    >>> sm_scale = 1.0 / ((128 + 64) ** 0.5)  # use head dimension before matrix absorption
    >>> mla_wrapper.plan(
    ...     q_indptr,
    ...     kv_indptr,
    ...     kv_indices,
    ...     kv_lens,
    ...     num_local_heads,
    ...     head_dim_ckv,
    ...     head_dim_kpe,
    ...     page_size,
    ...     False,  # causal
    ...     sm_scale,
    ...     q_nope.dtype,
    ...     ckv.dtype,
    ... )
    >>> o = mla_wrapper.run(q_nope, q_pe, ckv, kpe, return_lse=False)
    >>> o.shape
    torch.Size([114, 128, 512])
    """

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        use_cuda_graph: bool = False,
        qo_indptr: Optional[torch.Tensor] = None,
        kv_indptr: Optional[torch.Tensor] = None,
        kv_indices: Optional[torch.Tensor] = None,
        kv_len_arr: Optional[torch.Tensor] = None,
        backend: str = "auto",
    ) -> None:
        r"""Constructor for BatchMLAPagedAttentionWrapper.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The user reserved workspace buffer used to store intermediate attention results in
            split-k algorithm. The recommended size is 128MB, the device of the workspace buffer
            should be the same as the device of the input tensors.
        use_cuda_graph : bool, optional
            Whether to enable CUDA graph capture for the prefill kernels, if enabled, the
            auxiliary data structures will be stored in provided buffers. The ``batch_size``
            cannot change during the lifecycle of this wrapper when CUDAGraph is enabled.
        qo_indptr_buf : Optional[torch.Tensor]
            The user reserved buffer to store the ``qo_indptr`` array, the size of the buffer
            should be ``[batch_size + 1]``.
            This argument is only effective when ``use_cuda_graph`` is ``True``.
        kv_indptr_buf : Optional[torch.Tensor]
            The user reserved buffer to store the ``kv_indptr`` array, the size of the buffer
            should be ``[batch_size + 1]``.
            This argument is only effective when ``use_cuda_graph`` is ``True``.
        kv_indices_buf : Optional[torch.Tensor]
            The user reserved buffer to store the ``kv_indices`` array.
            This argument is only effective when ``use_cuda_graph`` is ``True``.
        kv_len_arr_buf : Optional[torch.Tensor]
            The user reserved buffer to store the ``kv_len_arr`` array, the size of the buffer
            should be ``[batch_size]``.
            This argument is only effective when ``use_cuda_graph`` is ``True``.
        backend : str
            The implementation backend, could be ``auto``/``fa2`` or ``fa3``. Defaults to ``auto``.
            If set to ``auto``, the function will automatically choose the backend based on the
            device architecture and kernel availability. If ``cutlass`` is provided, the MLA
            kernels will be generated by CUTLASS and only float_workspace_buffer is required and
            other arguments are ignored.
        """
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._host_prefetch_module = None
        self._host_prefetch_buffer = None
        self._host_prefetch_state = None
        self._host_batch_buffers = None
        self._host_batch_shape = None
        self._host_cache = None
        # Rows of HBM staging for deduplicated Host pages; defaults to half the selected pages.
        self.host_staging_rows: Optional[int] = None
        self.host_cache_only = False
        self._host_prepared = False
        # CTAs copying Host pages before they join attention; 8-12 performed alike on A100.
        self.host_fetch_ctas = 8
        # Smallest Host item of a split (small-batch) row: 64 suits PCIe; faster far tiers such
        # as a peer GPU over NVLink want items near the HBM chunk length (see the kernel).
        self.host_item_entries = 64
        # False keeps a split row's Host entries in its chunks instead of separate items.
        self.host_split = True
        # False reads uncached Host pages in place instead of staging them (see the kernel's
        # MLAHostBatchParams::stage): better when the far tier is about as fast as compute.
        self.host_stage = True

        if backend == "cutlass":
            self._backend = backend
            return

        self._int_workspace_buffer = torch.empty(
            (8 * 1024 * 1024,), dtype=torch.uint8, device=self.device
        )
        self._pin_memory_int_workspace_buffer = torch.empty(
            self._int_workspace_buffer.shape,
            dtype=self._int_workspace_buffer.dtype,
            pin_memory=True,
            device="cpu",
        )
        self._use_cuda_graph = use_cuda_graph
        self._qo_indptr_buf = qo_indptr
        self._kv_indptr_buf = kv_indptr
        self._kv_indices_buf = kv_indices
        self._kv_len_arr_buf = kv_len_arr
        if backend == "auto":
            self._backend = determine_mla_backend(self.device)
        else:
            self._backend = backend

    @flashinfer_api
    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_len_arr: torch.Tensor,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        use_profiler: bool = False,
    ) -> None:
        r"""Plan the MLA attention computation.

        Parameters
        ----------
        qo_indptr : torch.IntTensor
            The indptr of the query/output tensor, shape: ``[batch_size + 1]``.
            For decoding attention, the length of each query is 1, and the content
            of the tensor should be ``[0, 1, 2, ..., batch_size]``.
        kv_indptr : torch.IntTensor
            The indptr of the paged kv-cache, shape: ``[batch_size + 1]``.
        kv_indices : torch.IntTensor
            The page indices of the paged kv-cache, shape: ``[kv_indptr[-1]]`` or larger.
        kv_len_arr : torch.IntTensor
            The query length of each request, shape: ``[batch_size]``.
        num_heads : int
            The number of heads in query/output tensor.
        head_dim_ckv : int
            The head dimension of compressed-kv.
        head_dim_kpe : int
            The head dimension for rope k-cache.
        page_size : int
            The page size of the paged kv-cache.
        causal : bool
            Whether to use causal attention.
        sm_scale : float
            The scale factor for softmax operation.
        q_data_type : torch.dtype
            The data type of the query tensor.
        kv_data_type : torch.dtype
            The data type of the kv-cache tensor.
        use_profiler : bool, optional
            Whether to enable intra-kernel profiler, default is False.
        """
        self._module_args = (
            q_data_type,
            kv_data_type,
            q_data_type,
            qo_indptr.dtype,
            head_dim_ckv,
            head_dim_kpe,
            use_profiler,
        )
        self._cached_module = get_batch_mla_module(self._backend, *self._module_args)
        self._host_prefetch_module = None
        qo_indptr_host = qo_indptr.to("cpu")
        kv_indptr_host = kv_indptr.to("cpu")
        kv_len_arr_host = kv_len_arr.to("cpu")

        if self._use_cuda_graph:
            self._qo_indptr_buf.copy_(qo_indptr, non_blocking=True)
            self._kv_indptr_buf.copy_(kv_indptr, non_blocking=True)
            self._kv_indices_buf[: len(kv_indices)].copy_(kv_indices, non_blocking=True)
            self._kv_len_arr_buf.copy_(kv_len_arr, non_blocking=True)
        else:
            self._qo_indptr_buf = qo_indptr.to(self.device, non_blocking=True)
            self._kv_indptr_buf = kv_indptr.to(self.device, non_blocking=True)
            self._kv_indices_buf = kv_indices.to(self.device, non_blocking=True)
            self._kv_len_arr_buf = kv_len_arr.to(self.device, non_blocking=True)
        self._causal = causal
        self._page_size = page_size
        self._sm_scale = sm_scale
        self._use_profiler = use_profiler
        self._host_prefetch_shape = (
            qo_indptr_host.tolist() == [0, 1]
            and kv_indptr_host.tolist() == [0, 2048]
            and kv_len_arr_host.tolist() == [2048]
            and num_heads == 64
            and head_dim_ckv == 512
            and head_dim_kpe == 64
            and qo_indptr.dtype == torch.int32
        )
        rows = len(qo_indptr_host) - 1
        # The batched Host path takes one query per row, e.g. each MTP token with its own top-k.
        self._host_batch_shape = (
            (rows, int(kv_indptr_host[-1]), int(kv_len_arr_host.max()))
            if rows > 0
            and torch.equal(qo_indptr_host, torch.arange(rows + 1, dtype=qo_indptr_host.dtype))
            and torch.equal(kv_len_arr_host, kv_indptr_host[1:] - kv_indptr_host[:-1])
            and num_heads % 64 == 0
            and head_dim_ckv == 512
            and head_dim_kpe == 64
            and kv_indptr.dtype == torch.int32
            and kv_indices.dtype == torch.int32
            else None
        )
        if (
            self._host_prefetch_buffer is not None
            and self._host_prefetch_buffer.dtype != kv_data_type
        ):
            self._host_prefetch_buffer = None
            self._host_prefetch_state = None

        self._plan_info = self._cached_module.plan(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._pin_memory_int_workspace_buffer,
            qo_indptr_host,
            kv_indptr_host,
            kv_len_arr_host,
            num_heads,
            head_dim_ckv,  # head_dim_o
            causal,
        )

    @overload
    def run(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        host_page_start: Optional[int] = None,
    ) -> torch.Tensor: ...

    @overload
    def run(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        host_page_start: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    @flashinfer_api
    def run(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        profiler_buffer: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        return_lse_base_on_e: bool = False,
        host_page_start: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Run the MLA attention computation.

        Parameters
        ----------
        q_nope : torch.Tensor
            The query tensor without rope, shape: ``[batch_size, num_heads, head_dim_ckv]``.
        q_pe : torch.Tensor
            The rope part of the query tensor, shape: ``[batch_size, num_heads, head_dim_kpe]``.
        ckv_cache : torch.Tensor
            The compressed kv-cache tensor (without rope), shape: ``[num_pages, page_size, head_dim_ckv]``.
            ``head_dim_ckv`` is 512 in DeepSeek v2/v3 models.
        kpe_cache : torch.Tensor
            The rope part of the kv-cache tensor, shape: ``[num_pages, page_size, head_dim_kpe]``.
            ``head_dim_kpe`` is 64 in DeepSeek v2/v3 models.
        out : Optional[torch.Tensor]
            The output tensor, if not provided, will be allocated internally.
        lse : Optional[torch.Tensor]
            The log-sum-exp of attention logits, if not provided, will be allocated internally.
        return_lse : bool, optional
            Whether to return the log-sum-exp value, default is False.
        profiler_buffer : Optional[torch.Tensor]
            The buffer to store the profiler data.
        kv_len : Optional[torch.Tensor]
            The query length of each request, shape: ``[batch_size]``. Required when ``backend`` is ``cutlass``.
        page_table : Optional[torch.Tensor]
            The page table of the paged kv-cache, shape: ``[batch_size, num_pages]``. Required when ``backend`` is ``cutlass``.
        host_page_start : Optional[int]
            Enable in-kernel Host prefetch for FA2 sparse decode. Pages at or above
            this boundary must reside in mapped pinned Host memory. This path
            requires one noncausal query, 64 heads, rank 512, RoPE 64, page size 1,
            and 2048 selected pages, using matching BF16 or FP16 inputs on a GPU
            with at least 108 SMs. Host computing CTAs read rows directly into
            shared memory in segments, overlapping QK with subsequent reads
            and local attention. The same kernel merges partial outputs.
            Internal HBM scratch holds partial attention outputs, with capacity
            5.25 MiB plus 32 KiB of synchronization state.
            Call once before CUDA Graph capture to compile and allocate buffers.
            Calls using the same wrapper must not execute concurrently.

            Other shapes with one query per row (``qo_indptr = arange``), a
            multiple of 64 heads and page size 1 use the batched Host path: the
            batch deduplicates its Host pages into HBM staging rows
            (``host_staging_rows``, default half of the selected pages; pages
            beyond it are read directly), ``host_fetch_ctas`` CTAs copy them over
            PCIe while the other CTAs run attention on HBM pages first, all in one
            cooperative kernel. It requires ``ckv_cache`` and ``kpe_cache`` to be
            views of one ``[num_pages, 1, 576]`` cache and keeps a 4-byte slot per
            Host page.
        """
        if host_page_start is not None and self._backend != "fa2":
            raise ValueError("Host overlap requires the FA2 backend")
        if self._backend == "cutlass":
            if return_lse:
                raise ValueError("return_lse does not support cutlass backend for now.")
            if profiler_buffer is not None:
                raise ValueError(
                    "profiler_buffer does not support cutlass backend for now."
                )
            self._cached_module = get_mla_module()
            if out is None:
                out = torch.empty_like(q_nope)
            else:
                check_shape_dtype_device(
                    out, q_nope.shape, q_nope.dtype, q_nope.device, "out"
                )
            q_nope_pe = torch.cat([q_nope, q_pe], dim=-1)
            ckv_kpe_cache = torch.cat([ckv_cache, kpe_cache], dim=-1)
            _check_cutlass_shape(q_nope_pe, ckv_kpe_cache, kv_len, page_table)
            lse = torch.empty(0, dtype=torch.float32, device=self.device)
            self._cached_module.cutlass_mla_paged_attention(
                self._float_workspace_buffer,
                out,
                lse,
                q_nope_pe,
                ckv_kpe_cache,
                kv_len,
                page_table,
            )
            return out

        if profiler_buffer is None:
            if self._use_profiler:
                raise ValueError(
                    "Profiler is enabled, profiler_buffer must be provided"
                )
        num_heads = q_nope.shape[1]
        page_size = self._page_size
        sm_scale = self._sm_scale
        causal = self._causal
        mask_mode = MaskMode.CAUSAL.value if causal else MaskMode.NON_CAUSAL.value
        device = self.device
        if out is None:
            out = torch.empty_like(q_nope)
        else:
            check_shape_dtype_device(
                out, q_nope.shape, q_nope.dtype, q_nope.device, "out"
            )

        if return_lse:
            if lse is None:
                lse = torch.empty(q_nope.shape[:2], dtype=torch.float32, device=device)
            else:
                check_shape_dtype_device(
                    lse, q_nope.shape[:2], torch.float32, q_nope.device, "lse"
                )
        profiler_args = (profiler_buffer,) if self._use_profiler else ()
        run_function = self._cached_module.run
        host_args = ()
        # In place without the cache the batched kernel only adds its scheduling: every entry is
        # read where it lives, exactly as the native kernel does, so take the native path.
        if host_page_start is not None and not self.host_stage and self._host_cache is None:
            host_page_start = None
        # The single-query Host kernel has neither the cache nor the in-place layout.
        if host_page_start is not None and not (
            tuple(q_nope.shape) == (1, 64, 512)
            and self._host_prefetch_shape
            and self._host_cache is None
            and self.host_stage
        ):
            return self._run_host_batch(
                q_nope,
                q_pe,
                ckv_cache,
                kpe_cache,
                out,
                lse,
                return_lse,
                return_lse_base_on_e,
                host_page_start,
            )
        if host_page_start is not None:
            if (
                self._backend != "fa2"
                or self._causal
                or self._page_size != 1
                or tuple(q_nope.shape) != (1, 64, 512)
                or tuple(q_pe.shape) != (1, 64, 64)
                or not self._host_prefetch_shape
                or self._use_profiler
            ):
                raise ValueError(
                    "Host prefetch requires FA2 noncausal 2048-page MLA decode"
                )
            if (
                ckv_cache.ndim != 3
                or tuple(ckv_cache.shape[1:]) != (1, 512)
                or tuple(kpe_cache.shape) != (ckv_cache.shape[0], 1, 64)
            ):
                raise ValueError(
                    "Host overlap requires page-size-one 512+64 KV tensors"
                )
            if (
                not isinstance(host_page_start, int)
                or not 0 <= host_page_start <= ckv_cache.shape[0]
            ):
                raise ValueError(
                    "host_page_start must be an integer within the KV cache"
                )
            if (
                q_nope.dtype not in (torch.bfloat16, torch.float16)
                or q_nope.dtype != self._module_args[0]
                or ckv_cache.dtype != self._module_args[1]
                or any(t.dtype != q_nope.dtype for t in (q_pe, ckv_cache, kpe_cache))
            ):
                raise ValueError(
                    "Host overlap requires matching planned BF16 or FP16 inputs"
                )
            if any(
                t.device != self.device
                or t.stride(-1) != 1
                or t.stride(0) % 8
                or t.data_ptr() % 16
                for t in (q_nope, q_pe, ckv_cache, kpe_cache, out)
            ):
                raise ValueError(
                    "Host overlap requires aligned CUDA tensors with unit feature stride"
                )
            if get_device_sm_count(self.device) < 108:
                raise ValueError("Host overlap requires at least 108 GPU SMs")
            if self._host_prefetch_module is None or self._host_prefetch_buffer is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up Host overlap before CUDA Graph capture")
                self._host_prefetch_module = get_batch_mla_module(
                    self._backend, *self._module_args, host_prefetch=True
                )
                if self._host_prefetch_buffer is None:
                    self._host_prefetch_buffer = torch.zeros(
                        (5376, 512), dtype=ckv_cache.dtype, device=self.device
                    )
                    self._host_prefetch_state = torch.zeros(
                        4096, dtype=torch.int64, device=self.device
                    )
            run_function = self._host_prefetch_module.run_host_prefetch
            host_args = (
                host_page_start,
                self._host_prefetch_buffer,
                self._host_prefetch_state,
            )
        run_function(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._plan_info,
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            self._kv_indices_buf,
            out,
            lse,
            mask_mode,
            num_heads,
            page_size,
            sm_scale,
            return_lse_base_on_e,
            *profiler_args,
            *host_args,
        )

        return (out, lse) if return_lse else out


    def set_host_cache(
        self,
        pool_row_start: torch.Tensor,
        capacity: int,
        pool_ids: Optional[torch.Tensor] = None,
        max_pools: Optional[int] = None,
        layer_id: Optional[int] = None,
    ) -> None:
        r"""Enable the cross-launch LRU cache of Host pages for the batched Host path, and say
        which request each group of rows belongs to.

        There are ``max_pools`` persistent pools of ``capacity`` cache slots, one per request slot
        (as SGLang's ``req_pool_idx``). For the following ``run`` calls, the rows
        ``[pool_row_start[p], pool_row_start[p + 1])`` (one request's MTP tokens) belong to pool
        ``pool_ids[p]``. Call this again whenever the batch changes: the cached pages stay with
        their pools, so requests keep their cache when the batch is reordered, resized or a request
        is paused. A Host page cached by any pool is a hit for every row; a pool only decides where
        its misses go and what it evicts (least recently used, per launch).

        The cache lives on this wrapper (one layer) until :meth:`reset_host_cache` or a change of
        ``capacity`` or ``max_pools``. ``capacity == 0`` disables it. When a request finishes, call
        :meth:`release_host_cache` for its pool; when Host pages are freed or rewritten, call
        :meth:`invalidate_host_pages` before they are read again, or stale copies would be served.
        ``pool_ids`` defaults to ``arange(len(pool_row_start) - 1)``, ``max_pools`` to the number of
        pools; ids must be distinct and below ``max_pools`` (not checked on the device).
        """
        if capacity == 0:
            self._host_cache = None
            return
        starts = pool_row_start.to(device=self.device, dtype=torch.int32)
        num_pools = starts.numel() - 1
        if starts.ndim != 1 or num_pools < 1 or int(starts[0]) != 0:
            raise ValueError("pool_row_start must be a 1-D prefix of row counts starting at 0")
        if pool_ids is None:
            pool_ids = torch.arange(num_pools, dtype=torch.int32)
        if pool_ids.numel() != num_pools:
            raise ValueError("pool_ids needs one id per pool")
        max_pools = num_pools if max_pools is None else int(max_pools)
        if pool_ids.device.type == "cpu" and (
            int(pool_ids.min()) < 0
            or int(pool_ids.max()) >= max_pools
            or pool_ids.unique().numel() != num_pools
        ):
            raise ValueError("pool_ids must be distinct and in [0, max_pools)")
        lengths = starts[1:] - starts[:-1]
        row_pool = torch.repeat_interleave(
            torch.arange(num_pools, dtype=torch.int32, device=self.device), lengths
        )
        rows = torch.cat([row_pool, starts, pool_ids.to(device=self.device, dtype=torch.int32)])
        previous = self._host_cache
        store = None
        if (
            previous is not None
            and previous["capacity"] == int(capacity)
            and previous["max_pools"] == max_pools
        ):
            store = previous["store"]
            # Same shape: update in place, so a captured CUDA Graph sees the new pools.
            if previous["rows"].shape == rows.shape:
                previous["rows"].copy_(rows)
                rows = previous["rows"]
        self._host_cache = dict(
            rows=rows,
            num_pools=num_pools,
            num_rows=int(starts[-1]),
            capacity=int(capacity),
            max_pools=max_pools,
            layer_id=layer_id,
            store=store,
        )

    def reset_host_cache(self) -> None:
        """Forget every cached Host page; the next run starts cold."""
        if self._host_cache is not None:
            self._host_cache["store"] = None

    def _host_cache_views(self):
        store = self._host_cache["store"] if self._host_cache is not None else None
        if store is None:
            return None
        hp, slots = store["host_pages"], store["slots"]
        persist = store["persist"]
        # Each part ends in a spare sink entry; see run_host_batch.
        return (
            persist[: hp + 1],
            persist[hp + 1 : hp + slots + 2],
            persist[hp + slots + 2 :],
            store,
        )

    def release_host_cache(self, pool_ids: torch.Tensor) -> None:
        """Empty the given persistent pools, e.g. of finished requests, so a request that takes
        the slot starts with all of its capacity free. Device-side and sync-free."""
        views = self._host_cache_views()
        if views is None:
            return
        resident, slot_page, stamps, store = views
        cap, hp = self._host_cache["capacity"], store["host_pages"]
        ids = pool_ids.to(device=self.device, dtype=torch.int64).view(-1, 1)
        slots = (ids * cap + torch.arange(cap, device=self.device)).view(-1)
        pages = slot_page[slots].long()
        # Empty slots write their sink entry instead.
        resident[torch.where(pages >= 0, pages - store["host_page_start"], hp)] = -1
        slot_page[slots] = -1
        stamps[slots] = 0

    def invalidate_host_pages(self, pages: torch.Tensor) -> None:
        """Drop cached copies of the given Host pages (absolute page ids, as in ``kv_indices``),
        e.g. when the KV allocator frees or rewrites them. Device-side and sync-free; pages that
        are not cached, or not Host pages, are ignored."""
        views = self._host_cache_views()
        if views is None:
            return
        resident, slot_page, stamps, store = views
        hp, slots = store["host_pages"], store["slots"]
        rel = pages.to(device=self.device, dtype=torch.int64).view(-1) - store["host_page_start"]
        rel = torch.where((rel >= 0) & (rel < hp), rel, hp)
        slot = resident[rel].long()
        slot = torch.where(slot >= 0, slot, slots)
        slot_page[slot] = -1
        stamps[slot] = 0
        resident[rel] = -1

    def _ensure_host_batch_buffers(self, rows, num_heads, ckv_cache, host_page_start):
        _, nnz, max_kv_len = self._host_batch_shape
        stage = self.host_stage
        staging_rows = (self.host_staging_rows or max(64, (nnz + 1) // 2)) if stage else 0
        cache = self._host_cache
        if self.host_cache_only and (cache is None or not stage):
            raise ValueError("cache-only Host MLA requires a pooled cache")
        if self.host_cache_only:
            staging_rows = nnz  # Integer fetch descriptors only.
        import os as _os; _bstg = int(_os.environ.get("H800_BOPT_BSTAGE_ROWS", "16384")) if _os.environ.get("H800_BOPT_BSTAGE") == "1" else 0
        payload_rows = _bstg if self.host_cache_only else staging_rows
        if cache is not None and cache["num_rows"] != rows:
            raise ValueError("set_host_cache pools must cover exactly the planned rows")
        num_pools = cache["num_pools"] if cache is not None else 0
        pool_capacity = cache["capacity"] if cache is not None else 0
        max_pools = cache["max_pools"] if cache is not None else 0
        host_pages = ckv_cache.shape[0] - host_page_start
        key = (
            ckv_cache.dtype,
            host_pages,
            nnz,
            rows,
            num_heads,
            staging_rows,
            payload_rows,
            host_page_start,
            self.host_cache_only,
            num_pools,
            pool_capacity,
            max_pools,
            stage,
        )
        if self._host_batch_buffers is None or self._host_batch_buffers[0] != key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up batched Host MLA before CUDA Graph capture")
            if self._host_prefetch_module is None:
                self._host_prefetch_module = get_batch_mla_module(
                    self._backend, *self._module_args, host_prefetch=True
                )
            # Bounds the split-row partial states; the launcher only splits small batches.
            partials = 8 * get_device_sm_count(self.device)
            int32 = dict(dtype=torch.int32, device=self.device)
            self._host_batch_buffers = (
                key,
                # Staging rows; with the cache they live in the cache store instead (below).
                torch.empty(
                    (0 if self.host_cache_only else (1 if cache else max(1, staging_rows)), 576),
                    dtype=ckv_cache.dtype,
                    device=self.device,
                ),
                torch.zeros(max(1, key[1]), **int32),
                torch.empty(max(1, nnz), **int32),
                torch.empty(max(1, 2 * nnz), **int32),  # packed and per-row claims
                torch.zeros(
                    4 + 4 * rows + 1 + partials + (staging_rows + 15) // 16 + rows * (num_heads // 64) + partials
                    + num_pools + rows + 32,  # control and packet counters
                    **int32,
                ),
                torch.zeros((partials * 64, 512), dtype=ckv_cache.dtype, device=self.device),
                torch.empty(partials * 64, dtype=torch.float32, device=self.device),
                # victim_of | slot_pool | row_slot_base | pool_flags (see run_host_batch)
                torch.zeros(
                    max(1, 2 * (staging_rows if stage else nnz) + rows + 1 + num_pools) if cache else 1,
                    **int32,
                ),
            )
        kv = self._host_batch_buffers[1]
        if cache is not None:
            store = cache["store"]
            layer_id = cache.get("layer_id")
            if store is not None and (
                store["host_pages"] != host_pages
                or store["host_page_start"] != host_page_start
                or store["kv"].dtype != ckv_cache.dtype
                or store.get("cache_only", False) != self.host_cache_only
                or store.get("layer_id") != layer_id
            ):
                store = None
            slots = max_pools * pool_capacity
            if store is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up the Host cache before CUDA Graph capture")
                # resident (-1) | slot_page (-1) | slot_stamp (0), each with a trailing sink entry.
                # One store per (layer, device, dtype, layout) for the whole process. The layer is
                # part of the key because the slots hold that layer's KV: sharing them across
                # layers would serve a page fetched for layer L as layer L+1's KV. The batch shape
                # is not part of the key: rows change every step as requests finish, and one store
                # per shape is what made MTP verify allocate ~0.75 GB per layer per shape.
                _key = (layer_id, str(self.device), ckv_cache.dtype, host_pages,
                        host_page_start, slots, self.host_cache_only)
                store = None if self.host_cache_only else _SHARED_HOST_STORES.get(_key)
                if store is None:
                    persist = torch.full(
                        (host_pages + 2 * slots + 3,), -1, dtype=torch.int32, device=self.device
                    )
                    persist[host_pages + slots + 2 :] = 0
                    store = dict(
                        layer_id=layer_id,
                        host_pages=host_pages,
                        host_page_start=host_page_start,
                        slots=slots,
                        persist=persist,
                        cache_only=self.host_cache_only,
                        kv=torch.empty(
                            (max(1, slots + payload_rows), 576), dtype=ckv_cache.dtype,
                            device=self.device
                        ),
                    )
                    if not self.host_cache_only:
                        _SHARED_HOST_STORES[_key] = store
                cache["store"] = store
            if store["kv"].shape[0] < slots + payload_rows:
                # A larger batch later needs more staging: grow, keeping the cached rows first
                # (and the LRU state in `persist`, which is sized by slots alone).
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up the Host cache at its largest batch before capture")
                grown = torch.empty(
                    (slots + payload_rows, 576), dtype=ckv_cache.dtype, device=self.device
                )
                grown[:slots].copy_(store["kv"][:slots])
                store["kv"] = grown
            # The kernel sizes its staging from the buffer, which may be larger after a bigger batch.
            kv = store["kv"][: max(1, slots + payload_rows)]
        return kv, cache, num_pools, max_pools, pool_capacity, stage, max_kv_len

    def prepare_pooled_topk(self, kv_cache, host_page_start, transform):
        """Run the paged Top-K producer for exactly one subsequent host-batch run.

        The callback receives remap, resident, stamps, claims, state and slot count.
        Each layer owns the cache and its epoch for the lifetime of this wrapper.
        """
        if not self.host_cache_only or self._host_prepared:
            raise RuntimeError("expected an idle cache-only MLA wrapper")
        rows, nnz, k = self._host_batch_shape
        if k != 2048 or nnz != rows * k or kv_cache.dtype != torch.bfloat16:
            raise ValueError("pooled Top-K requires BF16 KV and 2048 entries per row")
        self._ensure_host_batch_buffers(rows, 64, kv_cache, host_page_start)
        resident, _, stamps, store = self._host_cache_views()
        buffers = self._host_batch_buffers
        transform(buffers[3].view(rows, k), resident, stamps, buffers[2], buffers[5], store["slots"])
        self._host_prepared = True

    def _run_host_batch(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor,
        out: torch.Tensor,
        lse: Optional[torch.Tensor],
        return_lse: bool,
        return_lse_base_on_e: bool,
        host_page_start: int,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        rows, num_heads = q_nope.shape[:2]
        if (
            self._backend != "fa2"
            or self._causal
            or self._page_size != 1
            or self._use_profiler
            or self._host_batch_shape is None
            or self._host_batch_shape[0] != rows
            or num_heads % 64
            or tuple(q_nope.shape) != (rows, num_heads, 512)
            or tuple(q_pe.shape) != (rows, num_heads, 64)
        ):
            raise ValueError(
                "Batched Host MLA requires FA2 noncausal page-size-one decode with "
                "one query per row, int32 indices and a multiple of 64 heads"
            )
        if (
            ckv_cache.ndim != 3
            or tuple(ckv_cache.shape[1:]) != (1, 512)
            or tuple(kpe_cache.shape) != (ckv_cache.shape[0], 1, 64)
        ):
            raise ValueError("Host overlap requires page-size-one 512+64 KV tensors")
        if (
            ckv_cache.stride(0) != 576
            or kpe_cache.stride(0) != 576
            or kpe_cache.data_ptr() != ckv_cache.data_ptr() + 512 * ckv_cache.element_size()
        ):
            raise ValueError(
                "Batched Host MLA requires ckv/kpe views of one [num_pages, 1, 576] cache"
            )
        if not isinstance(host_page_start, int) or not (
            0 <= host_page_start <= ckv_cache.shape[0]
        ):
            raise ValueError("host_page_start must be an integer within the KV cache")
        if (
            q_nope.dtype not in (torch.bfloat16, torch.float16)
            or q_nope.dtype != self._module_args[0]
            or ckv_cache.dtype != self._module_args[1]
            or any(t.dtype != q_nope.dtype for t in (q_pe, ckv_cache, kpe_cache))
        ):
            raise ValueError("Host overlap requires matching planned BF16 or FP16 inputs")
        if any(
            t.device != self.device
            or t.stride(-1) != 1
            or t.stride(0) % 8
            or t.data_ptr() % 16
            for t in (q_nope, q_pe, ckv_cache, kpe_cache, out)
        ):
            raise ValueError(
                "Host overlap requires aligned CUDA tensors with unit feature stride"
            )
        kv, cache, num_pools, max_pools, pool_capacity, stage, max_kv_len = (
            self._ensure_host_batch_buffers(rows, num_heads, ckv_cache, host_page_start)
        )
        if return_lse and lse is None:
            lse = torch.empty(q_nope.shape[:2], dtype=torch.float32, device=self.device)
        self._host_prefetch_module.run_host_batch(
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            self._kv_indptr_buf,
            self._kv_indices_buf,
            out,
            lse,
            num_heads,
            self._sm_scale,
            return_lse_base_on_e,
            host_page_start,
            max_kv_len,
            kv,
            *self._host_batch_buffers[2:8],
            self.host_fetch_ctas,
            num_pools,
            max_pools,
            pool_capacity,
            cache["rows"] if cache is not None else self._host_batch_buffers[8],
            cache["store"]["persist"] if cache is not None else self._host_batch_buffers[8],
            self._host_batch_buffers[8],
            self.host_item_entries,
            self.host_split,
            stage,
            self._host_prepared,
        )
        self._host_prepared = False
        return (out, lse) if return_lse else out


@flashinfer_api
def trtllm_batch_decode_with_kv_cache_mla(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    qk_nope_head_dim: int,  # TODO: remove in 1.0?
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    sparse_mla_top_k: int = 0,
    out: Optional[torch.Tensor] = None,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    sinks: Optional[List[torch.Tensor]] = None,
    skip_softmax_threshold_scale_factor: Optional[float] = None,
    enable_pdl: bool | None = None,
    backend: str = "auto",
    is_var_seq: bool = True,
    uses_shared_paged_kv_idx: bool = True,
) -> torch.Tensor:
    """
    Parameters
    ----------
    query: [batch_size, q_len_per_request, num_heads, head_dim_qk], head_dim_qk = qk_nope_head_dim (kv_lora_rank) + qk_rope_head_dim, should be concated q_nope + q_rope; q_len_per_request is the MTP query length.
    kv_cache: [num_pages, page_size, head_dim_ckv + head_dim_kpe] or [num_pages, 1, page_size, head_dim_ckv + head_dim_kpe], should be concated ckv_cache + kpe_cache. Both 3D and 4D formats are supported for backward compatibility.
    workspace_buffer: [num_semaphores, 4], used for multi_block mode. Must be initialized to 0 for its first use.
    qk_nope_head_dim: qk_nope_head_dim, must be 128 or 64
    kv_lora_rank: kv_lora_rank, must be 512 or 256
    qk_rope_head_dim: qk_rope_head_dim, must be 64
    sparse_mla_top_k: sparse MLA top k, must be 0 for non-sparse MLA.
    block_tables: page table of kv cache.
        When ``uses_shared_paged_kv_idx`` is True (default): shape ``[batch_size, max_num_pages_per_seq]``.
        When ``uses_shared_paged_kv_idx`` is False: shape ``[batch_size, 2, max_num_pages_per_seq]``
        where dim 1 distinguishes K (0) and V (1) page indices. For MLA both rows will
        typically be identical since K and V share the same compressed representation.
    seq_lens: query_len
    max_seq_len: max sequence length for kv_cache
    out: output tensor, if not provided, will be allocated internally
    bmm1_scale: fused scale for mla bmm1 input.
        When using ``trtllm-gen`` backend, it can be a ``torch.Tensor`` with dtype ``torch.float32``.
        When using ``cute-dsl`` backend, only ``float`` values are supported.
    bmm2_scale: fused scale for mla bmm2 input.
        When using ``trtllm-gen`` backend, it can be a ``torch.Tensor`` with dtype ``torch.float32``.
        When using ``cute-dsl`` backend, only ``float`` values are supported.
    sinks: additional value per head in the denominator of the softmax.
    skip_softmax_threshold_scale_factor: threshold scale factor for skipping softmax operations.
        Providing a value for this parameter enables skip-softmax sparsity as described in: https://arxiv.org/abs/2512.12087
        If no value is provided, then standard attention is used.
        Setting the threshold to a higher value generally increases kernel performance at the cost of accuracy degradation.
        The actual threshold value equals the provided threshold_scale_factor divided by the context length.
    backend : str = "auto"
        The implementation backend, could be ``auto``/``xqa``, ``trtllm-gen``, or ``cute-dsl``. Defaults to ``auto``.
        When set to ``auto``, the backend will be chosen based on the device architecture and kernel availability.
        For sm_100 and sm_103 (blackwell architecture), ``auto`` will choose ``trtllm-gen`` backend.
        For sm_120 (blackwell architecture), ``auto`` will choose ``xqa`` backend.
    is_var_seq : bool
        Whether the sequence length is variable.
        If True, the sequence length is variable.
        Otherwise,the sequence length is fixed for all the requests in the batch.
    uses_shared_paged_kv_idx : bool = True
        Whether the K and V page indices are shared as a unified index.
        True (default) uses vLLM/FlashInfer layout with a 2D page table.
        False uses TRT-LLM layout with a 3D page table ``[batch_size, 2, max_num_pages_per_seq]``.
        False is only supported for trtllm-gen backend.

    Note
    ----
    In MLA, the actual BMM1 and BMM2 scales applied would be fused as:
    bmm1_scale = q_scale * k_scale * sm_scale / (head_dim_qk ** 0.5)
    bmm2_scale = v_scale * o_scale
    or,
    bmm1_scale = torch.Tensor([q_scale * k_scale * sm_scale / (head_dim_qk ** 0.5))
    bmm2_scale = torch.Tensor([v_scale * o_scale])

    The two scale factors should be static constant for cuda graph capture.
    Either (bmm1_scale, bmm2_scale) or (bmm1_scale_log2_tensor, bmm2_scale_tensor) should be provided.

    For static constant scale factors, the scale factors should be provided as float.
        - (bmm1_scale, bmm2_scale)
    For on-device fused scale tensors, which could dynamically change, the scale factors should be provided as torch.Tensor.
        - (bmm1_scale_log2_tensor, bmm2_scale_tensor)
        - Currently, only fp8 tensor core operation supports this mode.
    When both are provided, the dynamic scale factor tensors will be used.
    """
    if backend == "auto":
        backend = (
            "trtllm-gen" if get_compute_capability(query.device)[0] == 10 else "xqa"
        )
    if isinstance(bmm1_scale, torch.Tensor):
        assert bmm1_scale.dtype == torch.float32
        bmm1_scale = bmm1_scale * log2e
    if isinstance(bmm2_scale, torch.Tensor):
        assert bmm2_scale.dtype == torch.float32
    if backend == "xqa":
        if (
            get_compute_capability(query.device)[0] != 12
            or query.dtype != torch.float8_e4m3fn
            or kv_cache.dtype != torch.float8_e4m3fn
        ):
            raise ValueError(
                f"XQA MLA only supports fp8 operation on SM120/SM121 GPUs, got {query.dtype} and {kv_cache.dtype}"
            )
        if sinks is not None:
            raise ValueError("XQA MLA does not support sinks")
        if query.size(1) != 1:
            raise ValueError(
                f"XQA MLA only supports q_len_per_request == 1, got {query.size(1)}"
            )
        if skip_softmax_threshold_scale_factor is not None:
            raise ValueError("skip_softmax is not supported for XQA backend")
        if not uses_shared_paged_kv_idx:
            raise ValueError(
                "XQA MLA does not support separate KV page indices (uses_shared_paged_kv_idx=False)"
            )
        return xqa_batch_decode_with_kv_cache_mla(
            query,
            kv_cache,
            workspace_buffer,
            -1,  # Unused, marked for removal.
            kv_lora_rank,
            qk_rope_head_dim,
            block_tables,
            seq_lens,
            max_seq_len,
            out,
            bmm1_scale,
            bmm2_scale,
            sinks,
            enable_pdl,
        )
    elif backend == "trtllm-gen":
        enable_pdl = (
            device_support_pdl(query.device) if enable_pdl is None else enable_pdl
        )
        run_func = get_trtllm_gen_fmha_module().trtllm_paged_attention_decode
        sm_count = get_device_sm_count(query.device)

        # Extract block_size (works for both 3D and 4D)
        block_size = kv_cache.size(-2)
        if (
            block_size != 32 and block_size != 64
        ):  # todo(Yingyi): add support for more block sizes?
            raise ValueError(f"Supported block_size are 32 and 64, got {block_size}")

        if skip_softmax_threshold_scale_factor is not None and sparse_mla_top_k != 0:
            raise ValueError("skip_softmax is not supported for sparse MLA")

        # Validate and normalize to 4D
        kv_cache = _check_trtllm_gen_mla_shape(
            query,
            kv_cache,
            kv_lora_rank,
            qk_rope_head_dim,
            sparse_mla_top_k,
            block_tables,
            block_size,
            uses_shared_paged_kv_idx,
        )

        expected_out_shape = query.shape[:-1] + (kv_lora_rank,)
        if out is None:
            out = torch.empty(
                expected_out_shape, dtype=torch.bfloat16, device=query.device
            )
        else:
            check_shape_dtype_device(
                out,
                expected_out_shape,
                torch.bfloat16,
                query.device,
                "out",
            )

        batch_size = query.size(0)
        max_q_len = query.size(1)
        query = query.flatten(0, 1)  # [B*S, H, D]

        run_func(
            out,
            None,  # fp4 output not supported in wrapper api yet.
            query,
            kv_cache,
            kv_cache,
            workspace_buffer,
            block_tables,
            seq_lens,
            max_q_len,
            max_seq_len,
            bmm1_scale,
            bmm2_scale,
            -1,  # o_sf_scale
            -1,  # o_sf_vec_size
            0,  # o_sf_start_index
            batch_size,
            -1,  # window_left
            sparse_mla_top_k,
            sm_count,
            enable_pdl,
            workspace_buffer.numel() * workspace_buffer.element_size(),
            sinks,
            None,  # cum_seq_lens_q
            None,  # key_block_scales
            None,  # value_block_scales
            skip_softmax_threshold_scale_factor,
            uses_shared_paged_kv_idx,
        )

        return out
    elif backend == "cute-dsl":
        enable_pdl = (
            device_support_pdl(query.device) if enable_pdl is None else enable_pdl
        )
        cc = get_compute_capability(query.device)
        if cc[0] < 10:
            raise RuntimeError(
                f"cute-dsl backend (MLA decode kernel) requires SM100+, got SM{cc[0]}{cc[1]}"
            )
        from .cute_dsl import cute_dsl_mla_decode

        if isinstance(bmm1_scale, torch.Tensor):
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support tensor bmm1_scale, "
                "please pass a float value"
            )
        if isinstance(bmm2_scale, torch.Tensor):
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support tensor bmm2_scale, "
                "please pass a float value"
            )
        if sinks is not None:
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support sinks"
            )
        if sparse_mla_top_k > 0:
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support sparse_mla_top_k"
            )
        if skip_softmax_threshold_scale_factor is not None:
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support skip_softmax_threshold_scale_factor"
            )
        if not uses_shared_paged_kv_idx:
            raise ValueError(
                "cute-dsl backend (MLA decode kernel) does not support separate KV page indices "
                "(uses_shared_paged_kv_idx=False)"
            )

        return cute_dsl_mla_decode(
            query=query,
            kv_cache=kv_cache,
            workspace_buffer=workspace_buffer,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            softmax_scale=bmm1_scale,
            output_scale=bmm2_scale,
            out=out,
            is_var_seq=is_var_seq,
            enable_pdl=enable_pdl,
        )
    else:
        raise ValueError(f"Backend {backend} not supported")


@flashinfer_api
def xqa_batch_decode_with_kv_cache_mla(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    qk_nope_head_dim: int,  # TODO: remove in 1.0?
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,  # TODO: remove in 1.0?
    out: Optional[torch.Tensor] = None,
    bmm1_scale: Union[float, torch.Tensor] = 1.0,
    bmm2_scale: Union[float, torch.Tensor] = 1.0,
    sinks: Optional[List[torch.Tensor]] = None,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """
    Parameters:
    query: [batch_size, q_len_per_request, num_heads, head_dim_qk], head_dim_qk = qk_nope_head_dim (kv_lora_rank) + qk_rope_head_dim, should be concated q_nope + q_rope; q_len_per_request is the MTP query length.
    kv_cache: [num_pages, page_size, head_dim_ckv + head_dim_kpe] or [num_pages, 1, page_size, head_dim_ckv + head_dim_kpe], should be concated ckv_cache + kpe_cache. Both 3D and 4D formats are supported for backward compatibility.
    workspace_buffer: torch.Tensor. Must be initialized to 0 for its first use.
    qk_nope_head_dim: qk_nope_head_dim, must be 128
    kv_lora_rank: kv_lora_rank, must be 512
    qk_rope_head_dim: qk_rope_head_dim, must be 64
    block_tables: page_table of kv cache, [batch_size, num_pages]
    seq_lens: query_len
    max_seq_len: max sequence length for kv_cache
    out: output tensor, if not provided, will be allocated internally
    bmm1_scale: fused scale for mla bmm1 input. Can be a float or a torch.Tensor.
    bmm2_scale: fused scale for mla bmm2 input. Can be a float or a torch.Tensor.
    sinks: additional value per head in the denominator of the softmax.

    Note:
    In MLA, the actual BMM1 and BMM2 scales applied would be fused as:
    bmm1_scale = q_scale * k_scale * sm_scale / (head_dim_qk ** 0.5)
    bmm2_scale = v_scale * o_scale

    The two scale factors should be static constant for cuda graph capture.
    Either (bmm1_scale, bmm2_scale) or (bmm1_scale_log2_tensor, bmm2_scale_tensor) should be provided.

    For static constant scale factors, the scale factors should be provided as float.
        - (bmm1_scale, bmm2_scale)
    For on-device fused scale tensors, which could dynamically change, the scale factors should be provided as torch.Tensor.
        - (bmm1_scale_log2_tensor, bmm2_scale_tensor)
        - Currently, only fp8 tensor core operation supports this mode.
    When both are provided, the dynamic scale factor tensors will be used.
    """
    enable_pdl = device_support_pdl(query.device) if enable_pdl is None else enable_pdl
    sm_count = get_device_sm_count(query.device)

    # Extract block_size (works for both 3D and 4D)
    block_size = kv_cache.size(-2)
    q_len_per_request = query.size(1)
    if q_len_per_request != 1:
        raise ValueError(
            f"XQA MLA only supports q_len_per_request == 1, got {q_len_per_request}"
        )
    if query.dtype != torch.float8_e4m3fn or kv_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"XQA MLA only supports fp8 tensor core operation, got {query.dtype} and {kv_cache.dtype}"
        )
    if sinks is not None:
        raise ValueError("XQA MLA does not support sinks")

    # Validate and normalize to 4D
    kv_cache = _check_trtllm_gen_mla_shape(
        query,
        kv_cache,
        kv_lora_rank,
        qk_rope_head_dim,
        0,  # sparse_mla_top_k
        block_tables,
        block_size,
        True,  # XQA always uses shared paged KV index layout
    )

    if out is None:
        out_shape = query.shape[:-1] + (kv_lora_rank,)
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=query.device)
    else:
        batch_size, _, num_q_heads, _ = query.shape
        check_shape_dtype_device(
            out,
            [batch_size, num_q_heads, kv_lora_rank],
            torch.bfloat16,
            query.device,
            "out",
        )

    workspace_u8 = workspace_buffer.view(torch.uint8)
    semaphore = workspace_u8[: 8 * 1024 * 1024]  # reserve 8MB for semaphore
    scratch = workspace_u8[8 * 1024 * 1024 :]
    # This can not be replaced by kv_cache.transpose(1, 2) because the stride is not the same
    kv_cache_new = kv_cache.squeeze(1).unsqueeze(2)
    seq_lens_new = seq_lens.unsqueeze(1)

    xqa_mla(
        query,
        kv_cache_new,
        kv_cache_new,
        block_tables,
        seq_lens_new,
        out,
        scratch,
        semaphore,
        block_size,
        q_scale=bmm1_scale,
        kv_scale=bmm2_scale,
        sm_count=sm_count,
        enable_pdl=enable_pdl,
    )

    return out
