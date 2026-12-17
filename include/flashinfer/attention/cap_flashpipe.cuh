/*
Adapted from sgl-project/FlashMLA 3e18517fb055a6c9608eef5a1f1347fb1a047bbd.
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
#pragma once

#include "cap_flashpipe_config.cuh"

#include "kernels/sm90/helpers.h"

namespace flashinfer::mla {
template <typename Params>
__device__ void warp_stage_host_batch(const Params& params, uint32_t unique, uint32_t rows,
                                       uint32_t epoch, uint8_t* scratch);
template <typename Params>
__device__ void warp_persistent_meta_and_move(const Params& params, uint32_t epoch, uint8_t* scratch);
template <typename Params>
__device__ __forceinline__ void warp_stage_host_batch_tma_impl(const Params& params, uint32_t unique,
                                                               uint32_t rows, uint32_t epoch,
                                                               uint8_t* scratch);
}  // namespace flashinfer::mla

namespace sm90::prefill::sparse_fwd {

using namespace cute;

template<int D_QK, bool HAVE_TOPK_LENGTH>
template<typename HostParams>
__device__ __forceinline__ void KernelTemplate<D_QK, HAVE_TOPK_LENGTH>::devfunc(
    const HostParams& params, int row, uint8_t* smem, const int* row_indices,
    int topk_length, const uint32_t* flags, uint32_t fetch_rows, uint32_t epoch) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;

    // Define shared tensors
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(smem);
    cute::Tensor sQ = make_tensor(make_smem_ptr(plan.q_o.q.data()), SmemLayoutQ{});
    cute::Tensor sS0 = make_tensor(make_smem_ptr(D_QK == 576 ? plan.k[0].data()+64*512 : plan.s[1].data()), SmemLayoutS{});    // Overlap with sK0's RoPE part for V3.2
    cute::Tensor sS1 = make_tensor(make_smem_ptr(D_QK == 576 ? plan.k[1].data()+64*512 : plan.s[0].data()), SmemLayoutS{});

    if (warp_idx == 0 && elect_one_sync()) {
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            plan.bar_k0_free[i].init(128);
            plan.bar_k0_ready[i].init(128);
            plan.bar_k1_free[i].init(128);
            plan.bar_k1_ready[i].init(128);
        }
        plan.bar_is_kv_valid_ready.init(16);
        fence_barrier_init();
    }

    // The wrapper stores Q and its rotary part separately. Pack them
    // directly into the CUTE layout used by the MMA instructions.
    for (int vec = threadIdx.x; vec < B_H * D_Q / 8; vec += NUM_THREADS) {
        const int head = vec / (D_Q / 8), feature = (vec % (D_Q / 8)) * 8;
        const auto* q = feature < 512
            ? params.q_nope + row * params.q_nope_stride_n + head * params.q_nope_stride_h + feature
            : params.q_pe + row * params.q_pe_stride_n + head * params.q_pe_stride_h + feature - 512;
        cp_async_cacheglobal_l2_prefetch_256B(q, &sQ(head, feature));
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int num_topk_blocks = ((topk_length + 2 * B_TOPK - 1) / (2 * B_TOPK)) * 2;
    if (warpgroup_idx == 0 || warpgroup_idx == 1) {
        cutlass::arch::warpgroup_reg_alloc<216>();

        float rM[2] = {MAX_INIT_VAL, MAX_INIT_VAL}; // Meaning: the `max_logits` used for O / rL calculation
        float rL[2] = {0.0f, 0.0f};
        cute::Tensor rO = partition_fragment_C(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<D_V/2>>{});
        cute::Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{});
        cute::Tensor rS = make_tensor<bf16>(partition_shape_A(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<B_TOPK>>{}));
        cute::fill(rO, 0.0f);


        bool cur_bar_wait_phase = 0;

        struct Warpgroup0 {};
        struct Warpgroup1 {};

        auto qkt_gemm_one_tile = [&](auto warpgroup_idx, int tile_idx, bool clear_accum) {
            constexpr bool IS_WG1 = std::is_same_v<decltype(warpgroup_idx), Warpgroup1>;
            TiledMMA tiled_mma_QK = TiledMMA_QK{};
            cute::Tensor sQ_tile = flat_divide(sQ, Tile<Int<B_H>, Int<64>>{})(_, _, _0{}, tile_idx);
            cute::Tensor sK_tile = make_tensor(make_smem_ptr(plan.k[(int)IS_WG1].data() + tile_idx*B_TOPK*64), SmemLayoutKTiles<1>{});
            gemm_ss(clear_accum, tiled_mma_QK, sQ_tile, sK_tile, rP, idx_in_warpgroup);
        };

        auto mask_rP = [&](auto warpgroup_idx) {
            constexpr bool IS_WG1 = std::is_same_v<decltype(warpgroup_idx), Warpgroup1>;
            plan.bar_is_kv_valid_ready.wait(cur_bar_wait_phase);
            CUTE_UNROLL
            for (int row_idx = 0; row_idx < 2; ++row_idx) {
                CUTE_UNROLL
                for (int i = row_idx*2; i < size(rP); i += 4) {
                    int col = 8*(i/4) + (idx_in_warpgroup%4)*2;
                    if (!plan.is_kv_valid[IS_WG1][col]) rP(i) = -INFINITY;
                    if (!plan.is_kv_valid[IS_WG1][col+1]) rP(i+1) = -INFINITY;
                }
            }
        };

        auto online_softmax_and_rescale_o = [&](auto warpgroup_idx) {
            plan.bar_is_kv_valid_ready.wait(cur_bar_wait_phase);
            constexpr bool IS_WG1 = std::is_same_v<decltype(warpgroup_idx), Warpgroup1>;
            const float scale = (params.sm_scale * CUDART_L2E_F);
            float r_sM[2];
            if constexpr (IS_WG1) {
                *(float2*)r_sM = plan.sM[idx_in_warpgroup/4];
            }
            float new_maxs[2];
            CUTE_UNROLL
            for (int row_idx = 0; row_idx < 2; ++row_idx) {
                // Get rowwise max
                float cur_max = -INFINITY;
                CUTE_UNROLL
                for (int i = row_idx*2; i < size(rP); i += 4) {
                    cur_max = max(cur_max, max(rP(i), rP(i+1)));
                }
                cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
                cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
                cur_max *= scale;

                // Get new max and scale
                // For WG1, old_max comes from sM (written by WG0); for WG0, old_max comes from rM (read by WG0 from sM in the last round)
                new_maxs[row_idx] = max(IS_WG1 ? r_sM[row_idx] : rM[row_idx], cur_max);

                // Scale O
                float scale_for_o = exp2f(rM[row_idx]-new_maxs[row_idx]);
                CUTE_UNROLL
                for (int i = row_idx*2; i < size(rO); i += 4) {
                    rO(i) *= scale_for_o;
                    rO(i+1) *= scale_for_o;
                }

                // Get rS
                float cur_sum = 0;
                CUTE_UNROLL
                for (int i = row_idx*2; i < size(rP); i += 4) {
                    rP(i) = exp2f(rP(i)*scale - new_maxs[row_idx]);
                    rP(i+1) = exp2f(rP(i+1)*scale - new_maxs[row_idx]);
                    rS(i) = (bf16)rP(i);
                    rS(i+1) = (bf16)rP(i+1);
                    cur_sum += rP(i) + rP(i+1);
                }
                rL[row_idx] = rL[row_idx]*scale_for_o + cur_sum;
            }
            __syncwarp();
            if (idx_in_warpgroup%4 == 0) {
                plan.sM[idx_in_warpgroup/4] = *(float2*)new_maxs;
            }
            rM[0] = new_maxs[0];
            rM[1] = new_maxs[1];
        };

        auto reduce_L = [&]() {
            // Reduce L
            // For example, thread 0 reduces with thread 1, 2, and 3, as well as thread 128, 129, 130, and 131
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
            rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);
            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
            rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);
            if (idx_in_warpgroup%4 == 0)
                plan.sL[threadIdx.x/4] = *(float2*)(rL);
            NamedBarrier::arrive_and_wait(256, NamedBarriers::sL_ready);
            float2 peer_L = plan.sL[(threadIdx.x/4)^32];
            rL[0] += peer_L.x;
            rL[1] += peer_L.y;
        };

        auto store_O = [&]() {
            float scale_factors[2];
            CUTE_UNROLL
            for (int i = 0; i < 2; ++i) {
                float attn_sink = -CUDART_INF_F;
                scale_factors[i] = 1.0f / (rL[i] + exp2f(attn_sink - rM[i]));
                if (rL[i] == 0.0f)
                    scale_factors[i] = 0.0f;    // The output should be 0 whatever attn_sink is
            }

            cute::Tensor sO = make_tensor(make_smem_ptr(plan.q_o.o.data() + warpgroup_idx*B_H*(D_V/2)), SmemLayoutOTiles<4>{});
            bf16* stsm_addrs[4];
            int stsm_row = (idx_in_warpgroup/32)*16 + (idx_in_warpgroup%16);
            CUTE_UNROLL
            for (int i = 0; i < 64/16; ++i) {
                stsm_addrs[i] = &sO(stsm_row, (idx_in_warpgroup%32/16*8) + 16*i);
            }

            warpgroup_wait<0>();
            CUTE_UNROLL
            for (int tile_idx = 0; tile_idx < (D_V/2)/64; tile_idx += 1) {
                // Convert
                constexpr int NUM_ELEMS_EACH_TILE = B_H*64 / 128;   // 64: tile size, 128: warpgroup size
                bf16 cur_rOb[NUM_ELEMS_EACH_TILE];
                CUTE_UNROLL
                for (int i = 0; i < NUM_ELEMS_EACH_TILE; ++i) {
                    cur_rOb[i] = (bf16)(rO(tile_idx*NUM_ELEMS_EACH_TILE + i) * scale_factors[i%4>=2]);
                }
                // R -> S
                CUTE_UNROLL
                for (int i = 0; i < 64/16; ++i) {
                    SM90_U32x4_STSM_N::copy(
                        *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 0),
                        *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 2),
                        *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 4),
                        *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 6),
                        *reinterpret_cast<uint128_t*>(stsm_addrs[i] + tile_idx*(B_H*64))
                    );
                }
            }
            NamedBarrier::arrive_and_wait(
                128, warpgroup_idx ? NamedBarriers::warpgroup1_sync : NamedBarriers::warpgroup0_sync);
            auto* out = params.final_o + row * params.o_stride_n + warpgroup_idx * (D_V / 2);
            for (int vec = idx_in_warpgroup; vec < B_H * (D_V / 2) / 8; vec += 128) {
                const int head = vec / (D_V / 16), feature = (vec % (D_V / 16)) * 8;
                *reinterpret_cast<uint4*>(out + head * params.o_stride_h + feature) =
                    *reinterpret_cast<const uint4*>(&sO(head, feature));
            }
        };


        if (warpgroup_idx == 0) {
            // Warpgroup 0

            auto pipelined_wait_and_qkt_gemm_l = [&]() __attribute__((always_inline)) {
                plan.bar_k0_ready[0].wait(cur_bar_wait_phase);
                qkt_gemm_one_tile(Warpgroup0{}, 0, true);
                qkt_gemm_one_tile(Warpgroup0{}, 1, false);
                qkt_gemm_one_tile(Warpgroup0{}, 2, false);
                qkt_gemm_one_tile(Warpgroup0{}, 3, false);
                warpgroup_commit_batch();
            };

            auto pipelined_wait_and_qkt_gemm_r = [&]() __attribute__((always_inline)) {
                plan.bar_k0_ready[1].wait(cur_bar_wait_phase);
                qkt_gemm_one_tile(Warpgroup0{}, 4, false);
                qkt_gemm_one_tile(Warpgroup0{}, 5, false);
                qkt_gemm_one_tile(Warpgroup0{}, 6, false);
                qkt_gemm_one_tile(Warpgroup0{}, 7, false);
                if constexpr (D_QK == 576) {
                    qkt_gemm_one_tile(Warpgroup0{}, 8, false);
                }
                warpgroup_commit_batch();
            };

            auto scale_rS = [&](float scales[2]) {
                CUTE_UNROLL
                for (int row = 0; row < 2; ++row) {
                    CUTE_UNROLL
                    for (int i = row*2; i < size(rP); i += 4) {
                        rS(i) = (bf16)(rP(i) * scales[row]);
                        rS(i+1) = (bf16)(rP(i+1) * scales[row]);
                    }
                }
            };

            auto rescale_rO = [&](float scales[2]) {
                CUTE_UNROLL
                for (int row = 0; row < 2; ++row) {
                    CUTE_UNROLL
                    for (int i = row*2; i < size(rO); i += 4) {
                        rO(i) *= scales[row];
                        rO(i+1) *= scales[row];
                    }
                    rL[row] *= scales[row];
                }
            };

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                cute::Tensor sV0l = make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTilesTransposed<4>{});
                cute::Tensor sV1l = make_tensor(make_smem_ptr(plan.k[1].data()), SmemLayoutKTilesTransposed<4>{});

                if (block_idx == 0) {
                    // NOTE: We put this code here to avoid register spilling
                    pipelined_wait_and_qkt_gemm_l();
                    pipelined_wait_and_qkt_gemm_r();
                    warpgroup_wait<0>();
                }

                // Online softmax, inform WG1
                mask_rP(Warpgroup0{});


                online_softmax_and_rescale_o(Warpgroup0{});
                NamedBarrier::arrive(256, NamedBarriers::wg0_bunch_0_ready);

                // Issue rO0 += rS0 @ sV0l
                gemm_rs(false, TiledMMA_PV_LocalP{}, rS, sV0l, rO, idx_in_warpgroup);
                warpgroup_commit_batch();

                // Mark V0L as free
                warpgroup_wait<0>();
                plan.bar_k0_free[0].arrive();

                // Wait for new sM, scale rS, save, inform WG1
                NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_bunch_0_ready);
                float new_rM[2], scale_factors[2];
                *(float2*)new_rM = plan.sM[idx_in_warpgroup/4];
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    scale_factors[i] = exp2f(rM[i] - new_rM[i]);
                    rM[i] = new_rM[i];
                }
                scale_rS(scale_factors);
                save_rS_to_sS(rS, sS0, idx_in_warpgroup);
                fence_view_async_shared();
                NamedBarrier::arrive(256, NamedBarriers::wg0_s0_ready);

                // Wait for sS1
                NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_s1_ready);

                // Rescale rO0, Issue rO0 += sS1 @ sV1L
                rescale_rO(scale_factors);
                gemm_ss(false, TiledMMA_PV_RemoteP{}, sS1, sV1l, rO, idx_in_warpgroup);
                warpgroup_commit_batch();

                cur_bar_wait_phase ^= 1;

                if (block_idx+2 < num_topk_blocks) {
                    // Launch the next QK^T GEMM
                    pipelined_wait_and_qkt_gemm_l();

                    // Mark V1L as free
                    warpgroup_wait<1>();
                    plan.bar_k1_free[0].arrive();
                    pipelined_wait_and_qkt_gemm_r();

                    // Wait for rP0 = sQ @ sK0
                    warpgroup_wait<0>();
                } else {
                    // Mark V1L as free
                    warpgroup_wait<0>();
                    plan.bar_k1_free[0].arrive();
                }
            }

            reduce_L();
            store_O();
        } else {
            // Warpgroup 1

            auto pipelined_wait_and_qkt_gemm = [&]() __attribute__((always_inline)) {
                plan.bar_k1_ready[1].wait(cur_bar_wait_phase);
                qkt_gemm_one_tile(Warpgroup1{}, 4, true);
                qkt_gemm_one_tile(Warpgroup1{}, 5, false);
                qkt_gemm_one_tile(Warpgroup1{}, 6, false);
                qkt_gemm_one_tile(Warpgroup1{}, 7, false);
                plan.bar_k1_ready[0].wait(cur_bar_wait_phase);
                qkt_gemm_one_tile(Warpgroup1{}, 0, false);
                qkt_gemm_one_tile(Warpgroup1{}, 1, false);
                qkt_gemm_one_tile(Warpgroup1{}, 2, false);
                qkt_gemm_one_tile(Warpgroup1{}, 3, false);
                if constexpr (D_QK == 576) {
                    qkt_gemm_one_tile(Warpgroup1{}, 8, false);
                }
                warpgroup_commit_batch();
            };

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                cute::Tensor sV0r = make_tensor(make_smem_ptr(plan.k[0].data()+64*256), SmemLayoutKTilesTransposed<4>{});
                cute::Tensor sV1r = make_tensor(make_smem_ptr(plan.k[1].data()+64*256), SmemLayoutKTilesTransposed<4>{});

                // Issue rP1 = sQ @ sK1, and wait
                pipelined_wait_and_qkt_gemm();
                warpgroup_wait<0>();

                mask_rP(Warpgroup1{});


                // Wait for WG0 (for sM), online softmax, Notify WG0 (sM ready)
                NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_bunch_0_ready);
                online_softmax_and_rescale_o(Warpgroup1{});
                NamedBarrier::arrive(256, NamedBarriers::wg1_bunch_0_ready);


                // Issue rO1 += rS1 @ sV1R
                gemm_rs(false, TiledMMA_PV_LocalP{}, rS, sV1r, rO, idx_in_warpgroup);
                warpgroup_commit_batch();

                // Wait for WG0 (for sS0), Issue rO1 += rS0 @ sV0R
                save_rS_to_sS(rS, sS1, idx_in_warpgroup);   // Put it here is faster
                NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_s0_ready);
                gemm_ss(false, TiledMMA_PV_RemoteP{}, sS0, sV0r, rO, idx_in_warpgroup);
                warpgroup_commit_batch();

                // Save rS1, inform WG0
                fence_view_async_shared();
                NamedBarrier::arrive(256, NamedBarriers::wg1_s1_ready);

                // Wait for GEMM, and inform that sV1R is free
                warpgroup_wait<1>();
                plan.bar_k1_free[1].arrive();

                // Wait for GEMM, and inform that sV0R is free
                warpgroup_wait<0>();
                plan.bar_k0_free[1].arrive();

                cur_bar_wait_phase ^= 1;
            }

            reduce_L();
            store_O();

            if (params.final_lse && idx_in_warpgroup % 4 == 0) {
                for (int r = 0; r < 2; ++r) {
                    const int head = get_AorC_row_idx(r, idx_in_warpgroup);
                    const float logsum = rL[r] == 0.f ? -CUDART_INF_F : log2f(rL[r]) + rM[r];
                    params.final_lse[row * B_H + head] =
                        params.return_lse_base_on_e ? logsum * CUDART_LN2_F : logsum;
                }
            }
        }
    } else {
        // Producer warpgroup
        cutlass::arch::warpgroup_reg_dealloc<72>();

        constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128/GROUP_SIZE;
        constexpr int NUM_ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
        int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
        int group_idx = idx_in_warpgroup / GROUP_SIZE;

        bf16* my_sKV_base = &(make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles<1>{})(group_idx, idx_in_group*8));

        int token_indices[2][NUM_ROWS_PER_GROUP];
        bool is_token_valid[2][NUM_ROWS_PER_GROUP];
        auto load_token_indices = [&](int block_idx) {
            CUTE_UNROLL
            for (int buf_idx = 0; buf_idx < 2; ++buf_idx) {
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    const int real_blocks = (topk_length + B_TOPK - 1) / B_TOPK;
                    const int tile = real_blocks - 1 - block_idx - buf_idx;
                    const int offs = tile * B_TOPK + local_row * NUM_GROUPS + group_idx;
                    const bool is_cur_token_valid = tile >= 0 && offs < topk_length;
                    token_indices[buf_idx][local_row] = is_cur_token_valid ? row_indices[offs] : 0;
                    is_token_valid[buf_idx][local_row] = is_cur_token_valid;
                }
            }
        };

        int64_t cache_policy = createpolicy_evict_last();
        auto copy_tiles = [&](int block_idx, int buf_idx, int tile_start, int tile_end) {
            // Copy some K/V tiles from global memory to shared memory
            // A tile has a shape of 64 (B_TOPK) x 64
            // `buf_idx` is the index of the shared memory buffer, 0 or 1
            // `tile_idx` is the index of the tile to load, from 0 to D_K/64-1 = 8
            CUTE_UNROLL
            for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                const int page = token_indices[buf_idx][local_row];
                const uint32_t slot = page < 0 ? -page - 1 : page;
                const auto* kv = (page < 0 ? params.staging : params.ckv) +
                                 static_cast<int64_t>(slot) * D_K + idx_in_group * 8;
                if (is_token_valid[buf_idx][local_row] && page < 0 && slot >= params.cache_slots &&
                    tile_start == (buf_idx == 0 ? 0 : 4)) {
                    const uint32_t* flag = flags + (slot - params.cache_slots) / fetch_rows;
                    uint32_t ready;
                    do {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                     : "=r"(ready) : "l"(flag) : "memory");
                        if (ready != epoch + 1) __nanosleep(64);
                    } while (ready != epoch + 1);
                }
                CUTE_UNROLL
                for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
                    cp_async_cacheglobal_l2_prefetch_256B(
                        kv + tile_idx * 64,
                        my_sKV_base + (buf_idx*B_TOPK*D_K + tile_idx*(B_TOPK*64) + local_row*NUM_GROUPS*64),
                        is_token_valid[buf_idx][local_row],
                        cache_policy
                    );
                }
            }
        };

        auto commit_to_mbar = [&](transac_bar_t &bar) {
            cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&bar));
        };

        int cur_bar_wait_phase = 1;

        CUTE_NO_UNROLL
        for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
            load_token_indices(block_idx);

            // V0L
            plan.bar_k0_free[0].wait(cur_bar_wait_phase);
            copy_tiles(block_idx+0, 0, 0, 4);
            commit_to_mbar(plan.bar_k0_ready[0]);

            // V1R
            plan.bar_k1_free[1].wait(cur_bar_wait_phase);
            copy_tiles(block_idx+1, 1, 4, 8);
            commit_to_mbar(plan.bar_k1_ready[1]);

            // V0R
            plan.bar_k0_free[1].wait(cur_bar_wait_phase);
            copy_tiles(block_idx+0, 0, 4, D_K/64);
            commit_to_mbar(plan.bar_k0_ready[1]);

            // V1L (+ RoPE tile 8 so sS1 can safely overlap k[1] + 64*512)
            plan.bar_k1_free[0].wait(cur_bar_wait_phase);
            copy_tiles(block_idx+1, 1, 0, 4);
            if constexpr (D_QK == 576) copy_tiles(block_idx+1, 1, 8, 9);
            commit_to_mbar(plan.bar_k1_ready[0]);

            // Valid mask
            // NOTE: V1R's finish implies maskings of the last round have finished
            if (idx_in_group == 0) {
                CUTE_UNROLL
                for (int buf_idx = 0; buf_idx < 2; ++buf_idx)
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row)
                        plan.is_kv_valid[buf_idx][local_row*NUM_GROUPS+group_idx] = is_token_valid[buf_idx][local_row];
                plan.bar_is_kv_valid_ready.arrive();
            }

            cur_bar_wait_phase ^= 1;
        }
    }


    if (warpgroup_idx < 2) {
        cutlass::arch::warpgroup_reg_dealloc<168>();
    } else {
        cutlass::arch::warpgroup_reg_alloc<168>();
    }
    __syncthreads();
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}


template<int D_QK, bool HAVE_TOPK_LENGTH>
template<bool HOST_TILE_GUARD, typename HostParams>
__device__ __forceinline__ void KernelTemplate<D_QK, HAVE_TOPK_LENGTH>::devfunc_persistent(
    const HostParams& params, uint8_t* smem, uint32_t* queue,
    const uint32_t* flags, uint32_t fetch_rows, uint32_t epoch,
    uint32_t* scratch, uint32_t unique) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;
    constexpr bool WARP_HOST = (HostParams::opt_mask & 2048u) != 0;
    constexpr int LOCAL_PRODUCERS = WARP_HOST ? 96 : 128;
    constexpr size_t SCRATCH_TAIL = (sizeof(SharedMemoryPlan) + 127) & ~size_t(127);
    volatile uint32_t* s_w8_ready = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 304);
    volatile uint32_t* s_mode4    = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 308);
    bool start_mode4 = !WARP_HOST;
    if constexpr (WARP_HOST) {
        if (params.cap_warp_rejoin && (params.cap_warp_host == 1 || params.cap_warp_host == 4)) {
            const uint32_t count = min(unique, params.staging_capacity);
            const uint32_t chunks = count ? (count + fetch_rows - 1u) / fetch_rows : 0u;
            const uint32_t movers = params.cap_warp_movers
                ? min(params.cap_warp_movers, gridDim.y) : gridDim.y;
            const uint32_t start_block = gridDim.y - movers;
            const uint32_t block = blockIdx.y;
            const uint32_t lru = params.cap_lru_ctas;
            uint32_t mover_rank = gridDim.y;
            if (block >= start_block) {
                if (params.cap_warp_early_packets && lru > start_block && lru < gridDim.y) {
                    mover_rank = block >= lru ? (block - lru) : ((gridDim.y - lru) + (block - start_block));
                } else {
                    mover_rank = block - start_block;
                }
            }
            if constexpr (HostParams::k_persist_prep_static) {
                start_mode4 = (block < start_block);
            } else if constexpr (HostParams::k_cache_only_static) {
                const uint32_t _cnt = min(unique, params.staging_capacity);
                const uint32_t _npp = (_cnt > 0u && params.num_pools > 0u) ? ((_cnt + params.num_pools - 1u) / params.num_pools) : 0u;
                const bool _use_am = params.cap_opt_async_meta && params.cap_opt_fast_lru && params.cap_warp_host == 4 &&
                    epoch > 0u && unique > 0u && params.state[0] == 0u && _npp <= 512u &&
                    (static_cast<uint64_t>(params.num_pools) * 4096u <= static_cast<uint64_t>(params.partial_capacity) * 16384u) &&
                    (reinterpret_cast<const uint32_t*>(params.partial_lse)[256u + 14u] >= _npp + 256u);
                const bool _is_w0 = (params.cap_opt_wave0_w > 0u && epoch > 0u && block < params.cap_opt_wave0_w);
                start_mode4 = _is_w0 ? true : (_use_am
                    ? (chunks == 0u || block < start_block)
                    : (chunks == 0u || mover_rank >= chunks));
            } else {
                start_mode4 = (chunks == 0u || mover_rank >= chunks);
            }
        }
    }
    bool mode4 = start_mode4;
    bool already_at_exit_sync = false;
    auto row_barrier = [&]() {
        if constexpr (WARP_HOST) {
            if (mode4) __syncthreads();
            else asm volatile("bar.sync 1, 352;" ::: "memory");
        } else {
            __syncthreads();
        }
    };

    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(smem);
    cute::Tensor sQ = make_tensor(make_smem_ptr(plan.q_o.q.data()), SmemLayoutQ{});
    cute::Tensor sS0 = make_tensor(make_smem_ptr(D_QK == 576 ? plan.k[0].data()+64*512 : plan.s[1].data()), SmemLayoutS{});
    cute::Tensor sS1 = make_tensor(make_smem_ptr(D_QK == 576 ? plan.k[1].data()+64*512 : plan.s[0].data()), SmemLayoutS{});

    if (warp_idx == 0 && elect_one_sync()) {
        CUTE_UNROLL
        for (int i = 0; i < 2; ++i) {
            plan.bar_k0_free[i].init(128);
            plan.bar_k0_ready[i].init(start_mode4 ? 128 : LOCAL_PRODUCERS);
            plan.bar_k1_free[i].init(128);
            plan.bar_k1_ready[i].init(start_mode4 ? 128 : LOCAL_PRODUCERS);
        }
        plan.bar_is_kv_valid_ready.init(start_mode4 ? 16 : LOCAL_PRODUCERS / 8);
        plan.wg_phase[0] = 0u;
        plan.wg_phase[1] = 0u;
        plan.wg_phase[2] = 1u;
        if constexpr (WARP_HOST) {
            *s_w8_ready = 0u;
            *s_mode4 = 0u;
            if constexpr (HostParams::k_persist_prep_static) {
                *reinterpret_cast<uint32_t*>(smem + SCRATCH_TAIL + 312) = 1u;
                *reinterpret_cast<uint32_t*>(smem + SCRATCH_TAIL + 316) = 0u;
                if constexpr (HostParams::k_pre_prep_mode == 2) {
                    auto* s_rr = reinterpret_cast<uint32_t*>(smem + SCRATCH_TAIL + 320);
                    s_rr[2] = 0u; s_rr[3] = 0u; s_rr[4] = 0u;
                }
            } else if constexpr (HostParams::k_cache_only_static) {
                {
                    const uint32_t _cnt = min(unique, params.staging_capacity);
                    const uint32_t _npp = (_cnt > 0u && params.num_pools > 0u) ? ((_cnt + params.num_pools - 1u) / params.num_pools) : 0u;
                    const bool _use_am = params.cap_opt_async_meta && params.cap_opt_fast_lru && params.cap_warp_host == 4 &&
                        epoch > 0u && unique > 0u && params.state[0] == 0u && _npp <= 512u &&
                        (static_cast<uint64_t>(params.num_pools) * 4096u <= static_cast<uint64_t>(params.partial_capacity) * 16384u) &&
                        (reinterpret_cast<const uint32_t*>(params.partial_lse)[256u + 14u] >= _npp + 256u);
                    const bool _is_w0 = !HostParams::k_persist_prep_static && (params.cap_opt_wave0_w > 0u && epoch > 0u && blockIdx.y < params.cap_opt_wave0_w);
                    *reinterpret_cast<uint32_t*>(smem + SCRATCH_TAIL + 316) = (_use_am || _is_w0) ? 0u : fetch_rows;
                }
                auto* s_rr = reinterpret_cast<uint32_t*>(smem + SCRATCH_TAIL + 320);
                s_rr[2] = 0u; s_rr[3] = 0u; s_rr[4] = 0u;
            }
        }
        fence_barrier_init();
    }
    __syncthreads();

    if (warpgroup_idx == 0 || warpgroup_idx == 1) {
        cutlass::arch::warpgroup_reg_alloc<216>();

        struct Warpgroup0 {};
        struct Warpgroup1 {};

        constexpr bool kRowPipe = WARP_HOST && HostParams::k_cache_only_static && (!HostParams::k_persist_prep_static || HostParams::k_pre_prep_mode == 2);
        uint32_t wg_iter = 0u;
        volatile uint32_t* s_rr = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 320);

        CUTE_NO_UNROLL
        for (;;) {
            uint32_t urow;
            if constexpr (kRowPipe) {
                const uint32_t slot = wg_iter & 1u;
                if (threadIdx.x == 0) {
                    while (s_rr[2u + slot] != wg_iter + 1u) __nanosleep(16);
                    const uint32_t val = s_rr[slot];
                    scratch[1] = val;
                    if (val != 0x80000000u) {
                        __threadfence_block();
                        s_rr[4] = wg_iter + 1u;
                    }
                }
                NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);
                urow = scratch[1];
                if (!mode4 && urow == 0x80000000u) {
                    asm volatile("bar.sync 1, 352;" ::: "memory");
                    if (threadIdx.x == 0) {
                        CUTE_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            plan.bar_k0_free[i].init(128);
                            plan.bar_k0_ready[i].init(128);
                            plan.bar_k1_free[i].init(128);
                            plan.bar_k1_ready[i].init(128);
                        }
                        plan.bar_is_kv_valid_ready.init(16);
                        plan.wg_phase[0] = 0u;
                        plan.wg_phase[1] = 0u;
                        s_rr[2] = 0u; s_rr[3] = 0u; s_rr[4] = 0u;
                        fence_barrier_init();
                        *s_mode4 = 1u;
                    }
                    mode4 = true;
                    wg_iter = 0u;
                    __syncthreads();
                    continue;
                }
                if (urow >= params.num_rows) break;
            } else {
                if constexpr (!HostParams::k_persist_prep_static) if (threadIdx.x == 0) {
                    if constexpr (WARP_HOST) {
#ifdef FLASHINFER_FAR_EMU
                        if (!mode4 && !::flashinfer::far_emu::config.enabled &&
                            params.cap_warp_pcie_defer_attn && params.cap_warp_rejoin &&
                            (params.cap_warp_host == 1 || params.cap_warp_host == 4)) {
                            while (!(*s_w8_ready)) __nanosleep(64);
                        }
#endif
                    }
                    const uint32_t next_row = atomicAdd(queue, 1u);
                    scratch[1] = next_row;
                    if constexpr (WARP_HOST) {
                        if (!mode4 && params.cap_warp_rejoin && (params.cap_warp_host == 1 || params.cap_warp_host == 4) &&
                            *s_w8_ready && next_row < params.num_rows) {
                            CUTE_UNROLL
                            for (int i = 0; i < 2; ++i) {
                                plan.bar_k0_free[i].init(128);
                                plan.bar_k0_ready[i].init(128);
                                plan.bar_k1_free[i].init(128);
                                plan.bar_k1_ready[i].init(128);
                            }
                            plan.bar_is_kv_valid_ready.init(16);
                            plan.wg_phase[0] = 0u;
                            plan.wg_phase[1] = 0u;
                            fence_barrier_init();
                            *s_mode4 = 1u;
                        }
                    }
                }
                row_barrier();
                if constexpr (WARP_HOST) {
                    if (!mode4 && *s_mode4) {
                        mode4 = true;
                        __syncthreads();
                    }
                }
                urow = scratch[1];
                if (urow >= params.num_rows) break;
            }
            const int row = static_cast<int>(urow);

            {
                const int64_t q_policy = createpolicy_evict_first();
                const auto* qn_row = params.q_nope + row * params.q_nope_stride_n;
                const auto* qp_row = params.q_pe + row * params.q_pe_stride_n;
                CUTE_UNROLL
                for (int vec = threadIdx.x; vec < B_H * 64; vec += 256) {
                    const int head = vec >> 6, feature = (vec & 63) << 3;
                    cp_async_cacheglobal_l2_prefetch_256B(
                        qn_row + head * params.q_nope_stride_h + feature, &sQ(head, feature), true, q_policy);
                }
                CUTE_UNROLL
                for (int vec = threadIdx.x; vec < B_H * 8; vec += 256) {
                    const int head = vec >> 3, feature = (vec & 7) << 3;
                    cp_async_cacheglobal_l2_prefetch_256B(
                        qp_row + head * params.q_pe_stride_h + feature, &sQ(head, 512 + feature), true, q_policy);
                }
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
            NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);

            const int topk_length = static_cast<int>(
                params.state[4 + row] + (params.state + 4 + 2 * params.num_rows)[row]);
            const int num_topk_blocks = ((topk_length + 2 * B_TOPK - 1) / (2 * B_TOPK)) * 2;
            const bool need_mask = (topk_length & (2 * B_TOPK - 1)) != 0;

            uint32_t saved_ph = plan.wg_phase[warpgroup_idx];
            bool cur_bar_wait_phase = (saved_ph & 1u) != 0u;
            bool valid_bar_wait_phase = ((saved_ph >> 1u) & 1u) != 0u;
            float rM[2] = {MAX_INIT_VAL, MAX_INIT_VAL};
            float rL[2] = {0.0f, 0.0f};
            cute::Tensor rO = partition_fragment_C(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<D_V/2>>{});
            cute::Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_H>, Int<B_TOPK>>{});
            cute::Tensor rS = make_tensor<bf16>(partition_shape_A(TiledMMA_PV_LocalP{}, Shape<Int<B_H>, Int<B_TOPK>>{}));
            cute::fill(rO, 0.0f);

            auto qkt_gemm_one_tile = [&](auto wg_tag, int tile_idx, bool clear_accum) {
                constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
                TiledMMA tiled_mma_QK = TiledMMA_QK{};
                cute::Tensor sQ_tile = flat_divide(sQ, Tile<Int<B_H>, Int<64>>{})(_, _, _0{}, tile_idx);
                cute::Tensor sK_tile = make_tensor(make_smem_ptr(plan.k[(int)IS_WG1].data() + tile_idx*B_TOPK*64), SmemLayoutKTiles<1>{});
                gemm_ss(clear_accum, tiled_mma_QK, sQ_tile, sK_tile, rP, idx_in_warpgroup);
            };

            auto mask_rP = [&](auto wg_tag) {
                if (!need_mask) return;
                constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
                plan.bar_is_kv_valid_ready.wait(valid_bar_wait_phase);
                CUTE_UNROLL
                for (int row_idx = 0; row_idx < 2; ++row_idx) {
                    CUTE_UNROLL
                    for (int i = row_idx*2; i < size(rP); i += 4) {
                        int col = 8*(i/4) + (idx_in_warpgroup%4)*2;
                        if (!plan.is_kv_valid[IS_WG1][col]) rP(i) = -INFINITY;
                        if (!plan.is_kv_valid[IS_WG1][col+1]) rP(i+1) = -INFINITY;
                    }
                }
            };

            auto online_softmax_and_rescale_o = [&](auto wg_tag) {
                constexpr bool IS_WG1 = std::is_same_v<decltype(wg_tag), Warpgroup1>;
                const float scale = (params.sm_scale * CUDART_L2E_F);
                float r_sM[2];
                if constexpr (IS_WG1) {
                    *(float2*)r_sM = plan.sM[idx_in_warpgroup/4];
                }
                float new_maxs[2];
                CUTE_UNROLL
                for (int row_idx = 0; row_idx < 2; ++row_idx) {
                    float cur_max = -INFINITY;
                    CUTE_UNROLL
                    for (int i = row_idx*2; i < size(rP); i += 4) {
                        cur_max = max(cur_max, max(rP(i), rP(i+1)));
                    }
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));
                    cur_max *= scale;

                    new_maxs[row_idx] = max(IS_WG1 ? r_sM[row_idx] : rM[row_idx], cur_max);

                    float scale_for_o = exp2f(rM[row_idx]-new_maxs[row_idx]);
                    CUTE_UNROLL
                    for (int i = row_idx*2; i < size(rO); i += 4) {
                        rO(i) *= scale_for_o;
                        rO(i+1) *= scale_for_o;
                    }

                    float cur_sum = 0;
                    CUTE_UNROLL
                    for (int i = row_idx*2; i < size(rP); i += 4) {
                        rP(i) = exp2f(rP(i)*scale - new_maxs[row_idx]);
                        rP(i+1) = exp2f(rP(i+1)*scale - new_maxs[row_idx]);
                        rS(i) = (bf16)rP(i);
                        rS(i+1) = (bf16)rP(i+1);
                        cur_sum += rP(i) + rP(i+1);
                    }
                    rL[row_idx] = rL[row_idx]*scale_for_o + cur_sum;
                }
                __syncwarp();
                if (idx_in_warpgroup%4 == 0) {
                    plan.sM[idx_in_warpgroup/4] = *(float2*)new_maxs;
                }
                rM[0] = new_maxs[0];
                rM[1] = new_maxs[1];
            };

            auto reduce_L = [&]() {
                rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
                rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);
                rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
                rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);
                if (idx_in_warpgroup%4 == 0)
                    plan.sL[threadIdx.x/4] = *(float2*)(rL);
                NamedBarrier::arrive_and_wait(256, NamedBarriers::sL_ready);
                float2 peer_L = plan.sL[(threadIdx.x/4)^32];
                rL[0] += peer_L.x;
                rL[1] += peer_L.y;
            };

            auto store_O = [&]() {
                float scale_factors[2];
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    scale_factors[i] = rL[i] == 0.0f ? 0.0f : (1.0f / rL[i]);
                }

                cute::Tensor sO = make_tensor(make_smem_ptr(plan.q_o.o.data() + warpgroup_idx*B_H*(D_V/2)), SmemLayoutOTiles<4>{});
                bf16* stsm_addrs[4];
                int stsm_row = (idx_in_warpgroup/32)*16 + (idx_in_warpgroup%16);
                CUTE_UNROLL
                for (int i = 0; i < 64/16; ++i) {
                    stsm_addrs[i] = &sO(stsm_row, (idx_in_warpgroup%32/16*8) + 16*i);
                }

                warpgroup_wait<0>();
                CUTE_UNROLL
                for (int tile_idx = 0; tile_idx < (D_V/2)/64; tile_idx += 1) {
                    constexpr int NUM_ELEMS_EACH_TILE = B_H*64 / 128;
                    bf16 cur_rOb[NUM_ELEMS_EACH_TILE];
                    CUTE_UNROLL
                    for (int i = 0; i < NUM_ELEMS_EACH_TILE; ++i) {
                        cur_rOb[i] = (bf16)(rO(tile_idx*NUM_ELEMS_EACH_TILE + i) * scale_factors[i%4>=2]);
                    }
                    CUTE_UNROLL
                    for (int i = 0; i < 64/16; ++i) {
                        SM90_U32x4_STSM_N::copy(
                            *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 0),
                            *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 2),
                            *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 4),
                            *reinterpret_cast<uint32_t*>(cur_rOb + i*8 + 6),
                            *reinterpret_cast<uint128_t*>(stsm_addrs[i] + tile_idx*(B_H*64))
                        );
                    }
                }
                NamedBarrier::arrive_and_wait(
                    128, warpgroup_idx ? NamedBarriers::warpgroup1_sync : NamedBarriers::warpgroup0_sync);
                auto* out = params.final_o + row * params.o_stride_n + warpgroup_idx * (D_V / 2);
                for (int vec = idx_in_warpgroup; vec < B_H * (D_V / 2) / 8; vec += 128) {
                    const int head = vec / (D_V / 16), feature = (vec % (D_V / 16)) * 8;
                    const uint4 v = *reinterpret_cast<const uint4*>(&sO(head, feature));
                    asm volatile("st.weak.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                        :: "l"(out + head * params.o_stride_h + feature),
                           "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
                }
            };

            if (warpgroup_idx == 0) {
                auto pipelined_wait_and_qkt_gemm_l = [&]() __attribute__((always_inline)) {
                    plan.bar_k0_ready[0].wait(cur_bar_wait_phase);
                    qkt_gemm_one_tile(Warpgroup0{}, 0, true);
                    qkt_gemm_one_tile(Warpgroup0{}, 1, false);
                    qkt_gemm_one_tile(Warpgroup0{}, 2, false);
                    qkt_gemm_one_tile(Warpgroup0{}, 3, false);
                    warpgroup_commit_batch();
                };
                auto pipelined_wait_and_qkt_gemm_r = [&]() __attribute__((always_inline)) {
                    plan.bar_k0_ready[1].wait(cur_bar_wait_phase);
                    qkt_gemm_one_tile(Warpgroup0{}, 4, false);
                    qkt_gemm_one_tile(Warpgroup0{}, 5, false);
                    qkt_gemm_one_tile(Warpgroup0{}, 6, false);
                    qkt_gemm_one_tile(Warpgroup0{}, 7, false);
                    if constexpr (D_QK == 576) {
                        qkt_gemm_one_tile(Warpgroup0{}, 8, false);
                    }
                    warpgroup_commit_batch();
                };
                auto scale_rS = [&](float scales[2]) {
                    CUTE_UNROLL
                    for (int r = 0; r < 2; ++r) {
                        CUTE_UNROLL
                        for (int i = r*2; i < size(rP); i += 4) {
                            rS(i) = (bf16)(rP(i) * scales[r]);
                            rS(i+1) = (bf16)(rP(i+1) * scales[r]);
                        }
                    }
                };
                auto rescale_rO = [&](float scales[2]) {
                    CUTE_UNROLL
                    for (int r = 0; r < 2; ++r) {
                        CUTE_UNROLL
                        for (int i = r*2; i < size(rO); i += 4) {
                            rO(i) *= scales[r];
                            rO(i+1) *= scales[r];
                        }
                        rL[r] *= scales[r];
                    }
                };

                CUTE_NO_UNROLL
                for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                    cute::Tensor sV0l = make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTilesTransposed<4>{});
                    cute::Tensor sV1l = make_tensor(make_smem_ptr(plan.k[1].data()), SmemLayoutKTilesTransposed<4>{});
                    if (block_idx == 0) {
                        pipelined_wait_and_qkt_gemm_l();
                        pipelined_wait_and_qkt_gemm_r();
                        warpgroup_wait<0>();
                    }
                    mask_rP(Warpgroup0{});
                    online_softmax_and_rescale_o(Warpgroup0{});
                    NamedBarrier::arrive(256, NamedBarriers::wg0_bunch_0_ready);

                    gemm_rs(false, TiledMMA_PV_LocalP{}, rS, sV0l, rO, idx_in_warpgroup);
                    warpgroup_commit_batch();
                    warpgroup_wait<0>();
                    plan.bar_k0_free[0].arrive();

                    NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_bunch_0_ready);
                    float new_rM[2], scale_factors[2];
                    *(float2*)new_rM = plan.sM[idx_in_warpgroup/4];
                    CUTE_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        scale_factors[i] = exp2f(rM[i] - new_rM[i]);
                        rM[i] = new_rM[i];
                    }
                    scale_rS(scale_factors);
                    save_rS_to_sS(rS, sS0, idx_in_warpgroup);
                    fence_view_async_shared();
                    NamedBarrier::arrive(256, NamedBarriers::wg0_s0_ready);

                    NamedBarrier::arrive_and_wait(256, NamedBarriers::wg1_s1_ready);
                    rescale_rO(scale_factors);
                    gemm_ss(false, TiledMMA_PV_RemoteP{}, sS1, sV1l, rO, idx_in_warpgroup);
                    warpgroup_commit_batch();

                    cur_bar_wait_phase ^= 1;
                    if (need_mask) valid_bar_wait_phase ^= 1;

                    if (block_idx+2 < num_topk_blocks) {
                        pipelined_wait_and_qkt_gemm_l();
                        warpgroup_wait<1>();
                        plan.bar_k1_free[0].arrive();
                        pipelined_wait_and_qkt_gemm_r();
                        warpgroup_wait<0>();
                    } else {
                        warpgroup_wait<0>();
                        plan.bar_k1_free[0].arrive();
                    }
                }
                reduce_L();
                store_O();
            } else {
                auto pipelined_wait_and_qkt_gemm = [&]() __attribute__((always_inline)) {
                    plan.bar_k1_ready[1].wait(cur_bar_wait_phase);
                    qkt_gemm_one_tile(Warpgroup1{}, 4, true);
                    qkt_gemm_one_tile(Warpgroup1{}, 5, false);
                    qkt_gemm_one_tile(Warpgroup1{}, 6, false);
                    qkt_gemm_one_tile(Warpgroup1{}, 7, false);
                    plan.bar_k1_ready[0].wait(cur_bar_wait_phase);
                    qkt_gemm_one_tile(Warpgroup1{}, 0, false);
                    qkt_gemm_one_tile(Warpgroup1{}, 1, false);
                    qkt_gemm_one_tile(Warpgroup1{}, 2, false);
                    qkt_gemm_one_tile(Warpgroup1{}, 3, false);
                    if constexpr (D_QK == 576) {
                        qkt_gemm_one_tile(Warpgroup1{}, 8, false);
                    }
                    warpgroup_commit_batch();
                };

                CUTE_NO_UNROLL
                for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                    cute::Tensor sV0r = make_tensor(make_smem_ptr(plan.k[0].data()+64*256), SmemLayoutKTilesTransposed<4>{});
                    cute::Tensor sV1r = make_tensor(make_smem_ptr(plan.k[1].data()+64*256), SmemLayoutKTilesTransposed<4>{});

                    pipelined_wait_and_qkt_gemm();
                    warpgroup_wait<0>();
                    mask_rP(Warpgroup1{});

                    NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_bunch_0_ready);
                    online_softmax_and_rescale_o(Warpgroup1{});
                    NamedBarrier::arrive(256, NamedBarriers::wg1_bunch_0_ready);

                    gemm_rs(false, TiledMMA_PV_LocalP{}, rS, sV1r, rO, idx_in_warpgroup);
                    warpgroup_commit_batch();

                    save_rS_to_sS(rS, sS1, idx_in_warpgroup);
                    NamedBarrier::arrive_and_wait(256, NamedBarriers::wg0_s0_ready);
                    gemm_ss(false, TiledMMA_PV_RemoteP{}, sS0, sV0r, rO, idx_in_warpgroup);
                    warpgroup_commit_batch();

                    fence_view_async_shared();
                    NamedBarrier::arrive(256, NamedBarriers::wg1_s1_ready);

                    warpgroup_wait<1>();
                    plan.bar_k1_free[1].arrive();

                    warpgroup_wait<0>();
                    plan.bar_k0_free[1].arrive();

                    cur_bar_wait_phase ^= 1;
                    if (need_mask) valid_bar_wait_phase ^= 1;
                }
                reduce_L();
                store_O();

                if (params.final_lse && idx_in_warpgroup % 4 == 0) {
                    for (int r = 0; r < 2; ++r) {
                        const int head = get_AorC_row_idx(r, idx_in_warpgroup);
                        const float logsum = rL[r] == 0.f ? -CUDART_INF_F : log2f(rL[r]) + rM[r];
                        params.final_lse[row * B_H + head] =
                            params.return_lse_base_on_e ? logsum * CUDART_LN2_F : logsum;
                    }
                }
            }
            if (idx_in_warpgroup == 0) {
                plan.wg_phase[warpgroup_idx] = (uint32_t(cur_bar_wait_phase) | (uint32_t(valid_bar_wait_phase) << 1u));
            }
            if constexpr (kRowPipe) {
                NamedBarrier::arrive_and_wait(256, NamedBarriers::epilogue_sync);
                ++wg_iter;
            } else {
                row_barrier();
            }
        }
        cutlass::arch::warpgroup_reg_dealloc<168>();
    } else {
        // Producer warpgroup
        cutlass::arch::warpgroup_reg_dealloc<72>();

        auto run_producer_row_4warp = [&](int row, int& cur_bar_wait_phase, bf16* my_sKV_base_4,
                                          int group_idx_4, int idx_in_group_4, int64_t cache_policy) {
            constexpr int NUM_GROUPS_4 = 16;
            constexpr int NUM_ROWS_PER_GROUP_4 = B_TOPK / NUM_GROUPS_4;
            const int* row_indices = params.remap + params.kv_indptr[row];
            const int host_cnt = static_cast<int>(params.state[4 + row]);
            const int topk_length = host_cnt + static_cast<int>((params.state + 4 + 2 * params.num_rows)[row]);
            const int num_topk_blocks = ((topk_length + 2 * B_TOPK - 1) / (2 * B_TOPK)) * 2;
            const bool need_mask = (topk_length & (2 * B_TOPK - 1)) != 0;
            const int real_blocks = (topk_length + B_TOPK - 1) / B_TOPK;
            const int host_tiles = (host_cnt + B_TOPK - 1) / B_TOPK;
            uint32_t local_fetch_rows = HostParams::k_cache_only_static
                ? *reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316)
                : fetch_rows;
            int last_ready_chunk = -1;

            int token_indices[2][NUM_ROWS_PER_GROUP_4];
            bool is_token_valid[2][NUM_ROWS_PER_GROUP_4];
            const auto* const g_ckv_4 = params.ckv + idx_in_group_4 * 8;
            const auto* const g_stg_4 = params.staging + idx_in_group_4 * 8;

            auto commit_to_mbar = [&](transac_bar_t &bar) {
                cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&bar));
            };

            auto load_token_indices = [&](int block_idx) {
                CUTE_UNROLL
                for (int buf_idx = 0; buf_idx < 2; ++buf_idx) {
                    const int tile = real_blocks - 1 - block_idx - buf_idx;
                    if constexpr (HostParams::k_persist_prep_static) {
                        if (tile >= 0 && tile < host_tiles) {
                            auto* s_ef = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316);
                            if (*s_ef == 0u) {
                                const uint32_t* p_ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
                                uint32_t rr;
                                do {
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rr) : "l"(p_ctrl + 6) : "memory");
                                    if (rr != epoch + 1u) __nanosleep(32);
                                } while (rr != epoch + 1u);
                                *s_ef = p_ctrl[10];
                            }
                        }
                    } else if constexpr (HostParams::k_cache_only_static) {
                        const bool _is_w0 = !HostParams::k_persist_prep_static && (params.cap_opt_wave0_w > 0u && epoch > 0u && blockIdx.y < params.cap_opt_wave0_w);
                        if ((_is_w0 || (params.cap_opt_async_meta && params.state[0] == 0u)) && tile >= 0 && tile < host_tiles) {
                            if (local_fetch_rows == 0u) {
                                const uint32_t* p_ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
                                uint32_t rr;
                                do {
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rr) : "l"(p_ctrl + 3) : "memory");
                                    if (rr != epoch + 1u) __nanosleep(32);
                                } while (rr != epoch + 1u);
                                local_fetch_rows = _is_w0 ? p_ctrl[5] : fetch_rows;
                                if (idx_in_warpgroup == 0) *reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316) = local_fetch_rows;
                            }
                        }
                    }
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP_4; ++local_row) {
                        const int in_tile = local_row * NUM_GROUPS_4 + group_idx_4;
                        const int offs = tile * B_TOPK + in_tile;
                        const bool valid = !need_mask || (tile >= 0 && offs < topk_length);
                        if constexpr (HostParams::k_persist_prep_static) {
                            if constexpr (HostParams::k_pre_prep_mode == 2) {
                                token_indices[buf_idx][local_row] = valid
                                    ? (tile >= host_tiles ? __ldg(row_indices + offs) : row_indices[offs])
                                    : 0;
                            } else {
                                token_indices[buf_idx][local_row] = valid ? row_indices[offs] : 0;
                            }
                        } else if constexpr (HostParams::k_cache_only_static) {
                            const bool _non_ldg = ((params.cap_opt_wave0_w > 0u && epoch > 0u && blockIdx.y < params.cap_opt_wave0_w) ||
                                                   (params.cap_opt_async_meta && params.state[0] == 0u)) && tile < host_tiles;
                            token_indices[buf_idx][local_row] = valid
                                ? (_non_ldg ? row_indices[offs] : __ldg(row_indices + offs))
                                : 0;
                        } else {
                            token_indices[buf_idx][local_row] = valid ? __ldg(row_indices + offs) : 0;
                        }
                        is_token_valid[buf_idx][local_row] = valid;
                    }
                }
            };

            auto copy_tiles = [&](int tile, int buf_idx, int tile_start, int tile_end) {
                if constexpr (HOST_TILE_GUARD) {
                    if (tile < host_tiles && tile_start == (buf_idx == 0 ? 0 : 4)) {
                        const uint32_t ef = HostParams::k_persist_prep_static
                            ? *reinterpret_cast<const uint32_t*>(smem + SCRATCH_TAIL + 316)
                            : (HostParams::k_cache_only_static ? local_fetch_rows : fetch_rows);
                        const uint32_t fshift = (ef == 64u) ? 6u : 4u;
                        CUTE_UNROLL
                        for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP_4; ++local_row) {
                            const int page = token_indices[buf_idx][local_row];
                            const uint32_t slot = static_cast<uint32_t>(-page - 1);
                            if (is_token_valid[buf_idx][local_row] && page < 0 && slot >= params.cache_slots) {
                                const int chunk = static_cast<int>((slot - params.cache_slots) >> fshift);
                                if (chunk != last_ready_chunk) {
                                    const uint32_t* flag = flags + chunk;
                                    uint32_t ready;
                                    do {
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                                     : "=r"(ready) : "l"(flag) : "memory");
                                        if (ready != epoch + 1) __nanosleep(64);
                                    } while (ready != epoch + 1);
                                    last_ready_chunk = chunk;
                                }
                                if (params.cap_opt_direct_cache) {
                                    const int32_t vic = params.victim_of[slot - params.cache_slots];
                                    if (vic >= 0) token_indices[buf_idx][local_row] = -vic - 1;
                                    else if (params.cache_only && vic == -1) token_indices[buf_idx][local_row] = params.unique_pages[slot - params.cache_slots];
                                }
                            }
                        }
                    }
                }
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP_4; ++local_row) {
                    const int page = token_indices[buf_idx][local_row];
                    const uint32_t slot = page < 0 ? static_cast<uint32_t>(-page - 1) : static_cast<uint32_t>(page);
                    const auto* kv = (page < 0 ? g_stg_4 : g_ckv_4) + static_cast<int64_t>(slot) * D_K;
                    if constexpr (!HOST_TILE_GUARD) {
                        if (is_token_valid[buf_idx][local_row] && page < 0 && slot >= params.cache_slots &&
                            tile_start == (buf_idx == 0 ? 0 : 4)) {
                            const int chunk = static_cast<int>((slot - params.cache_slots) / (HostParams::k_persist_prep_static ? *reinterpret_cast<const uint32_t*>(smem + SCRATCH_TAIL + 316) : fetch_rows));
                            if (chunk != last_ready_chunk) {
                                const uint32_t* flag = flags + chunk;
                                uint32_t ready;
                                do {
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                                 : "=r"(ready) : "l"(flag) : "memory");
                                    if (ready != epoch + 1) __nanosleep(64);
                                } while (ready != epoch + 1);
                                last_ready_chunk = chunk;
                            }
                        }
                    }
                    bf16* destination = my_sKV_base_4 + local_row * NUM_GROUPS_4 * 64;
                    CUTE_UNROLL
                    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
                        cp_async_cacheglobal_l2_prefetch_256B(
                            kv + tile_idx * 64,
                            destination + (buf_idx * B_TOPK * D_K + tile_idx * B_TOPK * 64),
                            is_token_valid[buf_idx][local_row],
                            cache_policy
                        );
                    }
                }
            };

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                load_token_indices(block_idx);
                const int tile0 = real_blocks - 1 - block_idx;
                const int tile1 = tile0 - 1;

                plan.bar_k0_free[0].wait(cur_bar_wait_phase);
                copy_tiles(tile0, 0, 0, 4);
                commit_to_mbar(plan.bar_k0_ready[0]);

                plan.bar_k1_free[1].wait(cur_bar_wait_phase);
                copy_tiles(tile1, 1, 4, 8);
                commit_to_mbar(plan.bar_k1_ready[1]);

                plan.bar_k0_free[1].wait(cur_bar_wait_phase);
                copy_tiles(tile0, 0, 4, D_K/64);
                commit_to_mbar(plan.bar_k0_ready[1]);

                plan.bar_k1_free[0].wait(cur_bar_wait_phase);
                copy_tiles(tile1, 1, 0, 4);
                if constexpr (D_QK == 576) copy_tiles(tile1, 1, 8, 9);
                commit_to_mbar(plan.bar_k1_ready[0]);

                if (need_mask && idx_in_group_4 == 0) {
                    CUTE_UNROLL
                    for (int buf_idx = 0; buf_idx < 2; ++buf_idx)
                        CUTE_UNROLL
                        for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP_4; ++local_row) {
                            plan.is_kv_valid[buf_idx][local_row * NUM_GROUPS_4 + group_idx_4] = is_token_valid[buf_idx][local_row];
                        }
                    plan.bar_is_kv_valid_ready.arrive();
                }

                cur_bar_wait_phase ^= 1;
            }
        };

        bool enter_mode4 = start_mode4;
        int64_t cache_policy = params.cap_opt_kv_policy == 1 ? 0ll
                             : (params.cap_opt_kv_policy == 2 ? createpolicy_evict_first()
                                                              : createpolicy_evict_last());

        if constexpr (WARP_HOST) {
            if (!start_mode4) {
                if (idx_in_warpgroup < 32) {
                    if constexpr (HostParams::k_persist_prep_static) {
                        ::flashinfer::mla::warp_persistent_meta_and_move(params, epoch, smem + SCRATCH_TAIL);
                    } else if constexpr (HostParams::k_cache_only_static) {
                        ::flashinfer::mla::warp_stage_host_batch_tma_impl(params, unique, fetch_rows, epoch, smem + SCRATCH_TAIL);
                    } else {
                        ::flashinfer::mla::warp_stage_host_batch(params, unique, fetch_rows, epoch, smem + SCRATCH_TAIL);
                    }
                    if (params.cap_warp_rejoin && (params.cap_warp_host == 1 || params.cap_warp_host == 4)) {
                        __syncwarp();
                        __threadfence_block();
                        if (idx_in_warpgroup == 0) *s_w8_ready = 1u;
                        __syncthreads();
                        if (*s_mode4) {
                            enter_mode4 = true;
                        } else {
                            already_at_exit_sync = true;
                        }
                    }
                } else {
                    constexpr int GROUP_SIZE = 8, NUM_GROUPS = 96 / GROUP_SIZE;
                    constexpr int NUM_ROWS_PER_GROUP = (B_TOPK + NUM_GROUPS - 1) / NUM_GROUPS;
                    const int producer_idx = idx_in_warpgroup - 32;
                    const int idx_in_group = producer_idx % GROUP_SIZE;
                    const int group_idx = producer_idx / GROUP_SIZE;
                    int cur_bar_wait_phase = 1;
                    const auto* const g_ckv_3 = params.ckv + idx_in_group * 8;
                    const auto* const g_stg_3 = params.staging + idx_in_group * 8;
                    bf16* my_sKV_3[NUM_ROWS_PER_GROUP];
                    {
                        auto swizzled = make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles<1>{});
                        CUTE_UNROLL
                        for (int lr = 0; lr < NUM_ROWS_PER_GROUP; ++lr) {
                            const int it = lr * NUM_GROUPS + group_idx;
                            my_sKV_3[lr] = (it < B_TOPK) ? &swizzled(it, idx_in_group * 8) : nullptr;
                        }
                    }

                    auto commit_to_mbar = [&](transac_bar_t &bar) {
                        cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&bar));
                    };

                    constexpr bool kRowPipe3 = HostParams::k_cache_only_static && (!HostParams::k_persist_prep_static || HostParams::k_pre_prep_mode == 2);
                    uint32_t p3_iter = 0u;
                    volatile uint32_t* s_rr_3 = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 320);

                    CUTE_NO_UNROLL
                    for (;;) {
                        uint32_t urow;
                        if constexpr (kRowPipe3) {
                            const uint32_t slot = p3_iter & 1u;
                            if (producer_idx == 0) {
                                if (p3_iter >= 2u) {
                                    while (s_rr_3[4] + 1u < p3_iter) __nanosleep(16);
                                }
#ifdef FLASHINFER_FAR_EMU
                                if (p3_iter == 0u && !::flashinfer::far_emu::config.enabled &&
                                    params.cap_warp_pcie_defer_attn && params.cap_warp_rejoin) {
                                    while (!(*s_w8_ready)) __nanosleep(64);
                                }
#endif
                                if (params.cap_warp_rejoin && *s_w8_ready) {
                                    s_rr_3[slot] = 0x80000000u;
                                } else {
                                    s_rr_3[slot] = atomicAdd(queue, 1u);
                                }
                                __threadfence_block();
                                s_rr_3[2u + slot] = p3_iter + 1u;
                            }
                            asm volatile("bar.sync 2, 96;" ::: "memory");
                            urow = s_rr_3[slot];
                            if (urow == 0x80000000u) {
                                asm volatile("bar.sync 1, 352;" ::: "memory");
                                __syncthreads();
                                enter_mode4 = true;
                                break;
                            }
                            if (urow >= params.num_rows) break;
                        } else {
                        if constexpr (HostParams::k_persist_prep_static) {
                            if (producer_idx == 0) {
                                const uint32_t next_row = atomicAdd(queue, 1u);
                                if (next_row < params.num_rows) {
                                    const uint32_t* rd_ptr = reinterpret_cast<const uint32_t*>(params.partial_lse) + 512u + next_row;
                                    uint32_t rd;
                                    do {
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rd) : "l"(rd_ptr) : "memory");
                                        if (rd != epoch + 1u) __nanosleep(32);
                                    } while (rd != epoch + 1u);
                                }
                                scratch[1] = next_row;
                                if (params.cap_warp_rejoin && *s_w8_ready && next_row < params.num_rows) {
                                    CUTE_UNROLL
                                    for (int i = 0; i < 2; ++i) {
                                        plan.bar_k0_free[i].init(128);
                                        plan.bar_k0_ready[i].init(128);
                                        plan.bar_k1_free[i].init(128);
                                        plan.bar_k1_ready[i].init(128);
                                    }
                                    plan.bar_is_kv_valid_ready.init(16);
                                    plan.wg_phase[0] = 0u;
                                    plan.wg_phase[1] = 0u;
                                    fence_barrier_init();
                                    *s_mode4 = 1u;
                                }
                            }
                        }
                        asm volatile("bar.sync 1, 352;" ::: "memory");
                        if (*s_mode4) {
                            __syncthreads();
                            enter_mode4 = true;
                            break;
                        }
                        urow = scratch[1];
                        if (urow >= params.num_rows) break;
                        }
                        const int row = static_cast<int>(urow);
                        const int* row_indices = params.remap + params.kv_indptr[row];
                        const int host_cnt = static_cast<int>(params.state[4 + row]);
                        const int topk_length = host_cnt + static_cast<int>((params.state + 4 + 2 * params.num_rows)[row]);
                        const int num_topk_blocks = ((topk_length + 2 * B_TOPK - 1) / (2 * B_TOPK)) * 2;
                        const bool need_mask = (topk_length & (2 * B_TOPK - 1)) != 0;
                        const int real_blocks = (topk_length + B_TOPK - 1) / B_TOPK;
                        const int host_tiles = (host_cnt + B_TOPK - 1) / B_TOPK;
                        int last_ready_chunk = -1;

                        int token_indices[2][NUM_ROWS_PER_GROUP];
                        bool is_token_valid[2][NUM_ROWS_PER_GROUP];

                        auto load_token_indices = [&](int block_idx) {
                            CUTE_UNROLL
                            for (int buf_idx = 0; buf_idx < 2; ++buf_idx) {
                                const int tile = real_blocks - 1 - block_idx - buf_idx;
                                if constexpr (HostParams::k_persist_prep_static) {
                                    if (tile >= 0 && tile < host_tiles) {
                                        auto* s_ef = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316);
                                        if (*s_ef == 0u) {
                                const uint32_t* p_ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
                                uint32_t rr;
                                do {
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rr) : "l"(p_ctrl + 6) : "memory");
                                    if (rr != epoch + 1u) __nanosleep(32);
                                } while (rr != epoch + 1u);
                                *s_ef = p_ctrl[10];
                            }
                                    }
                                } else if constexpr (HostParams::k_cache_only_static) {
                                    if (params.cap_opt_async_meta && params.state[0] == 0u && tile >= 0 && tile < host_tiles) {
                                        auto* s_rd = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316);
                                        if (*s_rd == 0u) {
                                            const uint32_t* p_ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
                                            uint32_t rr;
                                            do {
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rr) : "l"(p_ctrl + 3) : "memory");
                                                if (rr != epoch + 1u) __nanosleep(32);
                                            } while (rr != epoch + 1u);
                                            *s_rd = 1u;
                                        }
                                    }
                                }
                                CUTE_UNROLL
                                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                                    const int in_tile = local_row * NUM_GROUPS + group_idx;
                                    const int offs = tile * B_TOPK + in_tile;
                                    const bool valid = in_tile < B_TOPK &&
                                        (!need_mask || (tile >= 0 && offs < topk_length));
                                    if constexpr (HostParams::k_persist_prep_static) {
                                        if constexpr (HostParams::k_pre_prep_mode == 2) {
                                            token_indices[buf_idx][local_row] = valid
                                                ? (tile >= host_tiles ? __ldg(row_indices + offs) : row_indices[offs])
                                                : 0;
                                        } else {
                                            token_indices[buf_idx][local_row] = valid ? row_indices[offs] : 0;
                                        }
                                    } else if constexpr (HostParams::k_cache_only_static) {
                                        token_indices[buf_idx][local_row] = valid
                                            ? ((params.cap_opt_async_meta && params.state[0] == 0u && tile < host_tiles) ? row_indices[offs] : __ldg(row_indices + offs))
                                            : 0;
                                    } else {
                                        token_indices[buf_idx][local_row] = valid ? __ldg(row_indices + offs) : 0;
                                    }
                                    is_token_valid[buf_idx][local_row] = valid;
                                }
                            }
                        };

                        auto copy_tiles = [&](int tile, int buf_idx, int tile_start, int tile_end) {
                            if constexpr (HOST_TILE_GUARD) {
                                if (tile < host_tiles && tile_start == (buf_idx == 0 ? 0 : 4)) {
                                    const uint32_t ef = HostParams::k_persist_prep_static
                                        ? *reinterpret_cast<const uint32_t*>(smem + SCRATCH_TAIL + 316)
                                        : fetch_rows;
                                    const uint32_t fshift = (ef == 64u) ? 6u : 4u;
                                    CUTE_UNROLL
                                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                                        const int page = token_indices[buf_idx][local_row];
                                        const uint32_t slot = static_cast<uint32_t>(-page - 1);
                                        if (is_token_valid[buf_idx][local_row] && page < 0 && slot >= params.cache_slots) {
                                            const int chunk = static_cast<int>((slot - params.cache_slots) >> fshift);
                                            if (chunk != last_ready_chunk) {
                                                const uint32_t* flag = flags + chunk;
                                                uint32_t ready;
                                                do {
                                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                                                 : "=r"(ready) : "l"(flag) : "memory");
                                                    if (ready != epoch + 1) __nanosleep(64);
                                                } while (ready != epoch + 1);
                                                last_ready_chunk = chunk;
                                            }
                                            if (params.cap_opt_direct_cache) {
                                                const int32_t vic = params.victim_of[slot - params.cache_slots];
                                                if (vic >= 0) token_indices[buf_idx][local_row] = -vic - 1;
                                                else if (params.cache_only && vic == -1) token_indices[buf_idx][local_row] = params.unique_pages[slot - params.cache_slots];
                                            }
                                        }
                                    }
                                }
                            }
                            CUTE_UNROLL
                            for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                                const int in_tile = local_row * NUM_GROUPS + group_idx;
                                if (in_tile >= B_TOPK) continue;
                                const int page = token_indices[buf_idx][local_row];
                                const uint32_t slot = page < 0 ? static_cast<uint32_t>(-page - 1) : static_cast<uint32_t>(page);
                                const auto* kv = (page < 0 ? g_stg_3 : g_ckv_3) + static_cast<int64_t>(slot) * D_K;
                                if constexpr (!HOST_TILE_GUARD) {
                                    if (is_token_valid[buf_idx][local_row] && page < 0 && slot >= params.cache_slots &&
                                        tile_start == (buf_idx == 0 ? 0 : 4)) {
                                        const uint32_t ef = HostParams::k_persist_prep_static
                                            ? *reinterpret_cast<const uint32_t*>(smem + SCRATCH_TAIL + 316)
                                            : fetch_rows;
                                        const int chunk = static_cast<int>((slot - params.cache_slots) >> ((ef == 64u) ? 6u : 4u));
                                        if (chunk != last_ready_chunk) {
                                            const uint32_t* flag = flags + chunk;
                                            uint32_t ready;
                                            do {
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                                             : "=r"(ready) : "l"(flag) : "memory");
                                                if (ready != epoch + 1) __nanosleep(64);
                                            } while (ready != epoch + 1);
                                            last_ready_chunk = chunk;
                                        }
                                    }
                                }
                                bf16* destination = my_sKV_3[local_row];
                                CUTE_UNROLL
                                for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
                                    cp_async_cacheglobal_l2_prefetch_256B(
                                        kv + tile_idx * 64,
                                        destination + (buf_idx * B_TOPK * D_K + tile_idx * B_TOPK * 64),
                                        is_token_valid[buf_idx][local_row],
                                        cache_policy
                                    );
                                }
                            }
                        };

                        CUTE_NO_UNROLL
                        for (int block_idx = 0; block_idx < num_topk_blocks; block_idx += 2) {
                            load_token_indices(block_idx);
                            const int tile0 = real_blocks - 1 - block_idx;
                            const int tile1 = tile0 - 1;

                            plan.bar_k0_free[0].wait(cur_bar_wait_phase);
                            copy_tiles(tile0, 0, 0, 4);
                            commit_to_mbar(plan.bar_k0_ready[0]);

                            plan.bar_k1_free[1].wait(cur_bar_wait_phase);
                            copy_tiles(tile1, 1, 4, 8);
                            commit_to_mbar(plan.bar_k1_ready[1]);

                            plan.bar_k0_free[1].wait(cur_bar_wait_phase);
                            copy_tiles(tile0, 0, 4, D_K/64);
                            commit_to_mbar(plan.bar_k0_ready[1]);

                            plan.bar_k1_free[0].wait(cur_bar_wait_phase);
                            copy_tiles(tile1, 1, 0, 4);
                            if constexpr (D_QK == 576) copy_tiles(tile1, 1, 8, 9);
                            commit_to_mbar(plan.bar_k1_ready[0]);

                            if (need_mask && idx_in_group == 0) {
                                CUTE_UNROLL
                                for (int buf_idx = 0; buf_idx < 2; ++buf_idx)
                                    CUTE_UNROLL
                                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                                        const int in_tile = local_row * NUM_GROUPS + group_idx;
                                        if (in_tile < B_TOPK)
                                            plan.is_kv_valid[buf_idx][in_tile] = is_token_valid[buf_idx][local_row];
                                    }
                                plan.bar_is_kv_valid_ready.arrive();
                            }

                            cur_bar_wait_phase ^= 1;
                        }
                        if constexpr (kRowPipe3) {
                            ++p3_iter;
                        } else {
                            asm volatile("bar.sync 1, 352;" ::: "memory");
                        }
                    }
                }
            }
        }

        if (enter_mode4) {
            const int idx_in_group_4 = idx_in_warpgroup % 8;
            const int group_idx_4 = idx_in_warpgroup / 8;
            bf16* my_sKV_base_4 = &(make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles<1>{})(group_idx_4, idx_in_group_4 * 8));
            int cur_bar_wait_phase_4 = 1;
            constexpr bool kRowPipe4 = WARP_HOST && HostParams::k_cache_only_static && (!HostParams::k_persist_prep_static || HostParams::k_pre_prep_mode == 2);
            volatile uint32_t* s_rr_4 = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 320);
            uint32_t p4_iter = 0u;
            bool skip_top_sync = WARP_HOST && !start_mode4 && !kRowPipe4;

            CUTE_NO_UNROLL
            for (;;) {
                uint32_t urow;
                if constexpr (kRowPipe4) {
                    const uint32_t slot = p4_iter & 1u;
                    if (idx_in_warpgroup == 0) {
                        if (p4_iter >= 2u) {
                            while (s_rr_4[4] + 1u < p4_iter) __nanosleep(16);
                        }
                        const bool _is_w0 = !HostParams::k_persist_prep_static && (params.cap_opt_wave0_w > 0u && epoch > 0u && blockIdx.y < params.cap_opt_wave0_w);
                        if (_is_w0 && p4_iter == 0u) {
                            s_rr_4[slot] = blockIdx.y;
                        } else {
                            if (_is_w0) {
                                volatile uint32_t* s_rd = reinterpret_cast<volatile uint32_t*>(smem + SCRATCH_TAIL + 316);
                                if (*s_rd == 0u) {
                                    const uint32_t* p_ctrl = reinterpret_cast<const uint32_t*>(params.partial_lse) + 256u;
                                    uint32_t rr;
                                    do {
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rr) : "l"(p_ctrl + 3) : "memory");
                                        if (rr != epoch + 1u) __nanosleep(32);
                                    } while (rr != epoch + 1u);
                                    *s_rd = p_ctrl[5];
                                }
                            }
                            s_rr_4[slot] = atomicAdd(queue, 1u);
                        }
                        __threadfence_block();
                        s_rr_4[2u + slot] = p4_iter + 1u;
                    }
                    asm volatile("bar.sync 2, 128;" ::: "memory");
                    urow = s_rr_4[slot];
                    if (urow >= params.num_rows) break;
                    run_producer_row_4warp(static_cast<int>(urow), cur_bar_wait_phase_4,
                                           my_sKV_base_4, group_idx_4, idx_in_group_4, cache_policy);
                    ++p4_iter;
                } else {
                    if (!skip_top_sync) {
                        if constexpr (HostParams::k_persist_prep_static) {
                            if (idx_in_warpgroup == 32) {
                                const uint32_t next_row = atomicAdd(queue, 1u);
                                if (next_row < params.num_rows) {
                                    const uint32_t* rd_ptr = reinterpret_cast<const uint32_t*>(params.partial_lse) + 512u + next_row;
                                    uint32_t rd;
                                    do {
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rd) : "l"(rd_ptr) : "memory");
                                        if (rd != epoch + 1u) __nanosleep(32);
                                    } while (rd != epoch + 1u);
                                }
                                scratch[1] = next_row;
                            }
                        }
                        __syncthreads();
                    }
                    skip_top_sync = false;
                    urow = scratch[1];
                    if (urow >= params.num_rows) break;
                    run_producer_row_4warp(static_cast<int>(urow), cur_bar_wait_phase_4,
                                           my_sKV_base_4, group_idx_4, idx_in_group_4, cache_policy);
                    __syncthreads();
                }
            }
        }

        if constexpr (!WARP_HOST) cutlass::arch::warpgroup_reg_alloc<168>();
    }
    if (!already_at_exit_sync) __syncthreads();
    if constexpr (WARP_HOST) {
        if (warpgroup_idx == 2) cutlass::arch::warpgroup_reg_alloc<168>();
        __syncthreads();
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}

}  // namespace sm90::prefill::sparse_fwd
