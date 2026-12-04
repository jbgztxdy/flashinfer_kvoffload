#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)

if (( $# < 3 || $# > 4 )); then
    echo "Usage: bash $0 TRACE_DIR FLASHMLA_DIR OUTPUT_DIR [both|staged|extlru]" >&2
    exit 2
fi

trace_dir=$(realpath -e "$1")
flashmla=$(realpath -e "$2")
out=$(realpath -m "$3")
method=${4:-both}
case "$method" in
    both|staged|extlru) ;;
    *) echo "Unknown method: $method" >&2; exit 2 ;;
esac

: "${CUDA_HOME:?Set CUDA_HOME to a CUDA toolkit that supports sm_90a}"
cutlass=${H800_REPLAY_CUTLASS_DIR:-"$repo/3rdparty/cutlass"}
test -f "$cutlass/include/cutlass/arch/reg_reconfig.h"
test -f "$flashmla/csrc/kernels/sm90/helpers.h"
test -f "$flashmla/csrc/kernels/defines.h"
test -f "$flashmla/csrc/kerutils/include/kerutils/kerutils.cuh"

mkdir "$out"
cp "$here/"{replay.py,jitter_emu.py,emu_gather.cu,experiment.json} "$out/"
for variant in bucketprep jitter; do
    overlay="$out/include_$variant"
    mkdir "$overlay"
    cp -a "$repo/include/flashinfer" "$overlay/"
    for header in far_link_emu.cuh jitter_latency.h; do
        cp --remove-destination "$here/include/flashinfer/attention/$header" "$overlay/flashinfer/attention/$header"
    done
done
for header in mla_host_batch.cuh cap_flashpipe.cuh cap_flashpipe_config.cuh; do
    cp --remove-destination "$here/include/flashinfer/attention/$header" \
        "$out/include_bucketprep/flashinfer/attention/$header"
done

export H800_REPLAY_TRACE_DIR="$trace_dir" H800_JITTER_FLASHINFER_SRC="$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_PATH="$CUDA_HOME" PATH="$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST=9.0a MAX_JOBS=${MAX_JOBS:-8}
export TMPDIR="$out/tmp" TVM_FFI_CACHE_DIR="$out/tvm_ffi" TORCH_EXTENSIONS_DIR="$out/torch_extensions"
export XDG_CACHE_HOME="$out/cache" PYTHONPYCACHEPREFIX="$out/pycache"
export BENCH_GPU_GUARD=off HOST_FETCH_CTAS=24 HOST_ITEM_ENTRIES=64
unset FLASHINFER_FAR_EMU FLASHINFER_FAR_EMU_JITTER FLASHINFER_FAR_EMU_ARRIVAL
unset H800_CAP_GROUP_HEAD H800_CAP_GROUP_FRONT H800_CAP_HOT_SHIFT H800_CAP_HOT_INLINE H800_CAP_ATTN_KV_BASE
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"

common=(--tier host --local-far --capacity 16384 --requests 128 --mtp 8
        --positions 1024 --passes 3 --drop-first 1 --seeds 42 137 809 --graphs --bandwidths 100)
run_replay() {
    local variant=$1
    shift
    export TUNE_VARIANT="$variant" FLASHINFER_WORKSPACE_BASE="$out/jit_$variant"
    python -u "$out/replay.py" "${common[@]}" "$@" 2>&1 | tee "$out/$variant.log"
}

if [[ "$method" != extlru ]]; then
    export H800_CAP_LRU_CTAS=24 H800_CAP_PREFIX_ROWS=64 H800_CAP_ROW_PREP=1
    export FLASHINFER_EXTRA_CUDAFLAGS="-DFLASHINFER_FAR_EMU -I$CUDA_HOME/include/cccl -I$cutlass/include -I$cutlass/tools/util/include -I$flashmla/csrc -I$flashmla/csrc/kerutils/include"
    run_replay bucketprep --scenario staged --tag staged_r128_b100 --schedules hopper --fetch-ctas 16
fi

if [[ "$method" != staged ]]; then
    export H800_CAP_LRU_CTAS=0 H800_CAP_PREFIX_ROWS=0 H800_CAP_ROW_PREP=0
    unset FLASHINFER_EXTRA_CUDAFLAGS
    run_replay jitter --scenario extlru --tag extlru_r128_b100 --schedules default --fetch-ctas 256 --extlru-emu
fi
