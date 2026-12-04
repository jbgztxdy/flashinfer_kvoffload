# H800 host-batch MLA replay

This source overlay preserves the staged kernel used for the 128-request, 16,384-slot replay at 100 GB/s. The runner uses eight query positions per request, 1,024 positions from each trace, BF16 KV, and CUDA Graph timing. It excludes the first pass for each of seeds 42, 137, and 809. The simulated delay distribution targets a mean of 70 µs, P99.9 of 80 µs, and P99.99 of 100 µs.

Run on an allocated H800 with CUDA, PyTorch, and the SGLang FlashMLA Python extension available. Provide the two GLM-5.3 trace files as `doc*.pt` in the trace directory. The replay expects 84 captured layer/window pairs. The FlashMLA source dependency is revision `3e18517fb055a6c9608eef5a1f1347fb1a047bbd` of [sgl-project/FlashMLA](https://github.com/sgl-project/FlashMLA), including its KerUtils submodule. Set `CUDA_HOME` to the CUDA toolkit and set `H800_REPLAY_CUTLASS_DIR` if CUTLASS is installed outside the FlashInfer checkout.

```bash
srun bash benchmarks/mla_host_batch_h800/run.sh TRACE_DIR FLASHMLA_DIR OUTPUT_DIR
```

The runner creates `OUTPUT_DIR`, builds the include overlays there, and writes per-step timing and validation results to `staged_r128_b100.json` and `extlru_r128_b100.json`. Pass `staged` or `extlru` as the fourth argument to run one method. The staged replay supplies the additional workspace used by its Hopper kernel. The repository's default MLA headers are used outside this replay.
