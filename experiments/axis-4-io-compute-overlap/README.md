## Axis 4: Compute / I/O Concurrency & Pipeline Overlap

**Research Question:** Can the dense shared-expert computation fully mask asynchronous expert transfer latency?
**Hypothesis:** On high-bandwidth storage, dense shared-expert GEMM execution covers a significant fraction of single-expert miss latency. However, when $k$ routed experts miss simultaneously, aggregate transfer latency exceeds the shared-expert compute window, exposing direct pipeline stalls.

**Answer:** Supported, with a twist: how much of a single miss is hidden depends on how much compute there is to hide behind (94% on the iGPU, 42% on the Mac, 0% on the dGPU). With several misses the stall is exposed everywhere. **Parallel reads help more than overlap** on every device.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`. Here `overlap` keeps each expert's output apart and sums them in the stock order, so every mode is bit-exact (the Mac's `overlap` was not).

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; writes `results/windows-igpu.json`. Every mode is bit-exact here too.

### Method

* **Reframed for OLMoE**, which has no shared expert: once a layer is routed, the compute that can hide its misses is the GEMMs of the experts that were hits, plus other reads in parallel.
* K = 256. Modes: `sync-1`, `sync-4` (parallel reads), `overlap-1`, `overlap-4`. In the `overlap` modes the hit experts are computed while the misses are read: launched with `mx.async_eval` on the Mac, and on Windows queued on the GPU (PyTorch launches kernels asynchronously) while the CPU loads the misses.
* Every MoE call is timed and grouped by m = misses in the call (1-8); exposed stall(m) = T(m) - T(0). Plus a microbenchmark of read latency for m experts with 1-8 threads.

### Results

![MoE call time by number of misses](figures/moe_time.png)

Share of a call's stall hidden by overlap (1 reader thread, median MoE-call time):

| | Compute per call (m = 0) | m = 1 | m = 2 | m = 4 | m = 8 |
|---|---|---|---|---|---|
| Mac | 2.5 ms | 42% | 20% | 15% | 10% |
| Windows dGPU | 1.2 ms | 0% | 0% | 0% | 0% |
| Windows iGPU | 10.4 ms | 94% | 55% | 16% | 0% |

* **The hypothesis holds, and the amount hidden is set by the compute per call.** On the iGPU a call already takes ~10 ms of compute, enough to hide almost all of one ~5 ms read. On the dGPU compute is ~1 ms and there is nothing to hide behind. With 8 misses the stall is exposed everywhere.

![Read latency vs misses and threads](figures/read_latency.png)

![Decode throughput per mode](figures/throughput.png)

| Decode tok/s | sync, 1 thread | sync, 4 threads | overlap, 1 thread | overlap, 4 threads |
|---|---|---|---|---|
| Mac | 3.01 | 4.55 | 3.56 | **4.76** |
| Windows dGPU | 3.06 | **4.19** | 3.04 | 4.16 |
| Windows iGPU | 1.80 | 2.19 | 1.95 | **2.46** |

* **Parallel reads matter more than overlap** on every device (+51% Mac, +37% dGPU, +22% iGPU from 1 to 4 threads, synchronous). Windows disk throughput rises from 3.6 GB/s with one thread to ~8 GB/s with eight.
* **Exactness:** on both Windows devices every mode gives identical text. On the Mac, overlap with one thread changed 27% of tokens (floating-point evaluation order); the other Mac modes are exact.

Full discussion: [Report.md, Axis 4](../../Report.md#5-axis-4-overlapping-io-with-compute).

### Running

Run All (full configuration: ~20-30 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
