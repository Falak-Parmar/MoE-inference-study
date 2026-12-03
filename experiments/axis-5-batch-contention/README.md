## Axis 5: Batch Size vs Cache Contention

**Research Question:** As batch size increases, more distinct experts are likely to be activated simultaneously across different sequences in the batch. Does this destroy the locality assumptions that make caching effective?
**Hypothesis:** Small batches preserve strong locality, giving high hit rates. As batch size grows, the union of experts needed per step grows faster than cache capacity, causing thrashing that could make throughput worse than smaller batches despite better GPU utilization, implying an optimal batch size exists.

**Answer:** Supported, but the optimum depends on the hardware. From batch 4 a decode step needs more experts than K = 256 holds and the hit rate is 0% on every device. Throughput dips at B = 4 everywhere, then recovers as more requests share each loaded expert: the best batch size is 2 on the Mac and 16 (or more) on both Windows laptops.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; writes `results/windows-igpu.json`.

This axis was numbered Axis 8 until 2026-11-29 (folder `axis-8-batch-contention`) and Axis 7 until 2026-12-03 (folder `axis-7-batch-contention`); the saved notebook outputs still show those paths.

### Method

* **Real batched decoding** (no simulation): B = 1, 2, 4, 8, 16 left-padded requests (mlx-lm `BatchKVCache` on the Mac, a `DynamicCache` with an attention mask on Windows), 32 new tokens each, at K = 256. K = 512 is in the configuration but its bank did not fit in memory at load on any device, so it was skipped.
* 16 short mixed requests written for this axis (similar length to keep padding small).
* Outputs: aggregate and per-request tok/s, step p50/p95, expert union per layer and per step, decode hit rate, reloads per step (thrash), and token agreement with single-request decoding.

### Results

![Batching: throughput, hit rate, loads and lookups per step](figures/batching.png)

| | B = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Experts per layer per step (all devices) | 8 | 14 | 26 | 38 | 49 |
| Experts per step, 16 layers (all devices) | 128 | 228 | 415-416 | 612-615 | 786-787 |
| Decode hit rate (all devices) | 51% | 51% | 0% | 0% | 0% |
| Mac, aggregate tok/s | 3.87 | **4.48** | 2.47 | 3.10 | 3.99 |
| Windows dGPU, aggregate tok/s | 3.08 | 3.56 | 2.08 | 2.83 | **4.48** |
| Windows iGPU, aggregate tok/s | 1.76 | 1.97 | 1.28 | 1.88 | **2.76** |

* **Locality is destroyed as predicted.** From B = 4 the experts one step needs (~415) exceed K = 256 and every decode lookup misses, on every device. The expert footprint per step is the same on all three devices because it comes from routing.
* **Throughput is U-shaped on every device.** It dips at B = 4, where thrashing starts without enough requests to share each load, and recovers as more requests share each loaded expert. On the Mac the recovery stops short of B = 2; on both Windows laptops B = 16 is the fastest setting. **The optimal batch size is hardware-dependent.**
* Per-request speed falls steadily with B everywhere (Mac 3.87 → 0.25 tok/s from B = 1 to 16), so batching trades latency for throughput.
* Batching changes some tokens through floating-point rounding: 100% of tokens match single-request decoding at B ≤ 4, and 91-95% at B = 16.

Full discussion: [Report.md, Axis 5](../../Report.md#7-axis-5-batch-size-vs-cache-contention).

### Running

Run All (full configuration: ~30-45 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
