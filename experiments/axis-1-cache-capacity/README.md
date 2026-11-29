## Axis 1: Cache Capacity vs Working Set

**Research Question:** At what cache capacity does the working set saturate, and when does adding memory yield diminishing returns?
**Hypothesis:** At low cache sizes ($K < 8$), the system is purely I/O bound. Beyond a critical knee ($K \approx 24$), the hit rate plateaus because tail experts are rarely activated. At this saturation threshold, the primary performance bottleneck abruptly shifts from storage/bus bandwidth to GPU compute.

**Answer:** Not supported. The knee is at 8 experts per layer (K = 128), exactly one token's need, and there is **no plateau** after it: every extra expert helps about equally up to the full model. Reading experts stays the bottleneck at every K we could time.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; K values whose bank does not fit in the free shared memory are replay-only. Writes `results/windows-igpu.json`.

`Windows_DGPU_stageB.ipynb`: the earlier Windows prototype, kept for history only. It holds the complete expert bank in CPU RAM, so it is not a true cache and none of its numbers are used.

### Method

* K is **global** over 1,024 logical experts; the hypothesis numbers are per layer, so they map to global K = 128 (8/layer) and 384 (24/layer).
* Sweep K = 64, 96, 128, 192, 256, 384, 512, 768, 1024 on 12 mixed requests (math, code, chat, writing) x 64 new tokens, LRU.
* Real timed runs for every K whose bank fits in memory at load; exact replay of the recorded access stream for the rest (replay is asserted equal to every real run).
* Outputs: hit rate (overall / prefill / decode) vs K with the knee, decode tok/s, TTFT, I/O vs non-I/O time, working set W(tau), cold vs steady state, per-layer slot occupancy.

### Results

Hit rates come from the model's routing, so they agree across the three devices within about a point. Timings are per device and are not a controlled comparison (MLX F16 vs PyTorch BF16 on different hardware).

![Hit rate vs K](figures/hit_rate_vs_K.png)

| Decode hit rate | K = 64 | 96 | 128 | 192 | 256 | 384 | 512 | 768 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| Mac | 0% | 0% | 38% | 40% | 52% | 67% | 79% | 94% | 99.9% |
| Windows dGPU | 0% | 0% | 39% | 41% | 52% | 66% | 78% | 93% | 99.9% |
| Windows iGPU | 0% | 0% | 38% | 41% | 52% | 66% | 78% | 93% | 99.9% |

* **The knee is K = 128 (8 per layer).** Below it every expert is evicted before it is reused, so the hit rate is 0%. Above it the hit rate climbs steadily with no plateau, so the hypothesis is not supported.
* **There is no small working set.** One token touches 128 distinct experts, 8 tokens about 470 and 32 tokens about 780, on every device.
* **Prefill barely benefits from the cache** (prefill hit rate at most 10% up to K = 384): a prompt touches nearly every expert in every layer.
* Cold (first request) and steady-state hit rates are within a few points of each other.

![Working set](figures/working_set.png)

![Timed runs vs K](figures/time_vs_K.png)

| Decode tok/s (timed) | K = 64 | 96 | 128 | 192 | 256 | 384 | Share of wall time reading experts |
|---|---|---|---|---|---|---|---|
| Mac | 2.34 | 2.36 | 3.33 | 3.36 | 3.79 | 4.23 | 78-86% |
| Windows dGPU | 1.63 | 1.61 | 2.49 | 2.58 | 3.09 | 4.17 | 84-92% |
| Windows iGPU | 1.10 | 1.10 | 1.60 | 1.62 | 1.40 | replay only | 49-73% |

* Decode speed rises with K on every device, but **I/O stays the bottleneck**: no K we could time moves the bottleneck to compute. The iGPU's I/O share is lower only because its compute is much slower.
* Timed runs stop where the bank no longer fit in memory at load (largest safe K: Mac 401, dGPU 453, iGPU 318); K = 512-1024 are replay-only on every device.
* The iGPU's K = 256 run is slower than K = 192 because its 3.2 GB bank left only about 3.2 GB of RAM free and the router wait rose from 96 s to 161 s; its hit rate is unaffected.

![Cold vs steady state](figures/cold_vs_steady.png)

Full discussion: [Report.md, Axis 1](../../Report.md#2-axis-1-cache-capacity-vs-working-set).

### Running

Run All (full configuration: ~30-60 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
