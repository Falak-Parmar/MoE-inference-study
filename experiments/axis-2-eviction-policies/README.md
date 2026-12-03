## Axis 2: Eviction Policy & Expert Locality

**Research Question:** Does expert routing exhibit strong enough temporal and spatial locality to justify complex eviction logic over simple FIFO / LRU?
**Hypothesis:** Least Frequently Used (LFU) significantly outperforms LRU on homogeneous, sustained tasks by anchoring core "syntactic" experts. However, during multi-turn domain shifts, un-decayed LFU causes stale experts to remain resident, causing hit rates to degrade below LRU.

**Answer:** Routing has recency but little stable frequency structure. **LRU is the best of FIFO, LRU and LFU** on both streams at K = 256: LFU only ties FIFO on sustained work (H1 not supported) and is the worst policy under domain shifts (H2 supported).

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; K values whose bank does not fit in the free shared memory are replay-only. Writes `results/windows-igpu.json`.

### Method

* Policies: FIFO, LRU, LFU, decayed LFU (half-life 1024 / 4096 accesses) and the new **router-score-aware (RSA)** policy, which evicts the expert with the smallest decayed sum of router-gate probability mass.
* Streams: sustained (12 programming requests) and domain shift (programming -> creative -> technical -> math, 4 each), extending the team's original prompts.
* Every policy runs on the real disk-backed cache at K = 256 (timed; identical text and routing asserted). The notebooks also replay the streams over K = 128-512.
* **Reported here:** FIFO, LRU and LFU in the timed runs at K = 256. The decayed-LFU and RSA policies and the replayed K sweep stay in the results files but are not reported or drawn.
* Outputs: hit rate vs K, post-shift and per-segment hit rates, rolling hit rate, real I/O time and tok/s per policy, locality analysis (frequency skew, reuse time, top-256 domain overlap), H1/H2 checks.

### Results

![Measured hit rate per policy](figures/hit_rate.png)

| Hit rate, K = 256 | FIFO | LRU | LFU |
|---|---|---|---|
| Sustained, Mac | 45% | **51%** | 45% |
| Sustained, Windows dGPU | 45% | **52%** | 45% |
| Sustained, Windows iGPU | 45% | **51%** | 45% |
| Domain shift, Mac | 42% | **46%** | 33% |
| Domain shift, Windows dGPU | 42% | **46%** | 34% |
| Domain shift, Windows iGPU | 41% | **45%** | 33% |

* **LRU is best on both streams and every device**, 4-6 points ahead of FIFO. The only difference between them is that LRU refreshes an expert when it is reused, so recency is the signal that matters.
* **H1 is not supported.** LFU only ties FIFO on the sustained stream and stays 6-7 points behind LRU.
* **H2 is supported.** Under domain shifts LFU is the worst policy, about 12 points behind LRU: experts popular in the previous topic keep their counts and block the new topic's experts.
* Every policy's hit rate agrees across devices within about a point, so the ranking is a property of the model's routing, not the hardware.

Full discussion: [Report.md, Axis 2](../../Report.md#4-axis-2-eviction-policies).

### Running

Run All (full configuration: ~1.5-2 h on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
