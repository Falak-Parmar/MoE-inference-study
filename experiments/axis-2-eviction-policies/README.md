## Axis 2: Eviction Policy & Expert Locality

**Research Question:** Does expert routing exhibit strong enough temporal and spatial locality to justify complex eviction logic over simple FIFO / LRU?
**Hypothesis:** Least Frequently Used (LFU) significantly outperforms LRU on homogeneous, sustained tasks by anchoring core "syntactic" experts. However, during multi-turn domain shifts, un-decayed LFU causes stale experts to remain resident, causing hit rates to degrade below LRU.

**Answer:** Routing has recency but little stable frequency structure. **LRU is the policy to beat**: plain LFU never beats it (H1 not supported), and LFU does fall below LRU under domain shifts (H2 supported). Decayed LFU wins only once K ≥ 384.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; K values whose bank does not fit in the free shared memory are replay-only. Writes `results/windows-igpu.json`.

### Method

* Policies: FIFO, LRU, LFU, decayed LFU (half-life 1024 / 4096 accesses) and the new **router-score-aware (RSA)** policy, which evicts the expert with the smallest decayed sum of router-gate probability mass.
* Streams: sustained (12 programming requests) and domain shift (programming -> creative -> technical -> math, 4 each), extending the team's original prompts.
* Every policy runs on the real disk-backed cache at K = 256 (timed; identical text and routing asserted). The K sweep (128-512) uses exact replay of those streams.
* Outputs: hit rate vs K, post-shift and per-segment hit rates, rolling hit rate, real I/O time and tok/s per policy, locality analysis (frequency skew, reuse time, top-256 domain overlap), H1/H2 checks.

### Results

![Hit rate per policy vs K](figures/hit_vs_K.png)

Best policy by hit rate (exact replay; the same on all three devices except one Mac tie-break):

| K | Sustained | Domain shift | Just after a switch |
|---|---|---|---|
| 128 | LRU (38%) | LRU (34%) | LRU (30%) |
| 192 | RSA-H1024 (42%, LRU 41%) | LRU | LRU (Mac: FIFO by 0.4 pt) |
| 256 | LRU (51%) | LRU (46%) | LRU (45%) |
| 384 | LFU-H1024 (68%) | LFU-H1024 (62%) | LRU (60%) |
| 512 | LFU-H1024 (79%) | LFU-H1024 (75%) | LRU (72%) |

* **H1 is not supported.** Plain LFU never beats LRU on the sustained stream at any K, and trails it by 19 points at K = 128. Only *decayed* LFU wins, and only from K = 384.
* **H2 is supported.** Plain and slowly decaying LFU are the worst policies under domain shifts (plain LFU 12% vs LRU 34% at K = 128), and right after a switch LRU is best at every K.
* **RSA**, our router-aware policy, is within about a point of the best at K = 192-256 but 8 points behind LRU at K = 128, and never clearly better than LRU.
* Every policy's hit rate agrees across devices within about half a point, so the ranking is a property of the model's routing, not the hardware.

![Real cost per policy](figures/real_cost.png)

Timed runs at K = 256, decode tok/s (hit rate in brackets, the same on every device):

| Stream | Policy | Mac | Windows dGPU | Windows iGPU |
|---|---|---|---|---|
| sustained | LRU (51%) | 4.13 | **3.46** | **1.91** |
| sustained | RSA-H1024 (50%) | **4.32** | 3.34 | **1.91** |
| sustained | LFU (45%) | 3.95 | 2.86 | 1.55 |
| domain shift | LRU (46%) | **3.75** | **3.08** | 1.28 |
| domain shift | RSA-H1024 (41%) | 3.61 | 2.82 | **1.69** |
| domain shift | LFU (33%) | 3.17 | 2.43 | 0.88 |

* On the **dGPU** LRU is the fastest policy on both streams, and speed follows hit rate.
* On the **Mac** RSA-H1024 was fastest on the sustained stream with a hit rate within a point of LRU's; we treat that as noise. LRU is fastest under domain shift.
* On the **iGPU** speed does not follow hit rate: the same configuration varied by up to ~45% between two full runs with identical hit rates (the extra time is compute, probably thermal throttling or background load). **Compare iGPU policies by hit rate, not speed.** The results file is the rerun of 2026-11-28; the first run is in git history (commit `d6a20ea`).

Full discussion: [Report.md, Axis 2](../../Report.md#3-axis-2-eviction-policies).

### Running

Run All (full configuration: ~1.5-2 h on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.

### Earlier results (previous notebook, superseded)

The previous Axis 2 notebook (in git history) reported, on its own prompt set: un-decayed LFU loses badly at
small K (cold-start pollution), roughly ties LRU at K=256 and edges ahead at K=512 on the sustained workload;
un-decayed LFU falls below LRU on the domain-shift workload at every K; decayed LFU was best at K=256-512 on
domain shifts; routing was only weakly frequency-skewed (Gini about 0.42). The rebuilt notebook re-tests these
claims with the new cache, new prompts and the RSA policy.
