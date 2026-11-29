## Axis 6: Router-Guided Speculative Prefetching

**Research Question:** If the router's logits for layer N are computed slightly ahead of when layer N's experts are actually needed, can that lookahead window be used to issue prefetch commands before the compute engine stalls on a cache miss?
**Hypothesis:** Speculative prefetching in the window between "router decision known" and "expert needed" reduces transfer wait for correctly predicted experts, but mispredictions waste bandwidth, creating a precision/recall trade-off between prefetch aggressiveness and wasted I/O.

**Answer:** Supported. Running layer L+d's router on layer L's hidden state predicts 85 / 80 / 74% of the experts used d = 1 / 2 / 3 layers later (vs 39% for "same as the last token"). Prefetching two layers ahead speeds decoding up by 57% (Mac), 24% (dGPU) and 16% (iGPU), and predicting more than top-8 wastes enough bandwidth to be slower than no prefetching.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`. Prefetches are loaded by background threads, each with its own pinned buffer and CUDA copy stream, while the GPU computes.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; writes `results/windows-igpu.json`. Prefetches are loaded by background threads with their own XPU copy streams.

This axis was numbered Axis 7 until 2026-11-29 (folder `axis-7-router-prefetching`); the saved notebook outputs still show that path.

### Method

* Predictor: apply layer L+d's router to layer L's hidden state (RMSNorm weight swapped), d = 1, 2, 3; baseline = the experts the same layer used for the previous token.
* Real background prefetching into cache slots (in-flight slots protected from eviction) at K = 256, varying P (experts predicted per token), lookahead d and reader threads. Text is asserted identical in every mode.
* Outputs: offline precision/recall vs P and d, per-layer recall, real stall time, useful vs wasted prefetches, decode tok/s and TTFT.

### Results

![Prediction recall and precision](figures/prediction.png)

* Recall at P = 8 is **85% / 80% / 74% for d = 1 / 2 / 3 on all three devices**, against 39-40% for the previous-token baseline. Prediction accuracy is a property of the model's routing, so it is the same everywhere.
* Predicting more experts raises recall (86-97% at P = 12-16) but precision falls to about 0.6 at P = 12 and 0.5 at P = 16.

![Prefetch cost](figures/prefetch_cost.png)

| Decode tok/s | none | P8-d1 | P8-d2 | P8-d3 | P12-d2 | P8-d2, 4 threads |
|---|---|---|---|---|---|---|
| Mac | 2.93 | 3.40 | 3.55 | 3.56 | 2.55 | **4.59** (+57%) |
| Windows dGPU | 2.70 | 2.70 | 3.01 | 3.00 | 1.99 | **3.36** (+24%) |
| Windows iGPU | 1.74 | 1.77 | **2.01** (+16%) | 1.98 | 1.47 | 1.60 |

| Stall time (s) | none | best mode | change |
|---|---|---|---|
| Mac | 62.7 | 37.4 (P8-d2, 4 threads) | -40% |
| Windows dGPU | 74.2 | 54.9 (P8-d2, 4 threads) | -26% |
| Windows iGPU | 74.9 | 56.6 (P8-d3; P8-d2 56.9) | -24% |

* **Two layers ahead is the sweet spot**: d = 1 leaves too little time for the read to finish, d = 3 loses accuracy.
* **The precision/recall trade-off is real**: P = 12 wastes 36% of its prefetches (about 100 GB of reads) and is slower than no prefetching on every device. With P = 8, 18% of prefetches go unused.
* Four prefetch threads help the Mac and the dGPU but hurt the iGPU, probably because there reads and the GPU share the same memory.
* Text is identical in every mode on every device: prefetching changes only when weights arrive.

Full discussion: [Report.md, Axis 6](../../Report.md#7-axis-6-router-guided-prefetching).

### Running

Run All (full configuration: ~25-35 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
