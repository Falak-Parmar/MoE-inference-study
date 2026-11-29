## Axis 3: Prefill Granularity & Expert Amortization

**Research Question:** What is the optimal chunk size that maximizes expert reuse without exhausting the tight memory budget?
**Hypothesis:** As chunk size increases ($1 \to 128$), Time to First Token (TTFT) drops non-linearly because the probability of inter-token expert reuse within the chunk approaches 1. However, beyond $C = 128$, the set of unique requested experts exceeds cache capacity, forcing scratchpad memory expansion or intra-chunk evictions.

**Answer:** Not supported. TTFT falls monotonically **all the way to whole-prompt prefill** on every device (26-51× faster than token by token); there is no optimum near C = 128. Prefill whole prompts.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; K values whose bank does not fit in the free shared memory are replay-only. Writes `results/windows-igpu.json`.

### Method

* Two long passages written for this axis, trimmed to exactly 512 tokens.
* Sweep chunk size C = 1 ... 512 and the whole prompt, at K = 128 and 256, each from a cold cache. K = 512 is in the configuration but its bank did not fit in memory at load on any device, so it was skipped.
* Outputs: TTFT, GB read during prefill, reuse ratio (assignments per load), distinct experts per layer call vs uniform routing, chunk footprint across 16 layers vs K, grouped (intra-chunk evicting) calls, scratch memory.

### Results

![TTFT, GB read and scratch memory vs chunk size](figures/chunking.png)

| TTFT at K = 128 | C = 1 | 16 | 128 | 512 | whole prompt | speed-up (C = 1 → whole) |
|---|---|---|---|---|---|---|
| Mac | 169 s | 79 s | 24 s | 10.9 s | 6.4 s | 26× |
| Windows dGPU | 231 s | 101 s | 21 s | 8.3 s | 4.5 s | 51× |
| Windows iGPU | 362 s | 157 s | 33 s | 13.7 s | 7.5 s | 48× |

* **TTFT falls monotonically to whole-prompt prefill on every device.** There is no optimum near C = 128, so the hypothesis is not supported.
* **Why:** from C = 4 a single chunk already needs more experts across the 16 layers than the cache holds (345 > 256), so nothing carries over from one chunk to the next anyway. Larger chunks simply read each expert fewer times: bytes read fall from ~580 GB (C = 1) to ~13 GB (whole prompt).
* Scratch memory stays small (under 0.25 GB) even for the whole prompt, so the "scratchpad expansion" in the hypothesis never becomes a constraint.
* On the iGPU, K = 256 with C = 256 / 512 is slower than K = 128: the larger bank left little RAM free on the 16 GB laptop. Bytes read are unaffected.

![Distinct experts per chunk](figures/distinct.png)

Full discussion: [Report.md, Axis 3](../../Report.md#4-axis-3-prefill-chunk-size).

### Running

Run All (full configuration: ~40-60 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.

**Same prompts on Windows.** Build each prompt exactly as `Mac.ipynb` does. Take the first
`PROMPT_TOKENS` (512) tokens of a passage in `prompts.json` and decode them back to text. Put
`Summarize the following passage in three sentences.\n\n` in front, then apply the chat template.
