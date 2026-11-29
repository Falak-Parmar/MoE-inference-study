## Axis 5: Memory Hierarchy & Expert Placement

**Research Question:** How does expert placement across GPU VRAM, system RAM, and storage affect inference latency and throughput?
**Hypothesis:** A multi-tier hierarchical cache outperforms single-tier caching by keeping frequently reused experts in the fastest tier, staging warm experts in an intermediate tier, and falling back to disk storage only for cold tails.

**Answer:** Mostly not supported at realistic budgets. **Adapting beats pinning:** a dynamic (LRU) or hybrid fast tier beats pinning a profiled hot set at every budget up to 576 experts, because routing changes with the prompt. A RAM middle tier could only be tested small (90-111 experts) and helped only the static layout.

## Notebooks

`Mac.ipynb`: Mac / MLX, built on the shared `moe` package (`src/moe/mlx_cache.py`, the true K-slot disk-backed cache; see `experiments/README.md`).

`Windows_DGPU.ipynb`: Windows dedicated GPU / PyTorch, the same experiment on `src/moe/torch_cache.py` (K experts in VRAM; misses read unbuffered from disk into pinned RAM, then copied to VRAM). Same prompts and configuration as the Mac; writes `results/windows-dgpu.json`. It has three tiers: the VRAM strategies are run with a pinned-RAM tier of `RAM_TIER` experts between VRAM and disk (`runs`) and without it (`runs_two_tier`). The full tier (`RAM_TIER = 512`) needs about 10.4 GB of RAM available: 6.4 GB for the tier plus `RAM_RESERVE_GB = 4` kept free. The notebook prints the RAM available, shrinks the tier to what fits, and stops with a message if no RAM tier fits at all (`REQUIRE_RAM_TIER`), so close other programs before running it.

`Windows_IGPU.ipynb`: Windows Intel integrated GPU / PyTorch (`xpu`), the same experiment on the same `src/moe/torch_cache.py` (K experts in shared GPU memory, i.e. system RAM the iGPU may use; misses read unbuffered from disk, then copied into the GPU's allocation). Same prompts and configuration as the Mac; K values whose bank does not fit in the free shared memory are replay-only. Writes `results/windows-igpu.json`. Its RAM tier (`runs`) is ordinary RAM in the same 16 GB as the GPU tier, sized to what is left after the largest timed bank; `runs_two_tier` has none.

### Method

* **Mac has two tiers: unified memory and disk** (Windows has three: VRAM or shared GPU memory, RAM, disk; on the iGPU the first two are the same physical RAM).
* At equal fast-tier budgets B = 192, 384, 576 experts, compare **static** (hottest experts from a profiling run pinned + 64 staging slots), **hybrid** (half pinned, half LRU) and **dynamic** (all LRU).
* Profiling and evaluation prompts are disjoint. Real timed runs for every budget whose bank fits in memory at load, plus an exact-replay budget curve (B = 128-768).

### Results

![Hit rate per strategy vs budget](figures/hit_rate.png)

| Hit rate (replay, Mac; both Windows devices within 2 pt) | B = 128 | 192 | 256 | 384 | 512 | 576 | 768 |
|---|---|---|---|---|---|---|---|
| static | 13% | 23% | 32% | 49% | 67% | 74% | **90%** |
| hybrid | 13% | 25% | **47%** | **60%** | **71%** | **77%** | 89% |
| dynamic | **35%** | **37%** | **47%** | **60%** | **71%** | 76% | 88% |

* **Dynamic or hybrid beats static at every budget up to 576.** Pinning a fixed hot set only wins once three quarters of the model fits (B = 768).

![Decode speed, TTFT and start-up per strategy](figures/timing.png)

Timed decode tok/s without a RAM tier (fast tier + disk only):

| Device | B | static | hybrid | dynamic |
|---|---|---|---|---|
| Mac | 192 | 2.89 | 3.03 | **3.32** |
| Mac | 384 | 4.02 | **4.79** | 4.46 |
| Windows dGPU | 192 | 2.09 | 2.20 | **2.68** |
| Windows dGPU | 384 | 3.11 | 4.12 | **4.39** |
| Windows iGPU | 192 | 1.39 | 1.44 | **1.69** |

* At B = 192 dynamic is fastest on every device. At B = 384, where hybrid and dynamic have the same hit rate (60%), hybrid is fastest on the Mac and dynamic on the dGPU.
* Static and hybrid pay a start-up preload (up to 2.4 s on the Mac at B = 384); dynamic pays none.
* Budgets above the largest safe K at load (Mac 414, dGPU 453, iGPU 361) are replay-only: B = 576 everywhere and B = 384 on the iGPU.

![RAM tier](figures/ram_tier.png)

Windows only: decode tok/s with the RAM tier vs without, and the share of fast-tier misses served from RAM:

| Device | B | RAM tier | static | hybrid | dynamic |
|---|---|---|---|---|---|
| Windows dGPU (pinned RAM) | 384 | 90 experts | +15% (22% from RAM) | -6% (0%) | -6% (0%) |
| Windows dGPU (pinned RAM) | 192 | 90 experts | -7% (8%) | -10% (2%) | -5% (0%) |
| Windows iGPU (pageable RAM) | 192 | 111 experts | +11% (24%) | +2% (11%) | -7% (0%) |

* **The RAM tier could not be tested at a useful size.** The laptops had only ~5 GB of RAM available, so the tier held 90 (dGPU) or 111 (iGPU) experts instead of the planned 512 / 256. A tier smaller than the fast tier's dynamic part catches almost nothing for dynamic and little for hybrid, and where it catches nothing it costs 5-10% throughput.
* It does help **static**, whose fast tier is mostly pinned: +15% on the dGPU at B = 384 and +11% on the iGPU at B = 192.
* Testing whether a large middle tier pays off needs a machine with more free RAM.

Full discussion: [Report.md, Axis 5](../../Report.md#6-axis-5-memory-tiering).

### Running

Run All (full configuration: ~45-60 min on an M4 / 16 GB). `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
Results: `results/mac.json`, `results/windows-igpu.json`, `results/windows-dgpu.json` (one file per device; format in `experiments/README.md`). Prompts: `prompts.json` (the same on every device). Figures with every device: `figures/`, made by `python -m moe.figures`.
