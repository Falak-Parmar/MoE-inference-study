# MoE Inference System: Expert Caching from Disk

**DS635 course project, Semester 3.**

**Team S.U.R.F.**

| Student | Student ID |
|---|---|
| Ummesalma Diwan | 202518017 |
| Shrey Pandya | 202518045 |
| Rajvi Bujad | 202518048 |
| Falak Parmar | 202518053 |

Mixture-of-Experts (MoE) models activate only a few experts per token, so a machine whose memory
cannot hold the whole model can keep a **cache of K experts** in fast memory and read the rest from
disk on demand. We built such a cache for **OLMoE-1B-7B** (16 layers × 64 experts, top-8 routing;
1,024 experts, 12.9 GB in 16-bit) and studied it along seven research axes on three consumer
machines.

The cache is real: only K experts are ever resident, misses are byte-range reads from the original
safetensors files (bypassing the OS page cache), and the model's output is **bit-identical** to the
stock model on every device. The full write-up is [`Report.md`](Report.md).

## Devices

| Device | Hardware | Fast tier (holds the K experts) | Framework |
|---|---|---|---|
| Mac | Apple M4, 16 GB unified memory | unified memory | MLX, F16 |
| Windows dGPU | NVIDIA RTX 5050 Laptop (8 GB VRAM), 16 GB RAM | VRAM (+ pinned RAM tier in Axis 5) | PyTorch + CUDA, BF16 |
| Windows iGPU | Intel Core Ultra 5 125H, Arc integrated GPU, 16 GB shared | shared GPU memory (+ RAM tier in Axis 5) | PyTorch + XPU, BF16 |

The devices differ in framework, precision and hardware, so absolute numbers across devices are not
a controlled comparison: we compare curve shapes and within-device trends.

## Results at a glance

| Axis | Question | Answer (all three devices) |
|---|---|---|
| [1. Cache capacity](experiments/axis-1-cache-capacity/) | At what K does the working set saturate? | Hit rate is 0% below K = 128 (one token's 8 experts per layer), then climbs with no plateau to 99.9% at K = 1,024; I/O stays the bottleneck |
| [2. Eviction policies](experiments/axis-2-eviction-policies/) | Is smarter eviction than LRU worth it? | No: LRU is best at small caches and after topic changes; decayed LFU wins only from K = 384 |
| [3. Prefill chunking](experiments/axis-3-prefill-chunking/) | Which prefill chunk size is best? | The whole prompt: 26-51× faster time to first token than token by token, no optimum in between |
| [4. I/O-compute overlap](experiments/axis-4-io-compute-overlap/) | Can compute hide expert reads? | Only with enough compute: 94% of one miss hidden on the iGPU, 42% on the Mac, 0% on the dGPU; parallel reads help more |
| [5. Memory tiering](experiments/axis-5-memory-tiering/) | Pin hot experts or adapt? | Adapt: dynamic (LRU) beats a pinned hot set up to B = 576; the RAM middle tier could only be tested small |
| [6. Router prefetching](experiments/axis-6-router-prefetching/) | Can the router predict upcoming experts? | Yes: 80% recall two layers ahead; prefetching speeds decoding up 57% (Mac), 24% (dGPU), 16% (iGPU) |
| [7. Batch contention](experiments/axis-7-batch-contention/) | Does batching destroy locality? | Yes from B = 4 (0% hits), but throughput recovers: best batch size 2 (Mac) or 16 (Windows) |

![Hit rate vs cache capacity on all three devices](experiments/axis-1-cache-capacity/figures/hit_rate_vs_K.png)

**What generalises.** Everything that comes from the model's routing (hit rates, working sets,
policy ranking, prefetch accuracy, experts per batch step) agrees within about a point on all three
devices, which also cross-validates the three cache implementations. Everything about speed (how
much overlap hides, the best thread count, the best batch size) depends on the hardware.

**Recommendations** for MoE inference from disk on consumer hardware: size the cache in units of one
token's need; use LRU; prefill whole prompts; read experts in parallel; prefetch with the next-but-one
layer's router; prefer dynamic placement over pinning; choose the batch size per machine.

## Repository layout

```
Report.md                      full write-up: setup, one section per axis, cross-device synthesis
experiments/
  README.md                    shared code, how to run, results format, figure specification
  axis-N-name/                 one folder per axis (1-7)
    README.md                  question, hypothesis, method and results on every device
    Mac.ipynb                  Apple Silicon, MLX
    Windows_DGPU.ipynb         Windows, NVIDIA GPU (cuda), PyTorch
    Windows_IGPU.ipynb         Windows, Intel Arc integrated GPU (xpu), PyTorch
    prompts.json               the axis's workload, the same on every device
    results/<device>.json      everything one device measured (mac, windows-dgpu, windows-igpu)
    figures/*.png              report figures, every device on the same graph
src/moe/                       shared Python package
  common.py                    framework-free core: storage index, eviction policies, exact replay, workloads
  mlx_cache.py                 the disk-backed K-slot expert cache on the Mac (MLX)
  torch_cache.py               the same cache on Windows (PyTorch): dGPU (cuda) and iGPU (xpu)
  results.py                   results file format shared by all devices
  figures.py                   cross-device figures, one colour per device
models/                        model notes; the checkpoint itself is downloaded here (git-ignored)
```

All notebooks are executed with their outputs committed. Every notebook checks one cached layer
bit-exact against the stock layer, and that exact replay of the routing trace reproduces the real
cache's hits, misses and evictions.

## Running

1. Install the shared package from the repository root:
   - Mac: `pip install -e ".[mac]"`
   - Windows dGPU: a CUDA build of PyTorch, then `pip install -e ".[windows]"`
   - Windows iGPU: `pip install torch --index-url https://download.pytorch.org/whl/xpu`, then `pip install -e ".[windows]"`
2. Download the checkpoint into `models/OLMoE-1B-7B-0125-Instruct/`: on the Mac
   `mlx-community/OLMoE-1B-7B-0125-Instruct` (F16), on Windows `allenai/OLMoE-1B-7B-0125-Instruct`
   (BF16). Both are the same model, so routing is comparable.
3. Open an axis notebook for your device and **Run All**. It writes `results/<device>.json`.
   `MOE_SMOKE=1` runs a tiny configuration in a few minutes.
4. Redraw every figure from the results files:

```bash
python -m moe.figures
```

Device-specific setup, memory limits and the results format are in
[`experiments/README.md`](experiments/README.md).
