# Expert Caching for Mixture-of-Experts Inference from Disk

**DS635 course project, Semester 3.**

**Team S.U.R.F.**

| Student | Student ID |
|---|---|
| Ummesalma Diwan | 202518017 |
| Shrey Pandya | 202518045 |
| Rajvi Bujad | 202518048 |
| Falak Parmar | 202518053 |

Results as of 2026-11-29.

> **Project thesis:** a Mixture-of-Experts model activates only 8 of its 64 experts per layer for
> each token. A machine that cannot hold the whole model should therefore be able to keep a small
> **cache of K experts** in fast memory and read the rest from disk on demand. This project
> **measures** how well that works. We look at seven design questions on three machines, and
> explain each number by the mechanism that produced it.

Mixture-of-Experts (MoE) models activate only a few experts per token. We built a real expert cache
for **OLMoE-1B-7B** (16 layers × 64 experts, top-8 routing; 1,024 experts, 12.9 GB in 16-bit). We
ran it on three machines:

- an Apple M4 Mac (MLX)
- a Windows laptop with an NVIDIA RTX 5050 (PyTorch, CUDA)
- a Windows laptop with an Intel Arc integrated GPU (PyTorch, XPU)

The cache is real. Only K experts are ever resident, and misses are byte-range reads from the
original safetensors files. The model's output is **bit-identical** to the stock model on every
device.

## How this report is organised

Every axis follows the same four steps, in the same order as a DS635 lab:

1. **Question.** The design decision the axis settles.
2. **Assumption.** What we predicted *before* running anything, and why we believed it.
3. **Experiment.** What we ran, on which settings, and what we measured on each device.
4. **Explanation.** Whether the assumption held, and the mechanism that produced the numbers,
   including where we were wrong.

Four of our seven assumptions turned out wrong or only partly right. We report them as measured
and explain why.

| Axis | Question | Assumption | Verdict |
|---|---|---|---|
| 1 | How large must the cache be? | hit rate plateaus at ~24 experts per layer | **Wrong.** The knee is at 8 per layer, and there is no plateau |
| 2 | Which eviction policy? | LFU beats LRU on one topic, loses on topic changes | **Half right.** LRU wins both |
| 3 | What prefill chunk size? | time to first token is best near C = 128 | **Wrong.** The whole prompt at once is fastest |
| 4 | Can compute hide disk reads? | it hides one miss but not several | **Right.** How much it hides depends on the device |
| 5 | Pin hot experts in fast memory? | a tiered, pinned cache beats one tier | **Wrong at realistic sizes.** LRU wins |
| 6 | Can the router predict ahead? | prefetching helps, with a precision/recall trade-off | **Right.** +16 to +57% speed |
| 7 | Does batching break locality? | yes, so an optimal batch size exists | **Right.** The optimum depends on the device |

## 1. Setup

### 1.1 Model

| | |
|---|---|
| Model | `allenai/OLMoE-1B-7B-0125-Instruct` (Mac: the `mlx-community` F16 conversion; Windows: original BF16) |
| Structure | 16 MoE layers × 64 experts, top-8 routing, hidden size 2048, expert FFN size 1024, no shared expert |
| Expert size | 12.58 MB (gate, up, down projections, 16-bit); 1,024 experts = 12.9 GB |
| Non-expert weights | 0.95 GB, always resident |

**K** is the number of (layer, expert) pairs resident in fast memory, out of 1,024. Per-layer K is
K/16. One decode token needs 8 experts in each of 16 layers, so **K = 128 is the smallest cache that
can hold one token's experts.**

### 1.2 Devices

| Device | Hardware | Fast tier | Framework |
|---|---|---|---|
| Mac | Apple M4, 16 GB unified memory, internal SSD | unified memory | Python 3.14, MLX 0.32.2, F16 |
| Windows dGPU | RTX 5050 Laptop, 8.55 GB VRAM, 16.8 GB RAM, NVMe SSD | VRAM (+ pinned RAM tier, Axis 5) | PyTorch CUDA, BF16 |
| Windows iGPU | Intel Core Ultra 5 125H, Arc iGPU, 16 GB RAM shared with the GPU | shared GPU memory (+ pageable RAM tier, Axis 5) | PyTorch 2.14 XPU, BF16 |

The devices differ in framework, precision and hardware, so **absolute numbers across devices are
not a controlled comparison.** We compare curve shapes and within-device trends, and use absolute
numbers only within one device.

### 1.3 The cache

All three implementations share one framework-free core (`src/moe/common.py`). It holds the
safetensors index, the eviction policies, exact replay, the access recorder and the analysis code.
Only storage and compute differ per device (`src/moe/mlx_cache.py`, `src/moe/torch_cache.py`).

- **Storage.** No repacking. The index parses only the safetensors headers and records the byte
  range of every expert projection. A miss reads those bytes with an unbuffered read that bypasses
  the OS page cache (`F_NOCACHE` on macOS, unbuffered I/O on Windows).
  - On the Mac, the bytes go straight into the cache slot through a zero-copy view of the
    unified-memory buffer.
  - On Windows, they go into pinned host memory and are then copied to the GPU.
- **Residency.** A preallocated bank of exactly K slots. The full expert bank is never in memory.
- **Routing and compute.** Each MoE block is replaced by one that runs the same router math as the
  reference implementation, then computes over slot indices. At the start of every notebook, on
  every device, one layer is checked **bit-exact** (max |diff| = 0.0) against the stock layer.
- **Measurement.** Every MoE call is recorded.
  - An **exact replay** of the recorded routing trace reproduces the real cache's hits, misses and
    evictions, and the notebooks assert this. Replay lets us report hit rates for K values whose
    bank did not fit in memory. These are labelled replay-only.
  - Every timed step is synchronised before the timer is read.

### 1.4 Method

- Each axis has its own prompt set (`experiments/<axis>/prompts.json`), used unchanged on every
  device with the same K values, token counts and batch sizes.
- Each device writes one results file per axis in a shared format.
- All figures below are drawn from those files by `python -m moe.figures`.
- **Colour is always the device: Mac blue, iGPU orange, dGPU green.**

## 2. Axis 1: Cache capacity vs working set

> **Thesis:** the cache needs room for one token's experts before it works at all. After that,
> every extra expert helps about equally, because routing has no small hot set.

### Question

At what K does the working set saturate? In other words, how big must the cache be before more
memory stops paying?

### Assumption

The hit rate would rise steeply up to a knee near **24 experts per layer (K = 384)** and then
plateau. We expected a few experts per layer to be "hot" and a long tail to be rarely used. Past
the knee, the bottleneck would move from disk to compute. Below 8 per layer (K = 128) we expected a
purely I/O-bound system.

### Experiment

- **Cache sizes:** K = 64 to 1,024.
- **Workload:** 12 mixed requests (math, code, chat, writing), 64 new tokens each.
- **Policy:** LRU.
- **Measured:** decode and prefill hit rate, distinct experts in a window of τ tokens, tokens per
  second, and the share of wall time spent reading experts.
- **Replay-only points:** timed runs stop where memory ran out (Mac and dGPU at K = 384, iGPU at
  K = 256). Larger K values are exact replay.

![Hit rate vs K](experiments/axis-1-cache-capacity/figures/hit_rate_vs_K.png)

| Decode hit rate | K = 96 | 128 | 192 | 256 | 384 | 512 | 768 | 1024 |
|---|---|---|---|---|---|---|---|---|
| Mac | 0% | 38% | 40% | 52% | 67% | 79% | 94% | 99.9% |
| dGPU | 0% | 39% | 41% | 52% | 66% | 78% | 93% | 99.9% |
| iGPU | 0% | 38% | 41% | 52% | 66% | 78% | 93% | 99.9% |

![Working set](experiments/axis-1-cache-capacity/figures/working_set.png)

![Timed runs vs K](experiments/axis-1-cache-capacity/figures/time_vs_K.png)

What we measured:

- **Working set.** It grows almost linearly: 128 distinct experts for one token, ~470 within
  8 tokens and ~780 within 32 tokens, on every device.
- **Decode speed.** It rises with K on every device: Mac 2.3 → 4.2 tok/s from K = 64 to 384, dGPU
  1.6 → 4.2.
- **Share of wall time spent reading experts,** at every timed K:

  | Device | Share |
  |---|---|
  | Mac | 78-86% |
  | dGPU | 84-92% |
  | iGPU | 49-73% |

- **Prefill.** The prefill hit rate is at most 10% up to K = 384.
- **Cold vs steady state.** Hit rates for the first request and in steady state are within a few
  points of each other.

### Explanation

**The assumption is not supported.**

- **The knee is at K = 128, not K = 384.** 128 is exactly one token's need: 8 experts × 16 layers.
  Below it, the next token's experts evict the current token's before any of them can be reused,
  so every access misses. The 0% at K = 96 is a hard floor, not noise.
- **There is no plateau after the knee.** Routing spreads over almost every expert within a few
  dozen tokens: ~780 of 1,024 within 32 tokens. There is no small hot set to capture, so each
  extra slot buys about the same number of extra hits until the whole model fits.
- **The bottleneck never moves to compute.** Even at the largest timed K, reading experts is most
  of the wall time on the Mac and dGPU. The iGPU's share is lower only because its compute is much
  slower, not because it reads less.
- **Prefill barely benefits.** A prompt touches nearly every expert in every layer, so the cache
  cannot help it until most of the model is resident.
- **The three devices agree within about one point.** The hit rate is set by the model's routing,
  not by the hardware. The iGPU's K = 256 timing is slowed by memory pressure (Section 9), but its
  hit rate is unaffected.

## 3. Axis 2: Eviction policies

> **Thesis:** OLMoE's routing has recency but little stable frequency structure. LRU is the
> policy to beat, and frequency only helps once a third of the model fits.

### Question

Is routing local enough to justify a smarter eviction policy than FIFO or LRU?

### Assumption

- **H1.** LFU beats LRU on a sustained single-topic stream. A few "syntactic" experts used by
  every token would build up high counts and stay resident.
- **H2.** Under topic changes, un-decayed LFU keeps stale experts from the old topic and falls
  below LRU.

### Experiment

- **Seven policies:** FIFO, LRU, LFU, LFU with decay (half-life 1,024 or 4,096 accesses), and our
  own **router-score-aware (RSA)** policy. RSA evicts the expert with the smallest decayed sum of
  router probability.
- **Two streams:** sustained (12 programming requests) and domain shift (programming → creative
  → technical → math).
- **Measured:** hit rate for every policy over the K sweep (exact replay), plus timed runs at
  K = 256.

![Eviction policies](experiments/axis-2-eviction-policies/figures/hit_vs_K.png)

Best policy by hit rate. The ranking is identical on all three devices, apart from one Mac
tie-break noted in the table.

| K | Sustained | Domain shift | Just after a switch |
|---|---|---|---|
| 128 | LRU (38%) | LRU (34%) | LRU (30%) |
| 192 | RSA-H1024 (42%, LRU 41%) | LRU | LRU (Mac: FIFO by 0.4 pt) |
| 256 | LRU (51%) | LRU (46%) | LRU (45%) |
| 384 | LFU-H1024 (68%) | LFU-H1024 (62%) | LRU (60%) |
| 512 | LFU-H1024 (79%) | LFU-H1024 (75%) | LRU (72%) |

What we measured:

- **Plain LFU** never beats LRU on the sustained stream at any K. It trails LRU by 19 points at
  K = 128.
- **Under domain shift**, plain LFU reaches 12% at K = 128, against 34% for LRU.
- **RSA** is within ~1 point of the best at K = 192-256, but 8 points behind LRU at K = 128.
- **Across devices**, the hit rate of every policy agrees within ~0.5 point.

![Real cost per policy](experiments/axis-2-eviction-policies/figures/real_cost.png)

Timed runs at K = 256:

| Device | Fastest policy |
|---|---|
| dGPU | LRU, on both streams |
| Mac, domain shift | LRU |
| Mac, sustained | RSA-H1024 (4.32 vs 4.13 tok/s), with a hit rate within a point of LRU's |
| iGPU | Speed does not follow hit rate. RSA-H1024 ties LRU on the sustained stream and beats it under domain shift (1.69 vs 1.28 tok/s), with a lower hit rate |

### Explanation

**H1 is not supported.**

- There is no stable set of "syntactic" experts that every token reuses. Frequency counts reward
  experts that were popular in the past, but the next tokens mostly need experts that were used
  recently. LRU tracks that recency directly.
- Only *decayed* LFU wins, and only once K ≥ 384. At that size, the cache holds enough experts
  that a frequency signal, averaged over the recent window, separates the ones worth keeping.

**H2 is supported.**

- Plain and slowly decaying LFU are the worst policies under domain shifts. Experts that were
  popular in the previous topic keep their high counts and block the new topic's experts.
- Right after a switch, LRU is best at every K. It forgets the old topic as fast as the new one
  arrives.

**RSA, our own policy.** RSA tracks LRU at mid-size caches but never clearly beats it, so router
probability adds little beyond recency.

**Timing.**

- On the Mac, the RSA-H1024 win on the sustained stream comes with a hit rate within a point of
  LRU's, so we treat it as noise.
- iGPU timings vary between runs by up to ~45% with identical hit rates (Section 9), so the iGPU
  ranking uses hit rates.

**The ranking is a property of the model.** Every policy's hit rate agrees across devices within
~0.5 point. LRU is the right default. Decayed LFU is worth it only for large caches on a stable
workload.

## 4. Axis 3: Prefill chunk size

> **Thesis:** a prompt is too wide for the cache at almost any chunk size. Prefill is fastest when
> each expert is read as few times as possible, which means the whole prompt in one pass.

### Question

Which prefill chunk size C amortises expert loads best?

### Assumption

Time to first token (TTFT) would fall steeply as C grows to about **C = 128**. Within a chunk,
tokens share experts, so each load is reused more. Beyond C = 128, we expected one chunk to need
more distinct experts than the cache holds. That would force evictions inside the chunk or extra
scratch memory, so TTFT would stop improving, or get worse.

### Experiment

- **Prompts:** two passages of exactly 512 tokens.
- **Chunk sizes:** C = 1 … 512, plus the whole prompt in one pass.
- **Cache:** K = 128 and 256, each from a cold cache.
- **Measured:** TTFT, expert bytes read, distinct experts per chunk, and scratch memory.

![Chunk size](experiments/axis-3-prefill-chunking/figures/chunking.png)

| TTFT at K = 128 | C = 1 | 16 | 128 | 512 | whole prompt | speed-up |
|---|---|---|---|---|---|---|
| Mac | 169 s | 79 s | 24 s | 10.9 s | 6.4 s | 26× |
| dGPU | 231 s | 101 s | 21 s | 8.3 s | 4.5 s | 51× |
| iGPU | 362 s | 157 s | 33 s | 13.7 s | 7.5 s | 48× |

![Distinct experts per chunk](experiments/axis-3-prefill-chunking/figures/distinct.png)

What we measured:

- **TTFT** falls monotonically all the way to whole-prompt prefill on every device.
- **Distinct experts per chunk:** from C = 4, one chunk already needs more experts across 16
  layers than K holds (345 > 256).
- **Expert bytes read** fall from ~580 GB (C = 1) to ~13 GB (whole prompt).
- **Scratch memory** stays under 0.25 GB, even for the whole prompt.

### Explanation

**The assumption is not supported.** There is no optimum near C = 128.

- **The cache is overflowed long before C = 128.** We expected the chunk footprint to pass K
  around C = 128. In fact it passes K = 256 at C = 4. From then on, nothing a chunk loads survives
  until the next chunk.
- **Larger chunks win by reading less.** With no reuse between chunks, the only lever left is how
  many times each expert is read. A bigger chunk serves more tokens per read. The bytes read fall
  about 45-fold (~580 GB to ~13 GB), and TTFT falls with them.
- **Scratch memory is not the limit.** The extra memory we feared never becomes a constraint:
  under 0.25 GB even for the whole prompt.
- **The shape is the same on every device.** The speed-up differs (26× to 51×), because each
  device trades read time against compute differently.

## 5. Axis 4: Overlapping I/O with compute

> **Thesis:** overlap can only hide a read behind compute that exists. A slow GPU hides almost a
> whole miss, and a fast GPU hides nothing. Parallel reads help every device.

### Question

Can computation hide the latency of reading experts from disk?

### Assumption

The original assumption was that a dense **shared expert** runs while routed experts load, and
hides the cost of one miss but not of several. **OLMoE has no shared expert**, so we reframed it:
while the missed experts are read, the experts that were *hits* can already be computed. We
predicted that this compute hides a single miss but not several simultaneous misses.

### Experiment

- **Cache:** K = 256, decoding.
- **Four modes:** synchronous or overlapped, each with 1 or 4 reader threads.
- **Measured:** every MoE call is timed and grouped by m, the number of misses in that call.
  - Compute per call is the median time at m = 0.
  - The share of stall hidden compares overlapped against synchronous time at each m.

![MoE time by misses](experiments/axis-4-io-compute-overlap/figures/moe_time.png)

Share of a call's stall hidden by overlap (1 reader thread, median MoE-call time):

| | compute per call (m = 0) | m = 1 | m = 2 | m = 4 | m = 8 |
|---|---|---|---|---|---|
| Mac | 2.5 ms | 42% | 20% | 15% | 10% |
| dGPU | 1.2 ms | 0% | 0% | 0% | 0% |
| iGPU | 10.4 ms | 94% | 55% | 16% | 0% |

![Throughput by mode](experiments/axis-4-io-compute-overlap/figures/throughput.png)

| Decode tok/s | sync, 1 thread | sync, 4 threads | overlap, 1 | overlap, 4 |
|---|---|---|---|---|
| Mac | 3.01 | 4.55 | 3.56 | **4.76** |
| dGPU | 3.06 | **4.19** | 3.04 | 4.16 |
| iGPU | 1.80 | 2.19 | 1.95 | **2.46** |

What we measured:

- **Four reader threads** raise synchronous decoding by +51% on the Mac, +37% on the dGPU and
  +22% on the iGPU.
- **Windows disk throughput** rises from 3.6 GB/s with one thread to ~8 GB/s with eight.
- **Exactness.**
  - On Windows, every mode gives identical text.
  - On the Mac, overlap with one thread changed 27% of tokens. The other Mac modes are exact.

### Explanation

**The assumption holds.** The amount hidden is set by how much compute there is to hide behind.

- **iGPU.** A call already takes ~10 ms of compute, enough to cover almost all of one ~5 ms read
  (94% hidden).
- **dGPU.** Compute takes ~1 ms per call, so there is nothing to hide a read behind (0% hidden).
- **Several misses.** With 8 misses, the reads add up to far more than one call's compute, and the
  stall is exposed on every device.

**Parallel reads matter more than overlap.** One reader thread does not saturate an NVMe SSD:
throughput more than doubles with more threads. Issuing reads in parallel shortens every miss,
whether or not compute is available to hide it.

**The Mac's changed tokens.** The 27% of tokens that changed under one-thread overlap come from a
different floating-point evaluation order, not from a cache error. The single-layer exactness check
still passes.

## 6. Axis 5: Memory tiering

> **Thesis:** routing shifts with the prompt, so a cache that adapts beats one that pins a
> pre-chosen hot set at every realistic budget. A middle RAM tier only helps if it is bigger than
> the fast tier.

### Question

How should experts be placed across memory tiers (fast memory, RAM, disk)?

### Assumption

A multi-tier cache beats a single tier, if it:

- keeps frequently used experts **pinned** in the fastest tier,
- stages warm experts in an intermediate tier,
- and goes to disk only for the cold tail.

### Experiment

- **Three placements at equal fast-memory budgets B:**
  - **static:** the hottest experts from a separate profiling run are pinned, plus 64 staging
    slots;
  - **hybrid:** half pinned, half LRU;
  - **dynamic:** all LRU.
- **Tiers.** The Mac has two tiers: unified memory and disk. On Windows, a bounded RAM tier sits
  between the fast tier and disk.
- **Measured:** hit rate over the B sweep (exact replay), plus timed runs at B = 192 and 384, with
  and without the RAM tier.

![Tiering hit rate](experiments/axis-5-memory-tiering/figures/hit_rate.png)

| Hit rate (replay, Mac; both Windows devices within 2 pt) | B = 128 | 192 | 256 | 384 | 512 | 576 | 768 |
|---|---|---|---|---|---|---|---|
| static | 13% | 23% | 32% | 49% | 67% | 74% | **90%** |
| hybrid | 13% | 25% | **47%** | **60%** | **71%** | **77%** | 89% |
| dynamic | **35%** | **37%** | **47%** | **60%** | **71%** | 76% | 88% |

![Tiering timing](experiments/axis-5-memory-tiering/figures/timing.png)

![RAM tier](experiments/axis-5-memory-tiering/figures/ram_tier.png)

What we measured:

- **Timed at B = 384:**

  | Device | dynamic | hybrid | static |
  |---|---|---|---|
  | Mac | 4.46 | **4.79** | 4.02 |
  | dGPU (without its RAM tier) | **4.39** | 4.12 | 3.11 |

  At B = 192, dynamic is fastest on every device. The Windows lines in the timing figure are the
  runs with the RAM tier.
- **Preload.** Static and hybrid pay a start-up preload of up to 2.3 s on the Mac. Dynamic pays
  none.
- **RAM tier size.** The laptops had only ~5 GB of RAM available. The RAM tier held 90 experts on
  the dGPU (pinned) and 111 on the iGPU, instead of the planned 256-512.
- **Misses served from RAM:**

  | Placement | Share of misses served from RAM | Speed effect |
  |---|---|---|
  | dynamic | ≈ 0% | 5-10% slower |
  | hybrid | 0-11% | 5-10% slower where it catches nothing |
  | static, dGPU, B = 384 | 22% | +15% tok/s |
  | static, iGPU, B = 192 | 24% | +11% tok/s |

### Explanation

**The assumption is not supported at realistic budgets.**

- **Dynamic or hybrid beats static at every budget up to 576.** The hot set measured on one set of
  prompts is not the hot set of the next prompt, because routing changes with the content (as in
  Axis 2). Pinned slots hold experts that are often not needed, while an LRU slot follows what is
  needed now.
- **Pinning wins only at B = 768,** once 3/4 of the model fits. At that point the pinned set covers
  almost everything any prompt uses.
- **Why the RAM tier failed.** A middle tier only catches what the fast tier evicts. An LRU fast
  tier already keeps the recent experts. A RAM tier *smaller* than that dynamic part adds no new
  recency window, so it catches almost nothing, and moving data through it costs 5-10% speed.
- **Static is the exception.** Its fast tier is mostly pinned, so the RAM tier is its only
  adaptive memory. There it catches real misses and speeds decoding up.
- **The tier could not be tested at a useful size.** A fair test needs a RAM tier larger than the
  fast tier, which needs a machine with more free RAM.

## 7. Axis 6: Router-guided prefetching

> **Thesis:** the router knows which experts are coming before they are needed. Prefetching two
> layers ahead turns that into real speed, but over-predicting wastes the bandwidth it was meant to
> save.

### Question

Can the experts of the next layers be predicted early enough to prefetch them?

### Assumption

There is a window between "router decision known" and "expert needed". Prefetching speculatively
in that window cuts the wait for correctly predicted experts. Wrong guesses waste disk bandwidth,
so there is a **precision/recall trade-off** in how aggressively to prefetch.

### Experiment

- **Predictor:** apply layer L+d's router to layer L's hidden state, for d = 1, 2, 3 layers ahead.
- **Baseline:** the experts the same layer used for the previous token.
- **Prefetching:** real background prefetching at K = 256, varying three settings:
  - P, the number of experts predicted per token;
  - d, how many layers ahead;
  - the number of reader threads.
- **Measured:** recall and precision of the prediction, decode speed, stall time, and the share of
  prefetched experts never used.

![Prediction accuracy](experiments/axis-6-router-prefetching/figures/prediction.png)

![Prefetch cost](experiments/axis-6-router-prefetching/figures/prefetch_cost.png)

| Decode tok/s | none | P8-d1 | P8-d2 | P8-d3 | P12-d2 | P8-d2, 4 threads |
|---|---|---|---|---|---|---|
| Mac | 2.93 | 3.40 | 3.55 | 3.56 | 2.55 | **4.59** (+57%) |
| dGPU | 2.70 | 2.70 | 3.01 | 3.00 | 1.99 | **3.36** (+24%) |
| iGPU | 1.74 | 1.77 | **2.01** (+16%) | 1.98 | 1.47 | 1.60 |

What we measured:

- **Recall at P = 8** is **85% / 80% / 74% for d = 1 / 2 / 3, on all three devices.** The
  previous-token baseline reaches 39-40%.
- **Predicting more experts** raises recall to 86-97% at P = 12-16, but precision falls to ~0.6 at
  P = 12 and ~0.5 at P = 16.
- **Wasted prefetches.** P = 12 wastes 36% of prefetches and is slower than no prefetching on
  every device. With P = 8, 18% of prefetches go unused.
- **Stall time** falls by 40% (Mac), 26% (dGPU) and 24% (iGPU) in the best mode.

### Explanation

**The assumption holds.**

- **Why the router can see ahead.** Consecutive layers' hidden states are close, because each
  layer adds a residual to the same stream. A later layer's router applied to an earlier layer's
  state therefore picks mostly the same experts. Recall is a property of the model, identical on
  all devices, and twice as good as guessing from the previous token.
- **Two layers ahead is the sweet spot.**
  - At d = 1 the prediction is best, but one layer's compute leaves too little time to finish the
    read.
  - At d = 3 there is time, but recall drops to 74%.
- **The trade-off is real.** Asking for 12 experts instead of 8 catches a few more, but over a third
  of the reads are wasted. Those reads compete with the reads that are actually needed, so P = 12
  is slower than not prefetching at all.
- **Threads depend on the device.** Four prefetch threads help the Mac and dGPU but hurt the iGPU.
  On the iGPU the reads and the GPU share the same memory, so more parallel reads probably slow the
  compute down.

## 8. Axis 7: Batch size vs cache contention

> **Thesis:** batching destroys cache locality almost immediately, but a large enough batch shares
> each loaded expert across many requests. Throughput is U-shaped, and the best batch size depends
> on the machine.

### Question

Does batching destroy the locality a cache relies on?

### Assumption

- **Small batches** keep strong locality and high hit rates.
- **As the batch grows,** the union of experts needed per step grows faster than the cache,
  causing thrashing.
- Thrashing could make throughput worse than with smaller batches despite better GPU use, so an
  **optimal batch size** exists.

### Experiment

- **Batches:** real batched decoding of B = 1-16 requests.
- **Cache:** K = 256, 32 new tokens.
- **Measured:** aggregate tokens per second, decode hit rate, experts per layer per step, and
  token agreement with single-request decoding.

![Batching](experiments/axis-7-batch-contention/figures/batching.png)

| Aggregate tok/s | B = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Mac | 3.87 | **4.48** | 2.47 | 3.10 | 3.99 |
| dGPU | 3.08 | 3.56 | 2.08 | 2.83 | **4.48** |
| iGPU | 1.76 | 1.97 | 1.28 | 1.88 | **2.76** |
| Experts per layer per step (all devices) | 8 | 14 | 26 | 38 | 49 |

What we measured:

- **Hit rate.** From B = 4, one step needs ~415 experts, more than K = 256, and the decode hit rate
  is 0% on every device.
- **Throughput** dips at B = 4 on every device and recovers at larger batches. The Mac is fastest
  at B = 2, both Windows devices at B = 16.
- **Token agreement.** 91-95% of tokens match single-request decoding at B = 16, and 100% at
  B ≤ 4.

### Explanation

**The assumption holds:** locality is destroyed exactly as predicted. The optimal batch size exists
but depends on the machine.

- **Why B = 4 is the worst point.** Four requests already need more experts per step than the cache
  holds, so every expert is read again every step. But four requests are too few to share the cost
  of each read.
- **Why it recovers.** As B grows, the experts needed per layer grow sub-linearly (8 → 49 for a
  16× larger batch). Each read now serves more requests.
- **Why the best batch size depends on the machine.**
  - On both Windows devices, this sharing wins by B = 16.
  - On the Mac, the recovery at B = 16 (3.99 tok/s) does not reach B = 2 (4.48). We did not
    isolate which cost limits it.
- **The changed tokens** at large batches come from floating-point rounding in batched kernels,
  not from the cache.

## 9. Cross-device synthesis

| Result | Same on all devices? | Why |
|---|---|---|
| Hit rate vs K, working set, knee at K = 128 | Yes, within ~1 pt | set by the model's routing |
| Policy ranking by hit rate | Yes | routing |
| Prefetch recall | Yes (85 / 80 / 74%) | routing |
| Experts per step under batching | Yes | routing |
| Whole-prompt prefill is fastest | Yes | fewer reads per expert |
| Dynamic placement beats static | Yes | routing |
| How much overlap hides | No: 94% / 42% / 0% | compute time per call |
| Prefetch speed-up, best thread count | No | read bandwidth, memory sharing |
| Best batch size | No: 2 (Mac) vs 16 (Windows) | compute and read throughput |
| Absolute tok/s | No (Mac > dGPU > iGPU) | framework, precision, hardware |

The two groups split cleanly:

- **Everything set by routing is the same on all three machines.** This is also our strongest
  correctness check: three independent implementations, two frameworks and two precisions produce
  the same cache behaviour.
- **Everything set by the balance of compute and I/O depends on the machine.**

**iGPU timing caveats.**

- **Memory pressure at K = 256.** The bank (3.2 GB) left only 3.2 GB of RAM available on the iGPU
  laptop, and router wait time rose from 96 s to 161 s. This explains two results; hit rates are
  unaffected:
  - iGPU decoding at K = 256 is slower than at K = 192 (1.40 vs 1.62 tok/s).
  - Axis 3 at K = 256 with C = 256 / 512 is slower than at K = 128.
- **Noisy runs in Axis 2.** iGPU throughput varies between runs by up to ~45% with identical hit
  rates. The extra time is compute, probably thermal throttling or background load. Policy
  comparisons on the iGPU use hit rates, not speed.

## 10. Limitations

- **Memory limited the timed K.** K ≥ 512 is replay-only on every device. Replay is exact for hit
  rates but gives no timings.
- **Axis 5's RAM tier was small** (90-111 experts), because the laptops had ~5 GB of RAM free.
- **One prompt set and one seed per axis.** Differences of about one point are noise.
- **Warm page cache.** Reads bypass the OS page cache, but we could not flush it (`sudo purge`)
  before runs. The effect is small.
- **Not a controlled cross-device comparison:** MLX F16 vs PyTorch BF16 on different hardware.
- **Model-specific.** OLMoE has no shared expert and does not normalise top-k probabilities.
  Models with shared experts give more compute to overlap with (Axis 4).

## 11. Conclusions

For MoE inference from disk on consumer hardware:

1. **Size the cache in units of one token's need** (here 128 experts). Below that the cache is
   useless; above it, every extra expert helps about equally.
2. **Use LRU.** Add decay-based frequency only for large caches.
3. **Prefill whole prompts.**
4. **Read experts in parallel.** Overlap with compute only where compute per layer is comparable to
   a read.
5. **Prefetch with the next-but-one layer's router** (P = top-k, d = 2).
6. **Prefer dynamic placement** over pinning a hot set.
7. **Choose the batch size per machine.** Batching helps only when the hardware can amortise each
   loaded expert over many requests.

## Reproducing

```bash
pip install -e ".[mac]"        # or ".[windows]"
MOE_SMOKE=1 jupyter nbconvert --to notebook --execute experiments/<axis>/Mac.ipynb   # quick check
python -m moe.figures          # redraw every figure from experiments/<axis>/results/*.json
```

- **Notebooks:** `experiments/<axis>/{Mac,Windows_DGPU,Windows_IGPU}.ipynb`, executed with outputs
  committed.
- **Results:** `experiments/<axis>/results/{mac,windows-dgpu,windows-igpu}.json`.
- **Shared code:** `src/moe/`.
- **Results format and figure specification:** `experiments/README.md`.
