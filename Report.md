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
> **measures** how well that works. We look at five design questions on three machines, and
> explain each number by the mechanism that produced it.

Mixture-of-Experts (MoE) models activate only a few experts per token. We built a real expert cache
for **OLMoE-1B-7B** (16 layers × 64 experts, top-8 routing; 1,024 experts, 12.9 GB in 16-bit). We
ran it on three machines:

- an Apple M4 Mac (MLX)
- a Windows laptop with an NVIDIA RTX 5050 (PyTorch, CUDA)
- a Windows laptop with an Intel Arc integrated GPU (PyTorch, XPU)

The cache is real. Only K experts are ever resident, and misses are byte-range reads from the
original safetensors files. The model's output is **bit-identical** to the stock model on every
device. Every number in this report comes from a timed run.

## How this report is organised

Every axis follows the same three steps:

1. **Question.** The design decision the axis settles.
2. **Experiment.** What we ran, on which settings, and what we measured on each device.
3. **Explanation.** The answer, and the mechanism that produced the numbers.

| Axis | Question | Answer |
|---|---|---|
| 1 | How large must the cache be? | At least one token's experts (K = 128); after that, no plateau |
| 2 | Which eviction policy? | LRU, ahead of FIFO and LFU on both workloads |
| 3 | What prefill chunk size? | The whole prompt at once, 26-51× faster than token by token |
| 4 | Can the router predict ahead? | Yes: 85 / 80 / 74% recall, +11 to +21% decode speed |
| 5 | Does batching break locality? | Yes, from B = 4; the best batch size is 2 (Mac) or 16 (Windows) |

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
| Windows dGPU | RTX 5050 Laptop, 8.55 GB VRAM, 16.8 GB RAM, NVMe SSD | VRAM | PyTorch CUDA, BF16 |
| Windows iGPU | Intel Core Ultra 5 125H, Arc iGPU, 16 GB RAM shared with the GPU | shared GPU memory | PyTorch 2.14 XPU, BF16 |

The devices differ in framework, precision and hardware, so **absolute numbers across devices are
not a controlled comparison.** We compare curve shapes and within-device trends, and use absolute
numbers only within one device.

### 1.3 The cache

All three implementations share one framework-free core (`src/moe/common.py`). It holds the
safetensors index, the eviction policies, the access recorder and the analysis code. Only storage
and compute differ per device (`src/moe/mlx_cache.py`, `src/moe/torch_cache.py`).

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
- **Measurement.** Every MoE call is recorded, and every timed step is synchronised before the
  timer is read.

### 1.4 Method

- Each axis has its own prompt set (`experiments/<axis>/prompts.json`), used unchanged on every
  device with the same K values, token counts and batch sizes.
- Each device writes one results file per axis in a shared format.
- All figures below are drawn from those files by `python -m moe.figures`.
- **Colour is always the device: Mac blue, iGPU orange, dGPU green.**

## 2. Key findings

1. **Routing behaviour is a property of the model, not the hardware.** Hit rates, working sets,
   prefetch accuracy and the expert footprint of a batch agree within about one point on all three
   devices. This also cross-validates the three independent cache implementations.
2. **There is no small working set.** The hit rate is 0% below K = 128 (8 experts per layer,
   exactly one token's need), jumps to 38% at K = 128 and keeps climbing to 66-67% at K = 384,
   with no plateau. Reading experts is 49-92% of decode time at every K we timed.
3. **LRU is the eviction policy to use.** At K = 256 it beats FIFO and LFU on both workloads. LFU
   is worst after a topic change: 33% against 46% for LRU.
4. **Prefill should process the whole prompt at once:** 26-51× faster time to first token than
   token by token, with no optimum at intermediate chunk sizes.
5. **The router can see ahead.** Running layer L+d's router on layer L's hidden state predicts
   85 / 80 / 74% of the experts used d = 1 / 2 / 3 layers later (vs 39% for "same as the last
   token"). Prefetching on that signal speeds decoding up by 21% (Mac), 11% (dGPU) and 16% (iGPU).
6. **Batching destroys cache locality but can still pay.** From batch 4, a decode step touches
   more experts than K = 256 holds and the hit rate is 0%. Throughput dips at B = 4 on every
   device; how far it recovers by B = 16 depends on the hardware.

## 3. Axis 1: Cache capacity vs working set

> **Thesis:** the cache needs room for one token's experts before it works at all. After that,
> every extra expert helps about equally, because routing has no small hot set.

### Question

At what K does the working set saturate? In other words, how big must the cache be before more
memory stops paying?

### Experiment

- **Cache sizes:** K = 64 to 384 on the Mac and dGPU, 64 to 256 on the iGPU. Larger banks did not
  fit in memory.
- **Workload:** 12 mixed requests (math, code, chat, writing), 64 new tokens each.
- **Policy:** LRU.
- **Measured:** decode and prefill hit rate, distinct experts in a window of τ tokens, tokens per
  second, and the share of wall time spent reading experts.

![Hit rate vs K](experiments/axis-1-cache-capacity/figures/hit_rate_vs_K.png)

| Decode hit rate | K = 64 | 96 | 128 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|
| Mac | 0% | 0% | 38% | 40% | 52% | 67% |
| dGPU | 0% | 0% | 39% | 41% | 52% | 66% |
| iGPU | 0% | 0% | 38% | 41% | 52% | not timed |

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

**Answer:** the cache needs K = 128 to work at all, and there is no plateau after that.

- **The knee is at K = 128.** 128 is exactly one token's need: 8 experts × 16 layers.
  Below it, the next token's experts evict the current token's before any of them can be reused,
  so every access misses. The 0% at K = 96 is a hard floor, not noise.
- **There is no plateau after the knee.** Routing spreads over most experts within a few dozen
  tokens: ~780 of 1,024 within 32 tokens. There is no small hot set to capture, so each extra slot
  keeps buying hits, up to the largest K we could time.
- **The bottleneck never moves to compute.** Even at the largest timed K, reading experts is most
  of the wall time on the Mac and dGPU. The iGPU's share is lower only because its compute is much
  slower, not because it reads less.
- **Prefill barely benefits.** A prompt touches nearly every expert in every layer, so the cache
  cannot help it until most of the model is resident.
- **The three devices agree within about one point.** The hit rate is set by the model's routing,
  not by the hardware. The iGPU's K = 256 timing is slowed by memory pressure (Section 8), but its
  hit rate is unaffected.

## 4. Axis 2: Eviction policies

> **Thesis:** OLMoE's routing has recency but little stable frequency structure. LRU is the
> policy to beat.

### Question

Is routing local enough that the eviction policy matters, and which of FIFO, LRU and LFU fits it?

### Experiment

- **Three policies:**
  - **FIFO** evicts the expert loaded longest ago.
  - **LRU** evicts the expert used longest ago.
  - **LFU** evicts the expert used least often.
- **Two streams:** sustained (12 programming requests) and domain shift (programming → creative
  → technical → math).
- **Measured:** hit rate of each policy in timed runs at K = 256.

![Eviction policies](experiments/axis-2-eviction-policies/figures/hit_rate.png)

| Hit rate, K = 256 | FIFO | LRU | LFU |
|---|---|---|---|
| Sustained, Mac | 45% | **51%** | 45% |
| Sustained, dGPU | 45% | **52%** | 45% |
| Sustained, iGPU | 45% | **51%** | 45% |
| Domain shift, Mac | 42% | **46%** | 33% |
| Domain shift, dGPU | 42% | **46%** | 34% |
| Domain shift, iGPU | 41% | **45%** | 33% |

What we measured:

- **LRU is best on both streams and every device,** 4-6 points ahead of FIFO.
- **LFU ties FIFO** on the sustained stream and is **worst under domain shift**, about 12 points
  behind LRU.
- **Across devices**, the hit rate of every policy agrees within ~1 point.

### Explanation

**Answer:** LRU. Recency is the signal that matters; frequency hurts once the workload changes.

- **Why LRU beats FIFO.** The two differ only in that LRU refreshes an expert each time it is
  used. That refresh is worth 4-6 points, so experts that were just used are the ones most likely
  to be used again.
- **Why LFU gains nothing.** There is no stable set of experts that every token reuses. Frequency
  counts reward experts that were popular in the past, while the next tokens mostly need experts
  that were used recently.
- **Why LFU is worst after a topic change.** Experts that were popular in the previous topic keep
  their high counts and block the new topic's experts. LRU forgets the old topic as fast as the
  new one arrives.
- **The ranking is a property of the model.** Every policy's hit rate agrees across devices, so
  LRU is the right default everywhere.

## 5. Axis 3: Prefill chunk size

> **Thesis:** a prompt is too wide for the cache at almost any chunk size. Prefill is fastest when
> each expert is read as few times as possible, which means the whole prompt in one pass.

### Question

Which prefill chunk size C amortises expert loads best?

### Experiment

- **Prompts:** two passages of exactly 512 tokens.
- **Chunk sizes:** C = 1 … 512, plus the whole prompt in one pass.
- **Cache:** K = 128 and 256, each from a cold cache.
- **Measured:** TTFT, expert bytes read, and the chunk footprint (distinct experts one chunk
  touches across 16 layers).

![Chunk size](experiments/axis-3-prefill-chunking/figures/chunking.png)

| TTFT at K = 128 | C = 1 | 16 | 128 | 512 | whole prompt | speed-up |
|---|---|---|---|---|---|---|
| Mac | 169 s | 79 s | 24 s | 10.9 s | 6.4 s | 26× |
| dGPU | 231 s | 101 s | 21 s | 8.3 s | 4.5 s | 51× |
| iGPU | 362 s | 157 s | 33 s | 13.7 s | 7.5 s | 48× |

![Chunk footprint](experiments/axis-3-prefill-chunking/figures/chunk_footprint.png)

What we measured:

- **TTFT** falls monotonically all the way to whole-prompt prefill on every device.
- **Chunk footprint:** from C = 4, one chunk already touches more experts across 16 layers than
  K holds (345 > 256).
- **Expert bytes read** fall from ~580 GB (C = 1) to ~13 GB (whole prompt).

### Explanation

**Answer:** prefill the whole prompt in one pass. There is no optimum chunk size in between.

- **The cache overflows almost at once.** The chunk footprint passes K = 256 already at C = 4.
  From then on, nothing a chunk loads survives until the next chunk.
- **Larger chunks win by reading less.** With no reuse between chunks, the only lever left is how
  many times each expert is read. A bigger chunk serves more tokens per read. The bytes read fall
  about 45-fold (~580 GB to ~13 GB), and TTFT falls with them.
- **The shape is the same on every device.** The speed-up differs (26× to 51×), because each
  device trades read time against compute differently.

## 6. Axis 4: Router-guided prefetching

> **Thesis:** the router knows which experts are coming before they are needed. Prefetching two
> layers ahead turns that into real speed, but over-predicting wastes the bandwidth it was meant to
> save.

### Question

Can the experts of the next layers be predicted early enough to prefetch them?

### Experiment

- **Predictor:** apply layer L+d's router to layer L's hidden state, for d = 1, 2, 3 layers ahead.
- **Baseline:** the experts the same layer used for the previous token.
- **Prefetching:** real background prefetching at K = 256 with one reader thread, varying two
  settings:
  - P, the number of experts predicted per token;
  - d, how many layers ahead.
- **Measured:** recall and precision of the prediction, decode speed, stall time, and the share of
  prefetched experts never used.

![Prediction accuracy](experiments/axis-4-router-prefetching/figures/prediction.png)

![Prefetch cost](experiments/axis-4-router-prefetching/figures/prefetch_cost.png)

| Decode tok/s | none | P8-d1 | P8-d2 | P8-d3 | P12-d2 |
|---|---|---|---|---|---|
| Mac | 2.93 | 3.40 | 3.55 | **3.56** (+21%) | 2.55 |
| dGPU | 2.70 | 2.70 | **3.01** (+11%) | 3.00 | 1.99 |
| iGPU | 1.74 | 1.77 | **2.01** (+16%) | 1.98 | 1.47 |

What we measured:

- **Recall at P = 8** is **85% / 80% / 74% for d = 1 / 2 / 3, on all three devices.** The
  previous-token baseline reaches 39-40%.
- **Predicting more experts** raises recall to 86-97% at P = 12-16, but precision falls to ~0.6 at
  P = 12 and ~0.5 at P = 16.
- **Wasted prefetches.** P = 12 wastes 36% of prefetches and is slower than no prefetching on
  every device. With P = 8, d = 2, 18-19% of prefetches go unused.
- **Stall time** with P = 8, d = 2 falls by 14% (Mac), 13% (dGPU) and 24% (iGPU).

### Explanation

**Answer:** yes. Predicting the top 8 two layers ahead gives the best speed-up; predicting more
wastes reads.

- **Why the router can see ahead.** Consecutive layers' hidden states are close, because each
  layer adds a residual to the same stream. A later layer's router applied to an earlier layer's
  state therefore picks mostly the same experts. Recall is a property of the model, identical on
  all devices, and twice as good as guessing from the previous token.
- **Two layers ahead is the sweet spot.**
  - At d = 1 the prediction is best, but one layer's compute leaves too little time to finish the
    read.
  - At d = 3 there is time, but recall drops to 74%, so it only ties d = 2.
- **The trade-off is real.** Asking for 12 experts instead of 8 catches a few more, but over a third
  of the reads are wasted. Those reads compete with the reads that are actually needed, so P = 12
  is slower than not prefetching at all.

## 7. Axis 5: Batch size vs cache contention

> **Thesis:** batching destroys cache locality almost immediately, but a large enough batch shares
> each loaded expert across many requests. Throughput is U-shaped, and the best batch size depends
> on the machine.

### Question

Does batching destroy the locality a cache relies on?

### Experiment

- **Batches:** real batched decoding of B = 1-16 requests. Each decode step produces one token for
  every request, so a step routes B tokens.
- **Cache:** K = 256, 32 new tokens.
- **Measured:** aggregate tokens per second, decode hit rate, experts per layer per step, and
  token agreement with single-request decoding.

![Batching](experiments/axis-5-batch-contention/figures/batching.png)

| Aggregate tok/s | B = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Mac | 3.87 | **4.48** | 2.47 | 3.10 | 3.99 |
| dGPU | 3.08 | 3.56 | 2.08 | 2.83 | **4.48** |
| iGPU | 1.76 | 1.97 | 1.28 | 1.88 | **2.76** |
| Experts per layer per step (all devices) | 8 | 14 | 26 | 38 | 49 |

What we measured:

- **Hit rate.** From B = 4, one step touches ~415 experts across 16 layers, more than K = 256,
  and the decode hit rate is 0% on every device.
- **Throughput** dips at B = 4 on every device and recovers at larger batches. The Mac is fastest
  at B = 2, both Windows devices at B = 16.
- **Token agreement.** 91-95% of tokens match single-request decoding at B = 16, and 100% at
  B ≤ 4.

### Explanation

**Answer:** yes. Locality is gone from batch 4. An optimal batch size exists, but it depends on
the machine.

- **Why the hit rate drops to exactly 0%.** Layers run in the same order every step. Between one
  use of an expert and the same layer in the next step, the other layers bring in more distinct
  experts than K = 256 holds, so LRU has always evicted it.
- **Why B = 4 is the worst point.** Every expert is now read again every step, but four requests
  are too few to share the cost of each read.
- **Why it recovers.** As B grows, the experts needed per layer grow sub-linearly (8 → 49 for a
  16× larger batch). Each read now serves more requests.
- **Why the best batch size depends on the machine.**
  - On both Windows devices, this sharing wins by B = 16.
  - On the Mac, the recovery at B = 16 (3.99 tok/s) does not reach B = 2 (4.48). We did not
    isolate which cost limits it.
- **The changed tokens** at large batches come from floating-point rounding in batched kernels,
  not from the cache.

## 8. Cross-device synthesis

| Result | Same on all devices? | Why |
|---|---|---|
| Hit rate vs K, working set, knee at K = 128 | Yes, within ~1 pt | set by the model's routing |
| Policy ranking by hit rate | Yes | routing |
| Prefetch recall | Yes (85 / 80 / 74%) | routing |
| Experts per step under batching | Yes | routing |
| Whole-prompt prefill is fastest | Yes | fewer reads per expert |
| Prefetch speed-up | No: +21 / +11 / +16% | balance of read time and compute |
| Best batch size | No: 2 (Mac) vs 16 (Windows) | compute and read throughput |
| Absolute tok/s | No (Mac > dGPU > iGPU) | framework, precision, hardware |

The two groups split cleanly:

- **Everything set by routing is the same on all three machines.** This is also our strongest
  correctness check: three independent implementations, two frameworks and two precisions produce
  the same cache behaviour.
- **Everything set by the balance of compute and I/O depends on the machine.**

**iGPU timing caveat: memory pressure at K = 256.** The bank (3.2 GB) left only 3.2 GB of RAM
available on the iGPU laptop, and router wait time rose from 96 s to 161 s. This explains two
results; hit rates are unaffected:

- iGPU decoding at K = 256 is slower than at K = 192 (1.40 vs 1.62 tok/s).
- Axis 3 at K = 256 with C = 256 / 512 is slower than at K = 128.

## 9. Limitations

- **Memory limited the timed K.** Banks above K = 384 (K = 256 on the iGPU) did not fit in memory,
  so the hit-rate curve stops there. We report no numbers beyond it.
- **One cache size for policies.** Axis 2 compares the policies at K = 256 only.
- **One prompt set and one seed per axis.** Differences of about one point are noise.
- **Warm page cache.** Reads bypass the OS page cache, but we could not flush it (`sudo purge`)
  before runs. The effect is small.
- **Not a controlled cross-device comparison:** MLX F16 vs PyTorch BF16 on different hardware.
- **Model-specific.** OLMoE has no shared expert and does not normalise top-k probabilities.

## 10. Conclusions

For MoE inference from disk on consumer hardware:

1. **Size the cache in units of one token's need** (here 128 experts). Below that the cache is
   useless; above it, every extra expert keeps helping.
2. **Use LRU.** Frequency-based eviction gains nothing and suffers after topic changes.
3. **Prefill whole prompts.**
4. **Prefetch with the next-but-one layer's router** (P = top-k, d = 2).
5. **Choose the batch size per machine.** Batching helps only when the hardware can amortise each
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
