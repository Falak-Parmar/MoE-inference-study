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

## Summary

Mixture-of-Experts (MoE) models activate only a few experts per token, so a machine whose memory
cannot hold the whole model can, in principle, keep a small **cache of K experts** in fast memory and
read the rest from disk on demand. We built such a cache for **OLMoE-1B-7B** (16 layers × 64 experts,
top-8 routing; 1,024 experts, 12.9 GB in 16-bit) and measured seven questions about it on **three
machines**: an Apple M4 Mac (MLX), a Windows laptop with an NVIDIA RTX 5050 (PyTorch, CUDA) and a
Windows laptop with an Intel Arc integrated GPU (PyTorch, XPU).

The cache is real: only K experts are ever resident, misses are byte-range reads from the original
safetensors files, and the model's output is **bit-identical** to the stock model on every device.

Main findings:

1. **Routing behaviour is a property of the model, not the hardware.** Hit rates, working sets,
   prefetch accuracy and the expert footprint of a batch agree within about one point on all three
   devices. This also cross-validates the three independent cache implementations.
2. **There is no small working set.** The hit rate is 0% below K = 128 (8 experts per layer, exactly
   one token's need), jumps to 38% at K = 128 and then climbs steadily to 99.9% at K = 1,024 with no
   plateau. Reading experts is 49-92% of decode time at every K we could time.
3. **LRU is the eviction policy to beat.** No frequency-based policy wins at small caches or after a
   topic change; decayed LFU only helps once a third or more of the model fits.
4. **Prefill should process the whole prompt at once:** 26-51× faster time to first token than
   token-by-token, with no optimum at intermediate chunk sizes.
5. **Hiding I/O needs compute to hide behind.** Parallel reads help everywhere. Overlapping reads
   with compute hides 94% of a single miss on the slow iGPU, about 40% on the Mac and nothing on the
   fast dGPU.
6. **The router can see ahead.** Running layer L+d's router on layer L's hidden state predicts
   85 / 80 / 74% of the experts used d = 1 / 2 / 3 layers later (vs 39% for "same as the last
   token"). Prefetching on that signal speeds decoding up by 57% (Mac), 24% (dGPU) and 16% (iGPU).
7. **Batching destroys cache locality but can still pay.** From batch 4, a decode step needs more
   experts than K = 256 holds and the hit rate is 0%. Throughput dips at B = 4 on every device; how
   far it recovers by B = 16 depends on the hardware.

## 1. Background and setup

### 1.1 Model

| | |
|---|---|
| Model | `allenai/OLMoE-1B-7B-0125-Instruct` (Mac: the `mlx-community` F16 conversion; Windows: original BF16) |
| Structure | 16 MoE layers × 64 experts, top-8 routing, hidden size 2048, expert FFN size 1024, no shared expert |
| Expert size | 12.58 MB (gate, up, down projections, 16-bit); 1,024 experts = 12.9 GB |
| Non-expert weights | 0.95 GB, always resident |

**K** is the number of (layer, expert) pairs resident in fast memory, out of 1,024. Per-layer K = K/16.
One decode token needs 8 experts in each of 16 layers, so **K = 128 is the smallest cache that can
hold one token's experts.**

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

All three implementations share one framework-free core (`src/moe/common.py`): the safetensors
index, the eviction policies, exact replay, the access recorder and the analysis code. Only storage
and compute differ per device (`src/moe/mlx_cache.py`, `src/moe/torch_cache.py`).

- **Storage.** No repacking. The index parses only the safetensors headers and records the byte
  range of every expert projection. A miss reads those bytes with an unbuffered read that bypasses
  the OS page cache (`F_NOCACHE` on macOS, unbuffered I/O on Windows). On the Mac the bytes go
  straight into the cache slot through a zero-copy view of the unified-memory buffer; on Windows
  they go into pinned host memory and are then copied to the GPU.
- **Residency.** A preallocated bank of exactly K slots. The full expert bank is never in memory.
- **Routing and compute.** Each MoE block is replaced by one that runs the same router math as the
  reference implementation and then computes over slot indices. One layer is checked
  **bit-exact** (max |diff| = 0.0) against the stock layer at the start of every notebook, on every
  device.
- **Measurement.** Every MoE call is recorded. An **exact replay** of the recorded routing trace
  reproduces the real cache's hits, misses and evictions; the notebooks assert this, which lets us
  report hit rates for K values whose bank did not fit in memory. These are labelled replay-only.
  Every timed step is synchronised before the timer is read.

### 1.4 Method

Each axis has its own prompt set (`experiments/<axis>/prompts.json`), used unchanged on every
device, with the same K values, token counts and batch sizes. Each device writes one results file
per axis in a shared format; all figures below are drawn from those files by
`python -m moe.figures`. **Colour is always the device: Mac blue, iGPU orange, dGPU green.**

## 2. Axis 1: Cache capacity vs working set

**Question.** At what K does the working set saturate? **Hypothesis:** the hit rate plateaus at a
knee around 24 experts per layer (K = 384), after which the bottleneck moves from I/O to compute.

**Setup.** K = 64 to 1,024, 12 mixed requests (math, code, chat, writing) × 64 new tokens, LRU.

![Hit rate vs K](experiments/axis-1-cache-capacity/figures/hit_rate_vs_K.png)

| Decode hit rate | K = 96 | 128 | 192 | 256 | 384 | 512 | 768 | 1024 |
|---|---|---|---|---|---|---|---|---|
| Mac | 0% | 38% | 40% | 52% | 67% | 79% | 94% | 99.9% |
| dGPU | 0% | 39% | 41% | 52% | 66% | 78% | 93% | 99.9% |
| iGPU | 0% | 38% | 41% | 52% | 66% | 78% | 93% | 99.9% |

- The knee is at **K = 128, 8 per layer**, the size of one token's need; below it every expert is
  evicted before it is reused. **There is no plateau** after the knee, so the hypothesis is not
  supported: routing spreads over almost all experts within a few dozen tokens.
- The working set grows almost linearly: 128 distinct experts for one token, ~470 within 8 tokens,
  ~780 within 32 tokens, on every device.

![Working set](experiments/axis-1-cache-capacity/figures/working_set.png)

![Timed runs vs K](experiments/axis-1-cache-capacity/figures/time_vs_K.png)

- Decode speed rises with K on every device (Mac 2.3 → 4.2 tok/s from K = 64 to 384; dGPU
  1.6 → 4.2). **I/O stays the bottleneck**: reading experts is 78-86% of wall time on the Mac and
  84-92% on the dGPU at every timed K. On the iGPU it is 49-73%, because its compute is much
  slower.
- Prefill barely benefits from the cache (hit rate at most 10% up to K = 384): a prompt touches
  nearly every expert in every layer.
- Cold (first request) and steady-state hit rates are within a few points of each other.
- Timed runs stop where memory ran out (Mac and dGPU K = 384, iGPU K = 256); larger K values are
  replay-only. The iGPU's K = 256 point is slowed by memory pressure (Section 9).

## 3. Axis 2: Eviction policies

**Question.** Is routing local enough to justify smarter eviction than FIFO / LRU? **Hypotheses.**
H1: LFU beats LRU on a sustained single-topic stream. H2: under topic changes un-decayed LFU keeps
stale experts and falls below LRU.

**Setup.** Seven policies: FIFO, LRU, LFU, LFU with decay (half-life 1,024 or 4,096 accesses) and
a new **router-score-aware (RSA)** policy that evicts the expert with the smallest decayed sum of
router probability. Two streams: sustained (12 programming requests) and domain shift
(programming → creative → technical → math). Timed runs at K = 256; the K sweep is exact replay.

![Eviction policies](experiments/axis-2-eviction-policies/figures/hit_vs_K.png)

Best policy by hit rate (identical on all three devices, except one Mac tie-break noted):

| K | Sustained | Domain shift | Just after a switch |
|---|---|---|---|
| 128 | LRU (38%) | LRU (34%) | LRU (30%) |
| 192 | RSA-H1024 (42%, LRU 41%) | LRU | LRU (Mac: FIFO by 0.4 pt) |
| 256 | LRU (51%) | LRU (46%) | LRU (45%) |
| 384 | LFU-H1024 (68%) | LFU-H1024 (62%) | LRU (60%) |
| 512 | LFU-H1024 (79%) | LFU-H1024 (75%) | LRU (72%) |

- **H1 is not supported.** Plain LFU never beats LRU on the sustained stream at any K and trails it
  by 19 points at K = 128. Only *decayed* LFU wins, and only once K ≥ 384.
- **H2 is supported.** Plain and slowly decaying LFU are the worst policies under domain shifts
  (plain LFU 12% vs LRU 34% at K = 128), and right after a switch LRU is best at every K.
- RSA (our router-aware policy) is competitive at K = 192-256 (within ~1 point of the best) but
  8 points behind LRU at K = 128, and never clearly better than LRU.
- The **hit rates of every policy agree across devices within ~0.5 point**, so the policy ranking
  is a property of the model's routing.

![Real cost per policy](experiments/axis-2-eviction-policies/figures/real_cost.png)

In timed runs at K = 256, LRU is the fastest policy on the dGPU on both streams, and on the Mac under
domain shift. On the Mac, RSA-H1024 was fastest on the sustained stream (4.32 vs 4.13 tok/s) with a
hit rate within a point of LRU's, which we treat as noise. On the iGPU speed does not follow hit rate
(RSA-H1024 ties LRU on the sustained stream and beats it under domain shift, 1.69 vs 1.28 tok/s,
with a lower hit rate): iGPU timings for this axis are noisy (Section 9).

**Answer.** Routing has recency but little stable frequency structure. LRU is the right default;
decayed LFU is worth it only for large caches on a stable workload.

## 4. Axis 3: Prefill chunk size

**Question.** Which prefill chunk size C amortises expert loads best? **Hypothesis:** time to first
token (TTFT) falls up to about C = 128, beyond which a chunk needs more experts than the cache.

**Setup.** Two passages of exactly 512 tokens, C = 1 … 512 and the whole prompt, K = 128 and 256,
each from a cold cache.

![Chunk size](experiments/axis-3-prefill-chunking/figures/chunking.png)

| TTFT at K = 128 | C = 1 | 16 | 128 | 512 | whole prompt | speed-up |
|---|---|---|---|---|---|---|
| Mac | 169 s | 79 s | 24 s | 10.9 s | 6.4 s | 26× |
| dGPU | 231 s | 101 s | 21 s | 8.3 s | 4.5 s | 51× |
| iGPU | 362 s | 157 s | 33 s | 13.7 s | 7.5 s | 48× |

![Distinct experts per chunk](experiments/axis-3-prefill-chunking/figures/distinct.png)

- **TTFT falls monotonically all the way to whole-prompt prefill** on every device; there is no
  optimum near C = 128, so the hypothesis is not supported.
- The reason: from C = 4 a single chunk already needs more experts (across 16 layers) than K holds
  (345 > 256), so nothing carries over between chunks anyway. Larger chunks simply read each
  expert fewer times: bytes read fall from ~580 GB (C = 1) to ~13 GB (whole prompt).
- Scratch memory stays small (under 0.25 GB) even for the whole prompt.

## 5. Axis 4: Overlapping I/O with compute

**Question.** Can computation hide expert transfer latency? OLMoE has no shared expert, so we
reframed the question: while missed experts are read, the experts that were hits can already be
computed. **Hypothesis:** compute hides a single miss but not several simultaneous misses.

**Setup.** K = 256, decoding with four modes: synchronous or overlapped, with 1 or 4 reader
threads. Every MoE call is timed and grouped by the number of misses m in the call.

![MoE time by misses](experiments/axis-4-io-compute-overlap/figures/moe_time.png)

Share of the stall of a call hidden by overlap (1 reader thread, median MoE-call time):

| | compute per call (m = 0) | m = 1 | m = 2 | m = 4 | m = 8 |
|---|---|---|---|---|---|
| Mac | 2.5 ms | 42% | 20% | 15% | 10% |
| dGPU | 1.2 ms | 0% | 0% | 0% | 0% |
| iGPU | 10.4 ms | 94% | 55% | 16% | 0% |

- **The hypothesis holds, and the amount hidden is set by how much compute there is to hide
  behind.** On the iGPU a call already takes ~10 ms of compute, enough to hide almost all of one
  ~5 ms read. On the dGPU compute is ~1 ms and there is nothing to hide behind. With 8 misses the
  stall is exposed everywhere.

![Throughput by mode](experiments/axis-4-io-compute-overlap/figures/throughput.png)

| Decode tok/s | sync, 1 thread | sync, 4 threads | overlap, 1 | overlap, 4 |
|---|---|---|---|---|
| Mac | 3.01 | 4.55 | 3.56 | **4.76** |
| dGPU | 3.06 | **4.19** | 3.04 | 4.16 |
| iGPU | 1.80 | 2.19 | 1.95 | **2.46** |

- **Parallel reads matter more than overlap** on every device (+51% Mac, +37% dGPU, +22% iGPU).
  Windows disk throughput rises from 3.6 GB/s with one thread to ~8 GB/s with eight.
- Exactness: on Windows every mode gives identical text. On the Mac, overlap with one thread changed
  27% of tokens (floating-point evaluation order); the other Mac modes are exact.

## 6. Axis 5: Memory tiering

**Question.** How should experts be placed across memory tiers? **Hypothesis:** a multi-tier cache
that pins hot experts in the fastest tier and stages warm ones in a middle tier beats a single tier.

**Setup.** At equal fast-memory budgets B, compare **static** (the hottest experts from a disjoint
profiling run pinned, plus 64 staging slots), **hybrid** (half pinned, half LRU) and **dynamic**
(all LRU). The Mac has two tiers (unified memory, disk). On Windows a bounded RAM tier sits between
the fast tier and disk.

![Tiering hit rate](experiments/axis-5-memory-tiering/figures/hit_rate.png)

| Hit rate (replay, Mac; both Windows devices within 2 pt) | B = 128 | 192 | 256 | 384 | 512 | 576 | 768 |
|---|---|---|---|---|---|---|---|
| static | 13% | 23% | 32% | 49% | 67% | 74% | **90%** |
| hybrid | 13% | 25% | **47%** | **60%** | **71%** | **77%** | 89% |
| dynamic | **35%** | **37%** | **47%** | **60%** | **71%** | 76% | 88% |

- **Dynamic or hybrid beats static at every budget up to 576.** Pinning a fixed hot set only wins
  once 3/4 of the model fits (B = 768), because routing changes with the prompt.

![Tiering timing](experiments/axis-5-memory-tiering/figures/timing.png)

- Timed at B = 384: Mac hybrid 4.79 tok/s, dynamic 4.46, static 4.02; dGPU (without its RAM tier)
  dynamic 4.39, hybrid 4.12, static 3.11. At B = 192 dynamic is fastest on every device. The
  Windows lines in the figure are the runs with the RAM tier.
- Static and hybrid pay a start-up preload (up to 2.3 s on the Mac); dynamic pays none.

![RAM tier](experiments/axis-5-memory-tiering/figures/ram_tier.png)

- **The RAM tier could not be tested at a useful size.** The laptops had only ~5 GB of RAM
  available, so the tier held 90 (dGPU, pinned) or 111 (iGPU) experts instead of the planned
  256-512. A tier smaller than the fast tier's dynamic part catches almost nothing for dynamic
  (RAM hit rate ≈ 0%) and little for hybrid (0-11%), and where it catches nothing it costs 5-10%
  throughput. It does help static, whose fast tier is
  mostly pinned: 22% of misses served from RAM and +15% tok/s on the dGPU at B = 384; 24% and +11%
  on the iGPU at B = 192.

**Answer.** Adapt rather than pin: a fully dynamic LRU fast tier is the best placement at realistic
budgets. A middle tier helps only if it is larger than the fast tier's dynamic part; that test
needs a machine with more free RAM.

## 7. Axis 6: Router-guided prefetching

**Question.** Can the next layers' experts be predicted early enough to prefetch them?
**Hypothesis:** prefetching reduces stalls for correct predictions, but mispredictions waste
bandwidth, so there is a precision/recall trade-off.

**Setup.** Predictor: apply layer L+d's router to layer L's hidden state (d = 1, 2, 3). Baseline:
the experts the same layer used for the previous token. Real background prefetching at K = 256,
varying P (experts predicted per token), d and the number of reader threads.

![Prediction accuracy](experiments/axis-6-router-prefetching/figures/prediction.png)

- Recall at P = 8 is **85% / 80% / 74% for d = 1 / 2 / 3 on all three devices**, against 39-40%
  for the previous-token baseline. Predicting more experts raises recall (86-97% at P = 12-16) but
  precision falls to ~0.6 at P = 12 and ~0.5 at P = 16.

![Prefetch cost](experiments/axis-6-router-prefetching/figures/prefetch_cost.png)

| Decode tok/s | none | P8-d1 | P8-d2 | P8-d3 | P12-d2 | P8-d2, 4 threads |
|---|---|---|---|---|---|---|
| Mac | 2.93 | 3.40 | 3.55 | 3.56 | 2.55 | **4.59** (+57%) |
| dGPU | 2.70 | 2.70 | 3.01 | 3.00 | 1.99 | **3.36** (+24%) |
| iGPU | 1.74 | 1.77 | **2.01** (+16%) | 1.98 | 1.47 | 1.60 |

- **Two layers ahead is the sweet spot**: d = 1 leaves too little time for the read, d = 3 loses
  accuracy. Stall time falls by 40% (Mac), 26% (dGPU) and 24% (iGPU) in the best mode.
- **The trade-off is real**: P = 12 wastes 36% of prefetches and is slower than no prefetching on
  every device. With P = 8, 18% of prefetches go unused.
- Four prefetch threads help the Mac and dGPU but hurt the iGPU, probably because there reads and
  the GPU share the same memory.

## 8. Axis 7: Batch size vs cache contention

**Question.** Does batching destroy the locality a cache relies on? **Hypothesis:** the expert
union per step grows faster than K, causing thrashing, so an optimal batch size exists.

**Setup.** Real batched decoding of B = 1-16 requests at K = 256, 32 new tokens.

![Batching](experiments/axis-7-batch-contention/figures/batching.png)

| Aggregate tok/s | B = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Mac | 3.87 | **4.48** | 2.47 | 3.10 | 3.99 |
| dGPU | 3.08 | 3.56 | 2.08 | 2.83 | **4.48** |
| iGPU | 1.76 | 1.97 | 1.28 | 1.88 | **2.76** |
| Experts per layer per step (all devices) | 8 | 14 | 26 | 38 | 49 |

- **Locality is destroyed as predicted:** from B = 4 the experts one step needs (~415) exceed K
  and the decode hit rate is 0% on every device.
- **Throughput is U-shaped on every device:** it dips at B = 4 (thrashing without enough
  parallelism to pay for it) and recovers as more requests share each loaded expert. On the Mac
  the recovery stops below B = 2; on both Windows devices B = 16 is the fastest setting. The
  optimal batch size is therefore hardware-dependent: 2 on the Mac, 16 or more on Windows.
- Batching changes some tokens through floating-point rounding: 91-95% of tokens match
  single-request decoding at B = 16, 100% at B ≤ 4.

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

The agreement of the first group is also our strongest correctness check: three independent
implementations, two frameworks and two precisions produce the same cache behaviour.

**iGPU timing caveats.**
- At K = 256 the bank (3.2 GB) left only 3.2 GB of RAM available on the iGPU laptop, and router
  wait time rose from 96 s to 161 s. This is why iGPU decoding at K = 256 is slower than at K = 192
  (1.40 vs 1.62 tok/s), and why Axis 3 at K = 256 with C = 256 / 512 is slower than at K = 128.
  Hit rates are unaffected.
- Axis 2 iGPU throughput varies between runs by up to ~45% with identical hit rates (the extra time
  is compute, probably thermal throttling or background load). Policy comparisons on the iGPU use
  hit rates, not speed.

## 10. Limitations

- **Memory limited the timed K.** K ≥ 512 is replay-only on every device. Replay is exact for hit
  rates but gives no timings.
- **Axis 5's RAM tier was small** (90-111 experts) because the laptops had ~5 GB of RAM free.
- **One prompt set and one seed per axis.** Differences of about one point are noise.
- **Warm page cache.** Reads bypass the OS page cache, but we could not flush it (`sudo purge`)
  before runs; the effect is small.
- **Not a controlled cross-device comparison:** MLX F16 vs PyTorch BF16 on different hardware.
- Model-specific: OLMoE has no shared expert and does not normalise top-k probabilities; models
  with shared experts give more compute to overlap with (Axis 4).

## 11. Conclusions

For MoE inference from disk on consumer hardware:

1. Size the cache in units of one token's need (here 128 experts); below that the cache is useless,
   above it every extra expert helps about equally.
2. Use LRU; add decay-based frequency only for large caches.
3. Prefill whole prompts.
4. Read experts in parallel; overlap with compute only where compute per layer is comparable to a
   read.
5. Prefetch with the next-but-one layer's router (P = top-k, d = 2).
6. Prefer dynamic placement over pinning a hot set.
7. Choose the batch size per machine: batching helps only when the hardware can amortise each
   loaded expert over many requests.

## Reproducing

```bash
pip install -e ".[mac]"        # or ".[windows]"
MOE_SMOKE=1 jupyter nbconvert --to notebook --execute experiments/<axis>/Mac.ipynb   # quick check
python -m moe.figures          # redraw every figure from experiments/<axis>/results/*.json
```

Notebooks: `experiments/<axis>/{Mac,Windows_DGPU,Windows_IGPU}.ipynb` (executed, outputs
committed). Results: `experiments/<axis>/results/{mac,windows-dgpu,windows-igpu}.json`. Shared code:
`src/moe/`. Format and figure specification: `experiments/README.md`.
