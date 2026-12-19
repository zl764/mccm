# Continuously Growing Networks: Long-Run Performance of Folding + K\* Prediction

> Continuing from [Folding and K\* Findings](FOLDING.en.md). This time the scenario changes from "a fixed number of
> rounds" to **a continuously growing network**: each round brings new claims, the grid folds once it reaches a
> threshold, and after folding the worker count K is re-determined. The question: **under continuous growth, does
> "folding + predicting K\*" really have a significant advantage?**
>
> Data are local measurements with Julia 1.13, 8 threads; code is `julia/growing_fold.jl`.

---

## Conclusion first (partly as expected, partly the opposite)

| Judgment | Result |
|---|---|
| Folding has a significant advantage under continuous growth | ✅ **True, stronger than expected** (81.4% saved in the long run) |
| Adding "predict K\* every round" makes it even better | ❌ **Opposite** — per-round prediction is ~3~4× dearer than fixed K |
| The real source of the advantage | Folding turns **unbounded growth into a bounded sawtooth**; how accurately K is chosen matters little |

In one line: **the whole advantage is in "folding", not in "predicting K"**.

---

## 1. Growth model

```
Each round: grid M += grow; when M >= thresh, fold once (M ÷= f), then keep growing
```

Grid sequence for T=30, M0=400, grow=24, thresh=800, f=2:

```
400, 424, ..., 784, 404, 428, ..., 692     (one fold at 784→404)
```

The long-run comparison uses T=100, M0=200, grow=16, thresh=800, f=2.

---

## 2. K\* fluctuates during growth, but stays in the wide valley

Full scans were done at several rounds during growth:

| Round | M | K\* | best_ms |
|---|---|---|---|
| 1 | 400 | 6 | 1.0 |
| 5 | 496 | 4 | 1.7 |
| 10 | 616 | 7 | 2.2 |
| 15 | 736 | 6 | 4.0 |
| 20 | 452 | 5 | 1.6 |
| 25 | 572 | 8 | 2.0 |
| 30 | 692 | 4 | 3.0 |

The K\* sequence `[6,4,7,6,5,8,4]` has a **spread of 4** (looks chaotic). But as the previous document noted,
`T(K)` is a **wide U-shaped valley** — the time difference across K=4~8 is usually within 10~20%. So:

- the exact K\* jumps, but **fixed K = core count (8) already lies in the valley**;
- spending 2 probe points chasing that jumping value does not save enough to pay for the probes.

---

## 3. Total time for four K strategies (T=30, same fold timing)

| Strategy | Total time | Avg/round | vs. "fixed" |
|---|---|---|---|
| **Fixed K = core count** | **78.5 ms** | 2.62 ms | baseline |
| Calibrate once (full scan in round 1, then reuse) | 87.2 ms | 2.91 ms | +10% |
| lerp-predict K\* every round | 302.2 ms | 10.07 ms | **+285%** |
| Full-scan K\* every round | 727.7 ms | 24.26 ms | +827% |

**Per-round prediction is ~3.8× dearer than fixed K**; full scan is another order of magnitude worse.

Supplementary check (T=10/30/100, reps=1): the one-time calibration cost amortizes over rounds, but fixed K
remains best throughout:

| T | Fixed | Calibrate once | Predict each round |
|---|---|---|---|
| 10 | 5.4 ms | 16.4 ms | 12.1 ms |
| 30 | 44.8 ms | 47.6 ms | 56.9 ms |
| 100 | 221.6 ms | 263.5 ms | 263.7 ms |

Reason: **T(1) is the slowest sampling point** — two-point lerp extrapolation must first pay for a full
single-threaded run. Even measuring only 2 points costs more than simply using a fixed K inside the valley.

---

## 4. Folding is the source of the advantage (vs. no folding)

### 4.1 T=30 (reps=2)

| Strategy | M range | Total time | Last-round time |
|---|---|---|---|
| No folding | 400 .. 1096 | 170.9 ms | 10.3 ms |
| Folding f=2 | 400 .. 784 | 76.7 ms | 3.1 ms |

Folding saves **55.1%**.

### 4.2 Long run T=100 (reps=1)

| Strategy | M range | Total time | Last-round time |
|---|---|---|---|
| No folding | 200 .. **1784** | 1044.2 ms | **29.1 ms** |
| Folding f=2 | 200 .. **792** | 194.7 ms | **1.5 ms** |

Folding saves **81.4%**, with a **19×** difference in the last round.

**Mechanism**: without folding, M grows linearly and per-round work is `O(M²)` → total time grows super-linearly
(nearly cubic); folding keeps M as a bounded sawtooth (200..792), per-round time stays constant → total time grows
linearly. **The more rounds, the larger the folding advantage** — that is the really significant gain in a
"continuous growth" scenario.

---

## 5. Correctness

Different K values (1/2/3/5/8) running the same operations give a final state identical to the sequential
baseline: **PASS**. (The monotone `argmin` determines the final state, independent of worker count — a direct
consequence of I3.)

---

## 6. Practical advice (revised)

1. **Always fold a continuously growing network**: the primary and reliable source of advantage, growing with
   the number of rounds (81% saved at T=100).
2. **A fixed K is fine**: fixed = core count (8 here) already lies inside the `T(K)` valley and avoids all probe
   cost. Do not predict or full-scan every round — measured at 3.8× and 9× dearer, respectively.
3. **When might predicting K pay off**: only when K's range is far larger than the core count, or parallel overhead
   `b·K` is significant (e.g. a locked version, or coordination cost growing with K), so the `T(K)` valley narrows
   and fixed K deviates clearly from the optimum. MCCM's lock-free valley is too wide to justify prediction.
4. **Post-fold operations must map to folded coordinates** (a prerequisite; see the previous document).

---

## 7. Reproduction

```bash
julia --startup-file=no -t 8 julia/growing_fold.jl
```

Requires Julia 1.9+ (recommend `-t 8`). The script contains the T=30 main comparison, T=100 long-run comparison,
K\* stability scan, and correctness verification.
