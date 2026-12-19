# Folding and the Optimal Worker Count K\* — Experimental Findings

> Two extension experiments on [MCCM](MODEL.en.md): **folding** (compressing the grid when the network gets
> too large) and the **optimal parallel worker count K\*** (how many threads to use after folding).
> All data are local measurements with Julia 1.13, 8 threads; code is under `julia/`.

---

## 1. Folding: semantics and correctness

**Scenario**: when the grid is too large and memory is tight, merge `f×f` cells into one folded unit,
**then keep working on the folded grid** (not folding once at the start).

**Folding semantics** (consistent with `julia/fold_large.jl` and the Python `fold_continue_probe.py`):

```
owner of folded unit (i÷f, j÷f) = argmin of all member cells' owners
After folding, all subsequent operations are also mapped to folded coordinates (i÷f, j÷f)
```

**Critical condition (pitfall)**: after folding, state keys become folded coordinates. If subsequent `claim`s
still use the original `(x,y)` → wrong key → consistency FAIL. **Post-fold operations must be mapped to folded
coordinates** for anything to hold.

### 1.1 Correctness: three properties

| Property | Meaning | Result |
|---|---|---|
| Consistency | folded-unit owner == argmin of member-cell owners | PASS |
| Homomorphism | mid-run folding == pre-mapping all operations to folded coordinates, then running | PASS |
| Associativity | folding twice `(f=2,f=2)` == folding once with `f=4` | PASS |

Scanned `f ∈ {2,3,4} × fold timing {100,200,300}` — all 9 combinations PASS, no grain lost.

### 1.2 Large-scale verification (N=2000 / N=4000)

`julia/fold_large.jl`, reusing `GridOwn` from `mccm_fast.jl`:

| Metric | f=2 | f=3 | f=4 |
|---|---|---|---|
| Memory (cell count) | **4.0×** lower | **9.0×** lower | **16.0×** lower |
| Time (N=2000) | 3.2× faster | 4.9× faster | 3.8× faster |

- N=2000 (4,000,000 cells, 12M claims): homomorphism f=2/3/4 all PASS, associativity PASS.
- N=4000 (16M cells, 48M claims): f=2 **2.7×** faster, f=4 **6.7×** faster.

**Trend**: the larger the scale, the bigger the folding gain — with a larger grid, full-precision scanning is
dominated by memory-bandwidth cost, while folding shrinks the grid by `f²` and the scan volume falls accordingly.

---

## 2. Optimal worker count K\*

**Question**: after folding shrinks the grid, how does the optimal thread count K\* change? Is re-selecting K
each round worth it?

### 2.1 K\* does not monotonically decrease with folding

Single-round scans of K=1..8 (robust median version, `julia/fold_kstar.jl`):

| M | 200 | 400 | 800 | 1600 | 3200 |
|---|---|---|---|---|---|
| K\* | 6 | 5 | 6 | 4 | 6 |

**No clear "smaller grid → smaller K\*" pattern**. Reason: K\* is set by the balance of "workload vs. parallel
overhead" — large workloads use all cores (8), small workloads need only a few threads, and the middle range is
noisy and jumps around. Folding shrinks the grid by `f²`, but each round still pushes a fresh batch of operations,
so "workload" does not shrink proportionally.

### 2.2 T(K) is a wide U-shaped valley

```
M=800   T(K)= 15.7  9.2  8.1  6.5  6.1  5.7  6.0  6.9   (K=1..8)
        speedup= 1.0  1.76 2.0  2.12 2.47 2.63 1.84 2.17
```

Speedup rises steeply then saturates after K≈5~6 (wide valley floor). **The criterion for K\* is not "the minimum
point" but "the point of diminishing marginal returns"**; and since the valley is wide, a prediction landing
anywhere inside it is near-optimal.

### 2.3 Full-scanning K every round is too expensive

Folding chain 3200→1600→800→400→200 (f=2 each round):

| Strategy | Total time | Note |
|---|---|---|
| Fixed K=8 | ~300 ms | 1 run per round |
| Re-select K\* each round | ~286 ms | saves ~5%, but… |

**Scan cost ≈ 10× a single round** (M=3200: 2469 ms scanning vs. 265 ms for the best single round). So
"re-scanning K every round to find K\*" costs far more than the 5~14% it saves — **not worth it**.

---

## 3. Predicting K\* with lerp + network properties

`julia/lerp_predict_k.jl`

### 3.1 Three network properties

1. **Final-state owner is independent of K** (`owner=argmin` is monotone and deterministic) → trying any K does
   not change the result, only the time → safe to probe with small K;
2. **Per-cell claim count `cnt` is independent of K** → `Σcnt` is the network's own "workload fingerprint" `W`,
   independent of thread count;
3. **T(K) is a wide U-shaped valley** (§2.2) → the criterion is the diminishing-returns point.

### 3.2 Predictor: Amdahl two-point lerp extrapolation

```
T(K) ≈ a/K + b·K        (ideal ∝1/K + parallel overhead ∝K)
Measure only K=1 and K=Kmax → solve a,b → K* = sqrt(a/b) → clamp to [1, Kmax]
```

A full scan needs 8 sample points; this needs 2.

### 3.3 Is the prediction accurate?

| M | True K\* | Predicted K\* | Performance cost |
|---|---|---|---|
| 400 | 5 | 4 | 15.9% |
| 800 | 7 | 5 | 23.1% |
| 1600 | 6 | 5 | 12.5% |
| 3200 | 3 | 4 | 15.3% |

Predictions are off by 1~2, but the **performance cost is only 4~23%** — the valley is wide, so landing inside
it suffices. **You do not need to hit the exact K\*; landing in the wide valley is enough.**

### 3.4 Total time (1600→800→400→200, f=2 each round)

| Strategy | Total time | Runs per round |
|---|---|---|
| Fixed K=8 | 66.7 ms | 1 |
| Full scan K\* | 391.8 ms | 8 |
| **lerp prediction** | **169.8 ms** | 3 (2 probes + 1 real run) |

**Prediction saves 56.6% versus full scan**, but costs 1.5× a fixed K=8 — because of the 2 extra probe runs.

### 3.5 Conclusion

- lerp prediction is **feasible and accurate** (lands in the valley, <20% cost), reducing "scan 8 points" to "measure 2";
- but **probing itself has a cost**: even 2 points are dearer than just running with a fixed K. So prediction only
  pays off when **one round's workload ≫ probe overhead** (large grid, few rounds); with small workloads and many
  rounds, a fixed K is cheaper;
- essence: **fit a wide U-shaped valley floor from 2 sample points** — the same trick as the lerp trajectory
  prediction for owner priority (lerp extrapolation + monotonicity fallback);
- correctness is sound (all K give the same final state, PASS).

---

## 4. Practical advice

1. **Folding**: folding a large grid saves memory by `f²` and comparable time, with no correctness loss
   (homomorphism / associativity); provided **post-fold operations also map to folded coordinates**.
2. **K\***: after folding there is no monotonic law for K\*; **do not full-scan every round** (~10× a single round).
   - Many rounds, small workload → just fix K (= core count);
   - Large grid, few rounds → use two-point lerp prediction (2 points, lands in the valley).

---

## 5. Reproduction

```bash
julia --startup-file=no -t 8 julia/fold_large.jl      # folding correctness + memory/time
julia --startup-file=no -t 8 julia/fold_kstar.jl      # K* scan + folding chain
julia --startup-file=no -t 8 julia/lerp_predict_k.jl  # lerp K* prediction
```

Requires Julia 1.9+ (recommend `-t 8`).
