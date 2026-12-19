# Adaptive Folding: Selecting Regions by "Bright / Dark"

> Idea: folding need not be uniform — you can choose by need, e.g. fold dark regions (cold / idle) and keep
> bright regions (active / contention-dense). This document tests whether the idea holds, how to implement it,
> and what it costs. Code is `julia/adaptive_fold.jl`; data are local measurements with Julia 1.13, 8 threads.

---

## 1. Problem and feasibility

Folding in the previous documents was **uniform**: `f×f` cells → 1 unit, the same rule everywhere.
But "importance" is not evenly distributed across the grid — a growth frontier (active, contention-dense)
and a cooled-off idle region have entirely different information value.

**Can we choose which regions to fold by content?** Yes, provided there is a "brightness" signal. MCCM has two
ready-made ones:

| Signal | Meaning | Source |
|---|---|---|
| `cnt[k]` | number of times this cell was claimed | maintained incrementally at claim time, independent of worker count |
| `op[k]` | owner priority (smaller is better) | monotonically decreasing, also a network-internal quantity |

This experiment uses `cnt` as brightness: bright (high cnt) = active, dark (low cnt) = cold.

---

## 2. Implementation (unified coordinates)

The difficulty with non-uniform folding is that **different regions fold at different rates, so the folded grid
is no longer a regular matrix**, and coordinate mapping for later operations becomes complex. A clean compromise:

```
Split N×N into B×B blocks; each block's average cnt decides its fold rate:
  bright block (avg cnt >= threshold) → f=1, keep every cell at full precision
  dark block                          → f=dark_f, merge dark_f×dark_f into 1 unit (owner = member argmin)
Output is still a unified N×N grid: bright blocks write every cell, dark blocks write only the unit's
top-left cell, leaving the rest empty
Effective cell count = number of non-empty output cells
```

Coordinates stay unified (later operations still look up by original coordinates, a miss meaning "folded away"),
at the cost of the array itself remaining `N×N`.

> **Boundary note**: the current implementation reduces the **effective cell count** (semantic data volume), but
> does not compress the physical array. Real memory / compute savings need compact storage or sparse indexing —
> an engineering next step. What this document validates is whether *selective folding is information-theoretically
> better*.

---

## 3. Experimental setup

- N=400, split into B=10×10 blocks (each 40×40)
- Construct a bright/dark grid: center cells claimed 3 times (bright), edge cells once (dark)
- Block average cnt ∈ [1.0, 3.0], threshold at the midpoint 2.0 → 32/100 bright blocks
- Bright region: Chebyshev distance from center ≤ N/4

**Accuracy metric** (key): folding is inherently lossy, so cell-by-cell "identical to full precision" is unfair to
folding. Instead use **per-zone owner retention**:

```
bright retention = fraction of non-empty bright cells whose owner matches the full-precision baseline
dark retention  = fraction of non-empty dark cells whose owner matches the full-precision baseline
```

"Fold dark, keep bright" should then show: bright ≈ 1.0, dark degraded.

---

## 4. Results

| Strategy | Effective cells | Compression | **Bright retention** | Dark retention | Time |
|---|---|---|---|---|---|
| Full precision (no fold) | 160000 | 1.0× | 1.000 | 1.000 | — |
| uniform f=2 | 40000 | 4.0× | 0.248 | 0.251 | 1.52 ms |
| uniform f=4 | 10000 | 16.0× | 0.062 | 0.063 | 0.87 ms |
| **Adaptive (fold dark, keep bright)** | 58000 | **2.76×** | **0.961** | 0.160 | 1.22 ms |
| Adaptive (fold bright, keep dark) | 112000 | 1.43× | 0.101 | 0.902 | 1.26 ms |

---

## 5. Interpretation

1. **Uniform folding damages everything indiscriminately**: uniform f=4 compresses 16× but bright retention
   also drops to 0.062 — critical information in the active region is erased along with the cold region.

2. **Fold dark / keep bright is the best choice**: at 2.76× compression, **bright retention is 0.961 (nearly
   lossless)**, only the dark region is sacrificed (0.160). That is, it trades "unimportant cold-region precision"
   for memory/compute savings while preserving the active region.

3. **Reversing is clearly worse**: folding bright and keeping dark collapses bright retention to 0.101, and the
   compression is even lower (1.43×, because bright blocks are dense and folding them saves little). This directly
   proves **it is the dark region, not the bright one, that should be folded**.

4. **Connection to earlier experiments**: in a continuously growing network, cold regions accumulate (folded
   regions are no longer active), so adaptive folding pays off even more over long runs — it bounds memory while
   leaving the growing frontier intact.

---

## 6. Usability boundaries

- **The signal must be meaningful**: high `cnt` does not necessarily mean "important". If dark regions have
  business value (e.g. historical state), use a different brightness signal (`op` priority or a custom weight).
- **Coordinate mapping**: the current scheme leaves holes; a read miss means "folded away". To keep doing precise
  work on the folded grid, later operations must map to folded coordinates (see the prerequisite in FOLDING).
- **Real memory savings**: require compact storage (e.g. repack effective cells into a dense array plus an index
  map); not done here.
- **Threshold choice**: this experiment uses the cnt midpoint (2.0); it is tunable — a higher threshold folds
  more and saves more, but bright-region boundaries may be mistakenly folded.

---

## 7. Reproduction

```bash
julia --startup-file=no -t 8 julia/adaptive_fold.jl
```

Requires Julia 1.9+ (the script uses `using Statistics`).
