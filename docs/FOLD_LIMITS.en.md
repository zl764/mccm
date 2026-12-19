# Does Folding Have a Limit?

> Follow-up: earlier experiments only tested f=2/3/4. Can folding continue indefinitely? Where is the limit,
> and what determines it? Code is `julia/fold_limits.jl`, measured on an N=128 voxel grid (Julia 1.13).

---

## Conclusion first

**Yes, there are limits — three different kinds:**

| Layer | Limit | Determined by |
|---|---|---|
| Mathematical | `f ≤ N`; once at 1×1 you cannot fold further | cell count `N/f` floors to a minimum of 1 |
| Semantic | **None** — folding is always exact (semantic correctness stays PASS, independent of f) | `owner = argmin` aggregation is exact, not approximate |
| Information | larger `f` → fewer distinguishable structures; at f=N information is zero | folding is a **many-to-one irreversible map**; discarded information cannot be recovered |

In one line: **folding never computes wrong, but it makes things "blurry"**. The limit is not correctness — it is
how much spatial information you still want to keep.

---

## 1. An important metric correction

The first version of this experiment used "per-cell owner agreement" as accuracy, which dropped to 0.25 at f=2 —
looking like folding had "gone wrong". In fact the **metric was wrong**: a uniform folded unit covers f² cells and
keeps one owner, so per-cell agreement has a theoretical ceiling of 1/f². At f=2, 0.25 is exactly that ceiling —
i.e. **completely correct**.

This is the same pitfall noted earlier in the adaptive-folding document: cell-by-cell "identical to full precision"
is unfair to lossy folding. This experiment uses two more fundamental metrics:

- **Semantic correctness**: is a folded unit's owner equal to the argmin of its members (should stay PASS)
- **Distinctness**: the number of different owners after folding (remaining information)

---

## 2. Measurements as f grows (N=128, 255 distinct owners at full precision)

| f | Cells | Compression | Semantic | Distinct owners | Per-cell agreement (ceiling 1/f²) |
|---|---|---|---|---|---|
| 2 | 4096 | 4× | PASS | 127 | 0.250 (ceiling 0.250) |
| 4 | 1024 | 16× | PASS | 63 | 0.062 (ceiling 0.062) |
| 8 | 256 | 64× | PASS | 31 | 0.016 (ceiling 0.016) |
| 16 | 64 | 256× | PASS | 15 | 0.004 (ceiling 0.004) |
| 32 | 16 | 1024× | PASS | 7 | 0.001 (ceiling 0.001) |
| 64 | 4 | 4096× | PASS | 3 | 0.0 (ceiling 0.0) |
| 128 | 1 | 16384× | PASS | 1 | 0.0 (ceiling 0.0) |

Two observations:

1. **Semantic correctness stays PASS**: folding never computes wrong; argmin aggregation is exact;
2. **Distinctness halves**: each doubling of f roughly halves the distinct-owner count
   (255→127→63→31→15→7→3→1) — the real information-decay curve.

---

## 3. Repeated folding: seven folds to reach one cell

```
fold(fold(...,2),2) until 1×1:
steps 1→2→3→4→5→6→7
cells 4096→1024→256→64→16→4→1
```

- `fold(fold(g,2),2) == fold(g,4)`：**PASS** (folding is associative, so repeated f=2 equals one 2^k fold)
- At 1×1 you **cannot fold further** — the mathematical hard limit
- Continuing to claim after 1×1: all coordinates map to the same cell, **spatial resolution is zero**, cells are
  indistinguishable

---

## 4. The nature of the information limit: irreversibility

Folding is a many-to-one `f×f → 1` map, with owner taken as the members' argmin. **Discarded information cannot be
recovered** — you cannot reconstruct which f² cells a folded unit covered, or each cell's owner, from the folded
owner alone.

This is consistent with monotonicity: grow-only sets can only grow, never shrink; folding can only merge, never
split. Both are directional constraints.

---

## 5. The limit of adaptive folding

Adaptive folding (fold cold, keep hot) is limited by the **hot-region fraction**:

- Hot regions (high cnt, active) must keep full precision and cannot be folded
- Cold regions can be folded, but they shrink as folding progresses, eventually leaving only hot regions
- Limit state: the entire grid is hot → nothing left to fold

So adaptive folding's "remaining foldable space" = cold-region fraction. This is a different kind of limit from
uniform folding's f≤N: uniform folding is bounded by **grid size**, adaptive folding by **information distribution**.

---

## 6. Practical conclusions

1. **Folding never computes wrong**: no correctness limit; argmin aggregation is exact, homomorphism and
   associativity hold.
2. **Folding has an information limit**: each doubling of f roughly halves information; at f=N it reaches zero
   (one owner left).
3. **Practical range**: depends on how much distinctness loss you accept. In this experiment, retaining ≥50% of
   owner distinctness requires f ≤ 2; accepting ~12% allows f=8.
4. **Choose by need, not "bigger is better"**: memory/compute savings are f² (2D) or f³ (3D), but information
   drops as 1/f². The trade-off is exactly why adaptive folding exists: apply f to cold regions, leave hot regions
   unfolded.
5. **Folding to 1×1 is meaningless**: spatial resolution is zero; no further growth or cell distinction is possible.

---

## 7. Reproduction

```bash
julia --startup-file=no -t 8 julia/fold_limits.jl
```

Requires Julia 1.9+. The script contains: f sweep / repeated folding / associativity / growth after 1×1 /
distinctness decay / adaptive limit.
