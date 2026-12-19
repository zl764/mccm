# Transpose and Reuse the Lattice — Feasibility and Boundaries

> Idea: after folding or a growth round, instead of allocating a fresh grid, **transpose** the lattice
> `(i,j) ↔ (j,i)` and reuse it. This document tests whether the idea holds in MCCM, when it is safe, and when
> it fails. Code is `julia/transpose_reuse.jl`; data are local measurements with Julia 1.13, 8 threads.

---

## 1. Theoretical basis: transposition is an isomorphism

MCCM has `owner = argmin B` with geometric tags `(distance, id)`. **Transposition is an isometry** — the distance
structure between cells is unchanged, hence the tag order is unchanged:

```
running transposed operations on a transposed grid == the transpose of the original result
```

Measured **PASS** (24×24 grid, 8 grains × 3 claims). So from a purely mathematical standpoint, transposition is
perfectly legal.

---

## 2. The core issue: "reuse" carries history

Clear-and-restart = a fresh grid running only new operations; **reuse = keep historical owners and continue on the
new grid**. Transposition moves historical owners to symmetric positions `(i,j) → (j,i)`, so:

| Case | Result |
|---|---|
| New claims have better priority (normal growth, later is better) | `argmin` overwrites automatically → **lossless** |
| Historical owners have better priority (early nuclei / excellent tags) | ghost claims → **pollution** |

This is the precise boundary: **safety of transpose-and-reuse depends on the relative priority of historical
owners and new claims**, not on transposition itself.

---

## 3. Empirical verification

### 3.1 Normal growth: lossless (PASS)

Round 1 grows in the upper-left; round 2's new claims land in the lower-right with better priority:

- Transpose-and-reuse vs. clear-and-restart, differing cells = **0 / 1600** → **PASS (lossless)**

Historical owners stay in the upper-left after transposition; the new region is decided by better new claims, so
history does not interfere.

### 3.2 Adversarial scenario: ghost claims (FAIL)

Round 1 places an excellent historical owner in the upper-left (priority=1, id=99), which transposes exactly into
the new lower-right region; round 2's new claims have priority=60:

- Differing cells = **400 / 1600** → **FAIL (pollution)**
- Cells held by the ghost owner (id=99) = **400**

The excellent historical owner wins positions it should not win in the new region — the price of "reuse", amplified
by transposition's coordinate symmetry (history happens to move into the active region).

### 3.3 Transposition and folding commute (PASS)

```
fold then transpose  ==  transpose then fold
```

Measured PASS. So transpose-and-reuse can be **freely combined** with all the folding strategies in earlier
documents (uniform / adaptive / continuous growth) without order concerns.

### 3.4 Cost: transposition is dearer than allocating

| Operation (N=800) | Time |
|---|---|
| Fresh `GridOwn(N)` | 4.133 ms |
| Transpose `GridOwn(N)` | 13.106 ms |

**Transpose / fresh = 3.17×**. Transposition copies three arrays cell by cell (op/oi/cnt), slower than simply
`fill(typemax)` into a fresh array.

---

## 4. Conclusion

1. **Mathematically sound**: transposition is an isomorphism and commutes with folding; combinations are free.
2. **Correctness is conditional**: safe only when historical owners' priority is not better than new claims
   (satisfied in normal growth); if history contains excellent tags, transposition moves them into a new active
   region and causes ghost claims.
3. **Economically not worthwhile**: transposition costs **3.17×** a fresh grid, and "reuse" does not save any
   mandatory work (`argmin` still computed, historical state still carried). Unless reusing historical information
   has intrinsic business value, **allocating a fresh grid is both faster and cleaner**.

**In one line**: transpose-and-reuse in MCCM is "possible, conditionally correct, but not worthwhile" — it is not
a memory/time optimization, just a coordinate-transform trick. The real resource saver is folding
(see FOLDING / GROWING / ADAPTIVE_FOLD).

---

## 5. When it is worth using

- When **symmetry** is needed: reuse the same owner tags at mirrored positions (e.g. symmetric crystal structures,
  mirrored scene rendering).
- When historical owners' priority is clearly worse than new claims (guaranteeing losslessness) and the transposed
  coordinate layout benefits later computation.
- Do not treat "transpose-and-reuse" as a memory optimization — it measured dearer than a fresh allocation.

---

## 6. Reproduction

```bash
julia --startup-file=no -t 8 julia/transpose_reuse.jl
```

Requires Julia 1.9+. The script contains five checks: isomorphism / normal growth / adversarial ghost claims /
transpose-fold commutation / cost comparison.
