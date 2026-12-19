# Transpose vs. Fold: Information Impact Compared

> Follow-up: folding halves information each time f doubles. What about transposition?
> Code is `julia/transpose_vs_fold.jl`, measured on an N=64 voxel grid.

---

## Conclusion first

| Operation | Information impact | Nature |
|---|---|---|
| **Transpose** `(i,j)↔(j,i)` | **Completely lossless** (distinctness stays 100%) | Isometry → isomorphism |
| **Fold** `f×f→1` | **Lossy** (f=2 halves information) | argmin aggregation → many-to-one irreversible |

An analogy: **transposing is flipping a photo left-right; folding is downscaling it** — the first loses nothing,
the second necessarily loses detail.

---

## 1. Distinctness comparison (N=64, 127 distinct owners at baseline)

| Operation | Cells | Distinct | vs. baseline | Information loss |
|---|---|---|---|---|
| Original | 4096 | 127 | 100% | 0% |
| Transpose ×1 | 4096 | 127 | 100% | 0% |
| Transpose ×2 | 4096 | 127 | 100% | 0% |
| Transpose ×7 | 4096 | 127 | 100% | 0% |
| Fold f=2 | 1024 | 63 | 49.6% | **50.4%** |
| Fold f=4 | 256 | 31 | 24.4% | **75.6%** |
| Transpose then fold f=2 | 1024 | 63 | 49.6% | 50.4% |
| Fold f=2 then transpose | 1024 | 63 | 49.6% | 50.4% |

**Transposing any number of times loses no information; all loss comes from folding, independent of order.**

---

## 2. Information conservation of transposition (all PASS)

- Transpose ×1 distinctness == original: **PASS**
- Transpose ×7 distinctness == original: **PASS**
- Transpose ×2 exactly equals original (transposition is an **involution**, `T² = I`): **PASS**
- Transpose leaves the owner histogram unchanged: **PASS**

The same holds in 3D: 3D original distinctness 70, transposed 70 → **PASS**.

---

## 3. Transposition and folding commute

```
transpose then fold  ==  fold then transpose
```

Measured **PASS**, with identical distinctness. So transposition and folding can be freely combined without
order concerns — consistent with the earlier `TRANSPOSE_REUSE` document.

---

## 4. Transposition cannot recover information lost to folding

```
original 127 → fold f=2 → 63 → transpose → still 63 → fold f=2 again → 31
```

Transposition does not change information volume; folding loss is irreversible. This confirms `FOLD_LIMITS`:
folding is many-to-one and discarded information cannot be recovered.

---

## 5. Unified picture with earlier experiments

| Operation | Algebraic property | Information | Cost |
|---|---|---|---|
| Merge `⊔` | semilattice (commutative / associative / idempotent) | monotone **increase** (grow-only) | O(1)/cell |
| Transpose `T` | isomorphism, involution (`T²=I`) | **conserved** | O(N²) data movement |
| Fold `F_f` | associative (`F_f∘F_g = F_{fg}`) | monotone **decrease** (~1/f) | O(N²) scan |

The three form a clean algebraic structure: merge increases information, folding decreases it, transposition
neither. MCCM's "monotonicity" now has an information-theoretic counterpart — **merge and fold are both
one-way; only transposition is reversible**.

---

## 6. Reproduction

```bash
julia --startup-file=no -t 8 julia/transpose_vs_fold.jl
```

Requires Julia 1.9+.
