# Can MCCM Be Used for 3D Generation?

> Follow-up question: can the 2D crystal-network concurrency model be generalized to 3D?
> Code is `julia/mccm_3d.jl`; data are local measurements with Julia 1.13, 8 threads.

---

## 0. First, two meanings of "3D generation"

| Meaning | Can MCCM be used? | Notes |
|---|---|---|
| **A. Crystal growth in 3D space** (voxel grid N×N×N, nuclei growing/competing/forming boundaries in 3D) | ✅ **Yes, direct generalization** | This is the dimensional extension of MCCM, measured here |
| **B. 3D model generation** (mesh / neural rendering / 3D printing / diffusion-based 3D) | ⚠️ **MCCM is only the concurrency layer; it does not generate geometry** | It governs how many nodes write one structure without locks, not mesh/texture/geometry output |

**In one line**: if "3D generation" means *type A* (voxel / crystal / growth-style structures), MCCM applies fully and
is verified here; if it means *type B* (AI-generated 3D models), MCCM can serve as the underlying concurrency /
consistency mechanism but cannot replace the generator itself.

---

## 1. Theoretical judgment: the algebraic structure is dimension-independent

MCCM's core does not depend on dimension:

```
2D: x ∈ Z²    3D: x ∈ Z³ (just replace lattice cells with 3D ones)
tag τ = (distance, id)    distance becomes a 3D metric (measured with Manhattan / Chebyshev)
owner = argmin B          still a pure function
merge ⊔ = set union       still a semilattice: commutative / associative / idempotent
```

So all three invariants should hold automatically — confirmed by measurement below.

---

## 2. Empirical results

### 2.1 Three invariants (N=16, 4 nuclei at fixed centers)

| Check | Result |
|---|---|
| I3 convergence (sequential == reverse == shuffled == parallel) | **PASS** |
| I2 monotonicity (owner priority never increases) | **PASS** |
| I1 no overlapping writes (z-slice partitioning) | **PASS** (structural) |

Non-empty cells 4096/4096 — 3D growth fills the whole voxel space.

### 2.2 3D parallel speedup (z-slice partitioning, 8 threads)

| N | Sequential | Parallel | Speedup |
|---|---|---|---|
| 40 | 0.7 ms | 0.5 ms | 1.30× |
| 60 | 2.4 ms | 1.3 ms | 1.84× |
| 80 | 6.9 ms | 3.5 ms | 1.96× |
| 100 | 15.2 ms | 6.0 ms | **2.55×** |

Speedup rises with scale (consistent with 2D: parallelism pays off only with enough work). The 3D partition
changes from "row bands" to "z-slice bands", with the same non-overlap structure.

### 2.3 3D folding (f³ instead of f²)

| Check | Result |
|---|---|
| Memory: N=40, f=2 | 64000 → 8000 cells (**8.0×** lower = f³) |
| Homomorphism (fold == map coordinates then run) | **PASS** |
| Associativity (fold twice at f=2 == f=4) | **PASS** |

3D folding saves more than 2D (f³ vs f²) — a "dividend" of 3D.

### 2.4 3D adaptive folding (hot center, cold edges)

| Metric | Value |
|---|---|
| Effective cells | 18304 / 64000 (3.5× lower) |
| Hot-region owner retention | **0.907** |
| Cold-region owner retention | 0.181 |

Consistent with 2D: **fold cold, keep hot** works in 3D too (hot nearly lossless, cold sacrificed).

### 2.5 The memory reality (3D's hard constraint)

| N | Cells | Memory (3×Int32) |
|---|---|---|
| 50 | 125000 | 1.4 MB |
| 100 | 1000000 | 11.4 MB |
| 200 | 8000000 | 91.6 MB |
| 400 | 64000000 | **732 MB** |

**This is the biggest difference from 2D**: memory changes from N² to N³. At N=400 the 2D grid needs only 1.92 MB,
while 3D needs 732 MB — **for the same side length, 3D memory is N times that of 2D**. So folding in 3D is not
merely an optimization; it is often a necessity.

---

## 3. Conclusion

1. **Type-A 3D generation (voxel / crystal growth): fully feasible.** All three invariants, parallelism, folding,
   and adaptive folding are verified in 3D; the algebraic structure is dimension-independent, so every 2D result
   carries over directly.
2. **Type-B 3D generation (AI 3D models): MCCM is not the generator.** It solves "many workers writing one
   structure without locks with deterministic convergence" — usable as a concurrency/consistency substrate, but
   not producing geometry itself.
3. **The cost of 3D is N³ memory**: N=400 needs 732 MB. Folding saves f³ in 3D and is key to controlling memory;
   adaptive folding (keep hot, fold cold) works in 3D too (hot retention 0.907).
4. **Visualization is a separate matter**: this document validates the compute kernel and concurrency model.
   Rendering the 3D voxels needs an additional pipeline (Marching Cubes for mesh extraction, volume rendering)
   — outside MCCM's scope, but the deterministic structure MCCM produces can feed directly into such pipelines.

---

## 4. Reproduction

```bash
julia --startup-file=no -t 8 julia/mccm_3d.jl
```

Requires Julia 1.9+ (script uses `using Random` / `using Statistics`).
