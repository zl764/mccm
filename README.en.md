# MCCM — Monotonic Crystal Concurrency Model

English | [中文](README.md)

> An abstraction of crystal-network growth as a **lock-free, coordination-free, convergent** concurrency model.

In one line: **monotonicity + spatial partitioning + deterministic arbitration = a grow-only, spatially partitioned CRDT with priorities.** Convergence is not a convention — it is derived from the semilattice structure.

## Core design

Each cell's state is encoded as two grow-only sets, while opacity `alpha` is demoted to a **pure rendering function** (it is not part of the state):

```
σ(x) = (B(x), T(x))          B = claim set, T = tombstones; both grow-only
owner(x) = argmin B(x)       deterministic arbitration: distance first, grain id breaks ties
alpha(x, t) = f(t - t_fade)  monotonically decreasing pure rendering function
```

The merge operator `⊔` is set union, which is commutative, associative, and idempotent by construction. Therefore:

- Each nucleus is a worker that writes only its own spatial region (no shared writes)
- Both growth (lighting up 0→1) and undo (fading out 1→0) are monotonic → **undo does not break convergence**
- Boundary arbitration is a pure function computable locally by each worker → **no locks, no central coordinator, no clock synchronization**

## Three invariants

| ID | Invariant | Guaranteed by |
|---|---|---|
| I1 | No overlapping writes | Spatial partitioning + `argmin` |
| I2 | Monotonicity | B/T grow only; `alpha` moves in one direction |
| I3 | Deterministic convergence | `⊔` satisfies the three CRDT laws |

Theoretical position: a special case of the **CALM theorem** (a program has a consistent, coordination-free distributed implementation iff it can be expressed in monotonic logic) applied to spatial growth. Mechanistically it corresponds to a 2P-Set / LWW-Register, but replaces physical timestamps with **geometric tags `(distance, id)`** — so no clock synchronization is needed.

## Repository layout

```
mccm/
├── LICENSE                       MIT license
├── README.md                     Chinese README
├── README.en.md                  English README (this file)
├── crystal_model.py              Reference kernel (state, merge, arbitration)
├── crystal_robustness.py         Load-interference robustness experiment
├── crystal_concurrency.py        Speedup experiment (thread pool / process pool)
├── crystal_fade_undo.py          Undo semantics: fade-out vs. hard delete
├── julia/
│   ├── mccm_fast.jl              High-performance kernel (incremental owner + pruning + lerp)
│   ├── run_experiment.jl         Correctness / speedup / pruning / lerp
│   ├── fold_large.jl             Large-scale folding: correctness + memory + timing
│   ├── fold_kstar.jl             Optimal worker count K* after folding
│   ├── lerp_predict_k.jl         Predicting K* with linear interpolation
│   ├── growing_fold.jl           Folding + K* in a continuously growing network
│   ├── adaptive_fold.jl          Content-adaptive folding (bright vs. dark regions)
│   ├── transpose_reuse.jl        Transpose-and-reuse: isomorphism and its limits
│   ├── mccm_3d.jl                3D voxel grid: invariants / parallelism / folding
│   ├── fold_limits.jl            Folding limits: mathematical / semantic / information
│   └── transpose_vs_fold.jl      Transpose (lossless) vs fold (lossy)
├── docs/                         Each document has both .en.md and .zh-CN.md versions
│   ├── OVERVIEW.en.md            Full exploration overview (23 questions, findings, guide)
│   ├── MODEL.en.md               Formal model (definitions / invariants / theorems / related work)
│   ├── FOLDING.en.md             Folding + K* experiments
│   ├── GROWING.en.md             Continuous-growth experiments
│   ├── ADAPTIVE_FOLD.en.md       Bright/dark adaptive folding
│   ├── TRANSPOSE_REUSE.en.md     Transpose-and-reuse experiments
│   ├── MCCM_3D.en.md             Can MCCM be used for 3D generation?
│   ├── FOLD_LIMITS.en.md         Does folding have a limit?
│   └── *.zh-CN.md                Chinese versions of all nine documents
└── examples/
    ├── crystal_growth.py         Manim: dendrite / polycrystal / comparison animations (2D)
    ├── crystal_3d.py             Manim: 3D voxel crystal growth (rendered after folding, 8× fewer objects)
    └── lerp_discrete.py          Discrete linear interpolation (cf. C's `i/n` sampling)
```

> All nine detailed documents are available in both English (`.en.md`) and Chinese (`.zh-CN.md`).
> `docs/OVERVIEW.en.md` is the single entry point indexing the whole exploration.

## Reproduction

Dependencies: Python 3.11+ with `numpy`; animations additionally need `manim`. The Julia experiments need Julia 1.9+ (run with `-t 8` for 8 threads).

```bash
python crystal_model.py        # invariants + failure boundaries
python crystal_robustness.py   # load interference (result layer + performance layer)
python crystal_concurrency.py  # concurrency speedup
python crystal_fade_undo.py    # undo semantics comparison

julia --startup-file=no -t 8 julia/run_experiment.jl
julia --startup-file=no -t 8 julia/fold_large.jl
julia --startup-file=no -t 8 julia/fold_kstar.jl
julia --startup-file=no -t 8 julia/lerp_predict_k.jl
julia --startup-file=no -t 8 julia/growing_fold.jl
julia --startup-file=no -t 8 julia/adaptive_fold.jl
julia --startup-file=no -t 8 julia/transpose_reuse.jl
julia --startup-file=no -t 8 julia/mccm_3d.jl
julia --startup-file=no -t 8 julia/fold_limits.jl
julia --startup-file=no -t 8 julia/transpose_vs_fold.jl

# 3D animation (run from the manimations/ directory)
manim -pql examples/crystal_3d.py Crystal3DStill
```

The Julia implementation exploits three properties of the crystal network (see the header of `julia/mccm_fast.jl`):

- **Incremental owner**: `owner = argmin B` only improves as claims arrive, so a single comparison at write time maintains it; reads are O(1).
- **Monotonic pruning**: a claim worse than the current owner can never become the owner, so it is skipped outright (~66.7% of claims in our measurements).
- **Linear-interpolation prediction**: owner priority is a monotonically decreasing staircase; `lerp` extrapolation is closer to the next true value than "stay put".

Sample verification output:

```
[I3] same operation set, three arrival orders (forward/reverse/shuffled): PASS
[CRDT laws] commutative ✓ associative ✓ idempotent ✓
[I2] B grows only ✓ T grows only ✓ alpha monotonic ✓
[result layer] out-of-order ✓ / replay-after-failure ✓
```

## Key findings

1. **Strong robustness at the result layer**: load skew, timing jitter, and worker failure with replay never change the final state (a direct consequence of I3).
2. **No blocking propagation at the performance layer**: when one worker slows down, the completion time of the other workers is essentially unchanged in the lock-free version; the locked counterpart is amplified by roughly an order of magnitude. Measured ratios are noisy — the conclusion is an **order-of-magnitude difference**, not an exact multiplier.
3. **Boundary**: total makespan is still bounded by the slowest worker; arbitrary overwrite `A→B→A` breaks grow-only semantics and forces a return to global coordination.
4. **Folding (downsampling)**: merging `f×f` cells into one reduces memory by `f²` with a comparable speedup; homomorphism and associativity hold, provided post-fold operations are mapped to folded coordinates. At N=4000 and f=4 we measured a 6.7× speedup.
5. **Optimal worker count K\***: after folding, K\* has no monotonic trend. Re-scanning K every round costs about 10× a single round — not worth it. A two-point `lerp` prediction saves 56.6% versus full scans, but a fixed K (equal to the core count) is still cheaper for short workloads.
6. **Continuous growth**: folding is the real win (81.4% saved over 100 rounds); re-predicting K each round is a 285% overhead. Adaptive folding that folds dark regions while keeping bright ones preserves 96.1% of bright-region owners at 2.76× compression.

## An untested direction

A speculative idea, recorded but not validated: this "monotonic + coordination-free merge" structure might connect to state aggregation in distributed / federated training, or serve as a growth-style interpretability view. There are currently **no experiments** on this — corrections and discussion are welcome.

## Failure boundaries

- Arbitrary overwrites (changing a finalized element's intermediate value) → breaks monotonicity → requires a global lock
- Too-fine task granularity → parallel overhead exceeds the benefit (Windows process pool measured 0.4×)
- True "erasure" rather than visual fade-out → requires dirty rectangles / rollback, collapsing the monotonic premise

## Note on AI assistance

The core ideas, formal definitions, algorithm design, and conclusions were proposed and reviewed by the authors. AI assistance (WorkBuddy AI) was used for code writing, experiment scripts, documentation, and figure preparation. All experimental results were actually run and verified locally. This is an exploratory study, not a peer-reviewed publication — corrections and discussion are welcome.

## Links

- GitHub: https://github.com/zl764/mccm
- Gitee mirror: https://gitee.com/z_1234987/mccm
- Full exploration overview: [`docs/OVERVIEW.en.md`](docs/OVERVIEW.en.md) · [`中文版`](docs/OVERVIEW.zh-CN.md)
- Formal model: [`docs/MODEL.en.md`](docs/MODEL.en.md) · [`中文版`](docs/MODEL.zh-CN.md)
- Folding / K\*: [`docs/FOLDING.en.md`](docs/FOLDING.en.md) · [`中文版`](docs/FOLDING.zh-CN.md)
- Continuous growth: [`docs/GROWING.en.md`](docs/GROWING.en.md) · [`中文版`](docs/GROWING.zh-CN.md)
- Adaptive folding: [`docs/ADAPTIVE_FOLD.en.md`](docs/ADAPTIVE_FOLD.en.md) · [`中文版`](docs/ADAPTIVE_FOLD.zh-CN.md)
- Transpose and reuse: [`docs/TRANSPOSE_REUSE.en.md`](docs/TRANSPOSE_REUSE.en.md) · [`中文版`](docs/TRANSPOSE_REUSE.zh-CN.md)
- 3D generation: [`docs/MCCM_3D.en.md`](docs/MCCM_3D.en.md) · [`中文版`](docs/MCCM_3D.zh-CN.md)
- Folding limits: [`docs/FOLD_LIMITS.en.md`](docs/FOLD_LIMITS.en.md) · [`中文版`](docs/FOLD_LIMITS.zh-CN.md)
- Transpose vs fold: [`docs/TRANSPOSE_VS_FOLD.en.md`](docs/TRANSPOSE_VS_FOLD.en.md) · [`中文版`](docs/TRANSPOSE_VS_FOLD.zh-CN.md)

## License

MIT — see [LICENSE](LICENSE).
