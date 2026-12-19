# MCCM Exploration Overview — From Animation Interpolation to a Concurrency Model

> This is a **standalone index and summary** that threads the entire exploration into one line: from a small
> question about linear interpolation, step by step to an executable concurrency model, then to a series of
> engineering validations on folding / prediction / adaptivity.
>
> Core result in one sentence: **monotonicity + spatial partitioning + deterministic arbitration = a grow-only,
> spatially partitioned CRDT with priorities**; convergence is derived from the semilattice structure, not convention.
>
> All experiments were run locally (Julia 1.13 / Python 3.11, 8 threads). Exploratory study, not peer-reviewed work.

---

## 0. Exploration map (question → conclusion)

| # | Question | Conclusion | Nature |
|---|---|---|---|
| 1 | Can lerp implement crystal growth? | Yes, but with a division of labor: **rules decide what shape grows; lerp decides how it grows smoothly** | Concept clarified |
| 2 | Is lerp faster? | No. Interpolation is not the bottleneck (15M calls in 150ms, 0.05ms/frame) | ❌ Negative result |
| 3 | Cost of attaching interpolation to a scene | The dominant factor is *how* it is attached: clearing updaters when a segment finishes is **38%** faster; changing curves ≈ 0 | ✅ Optimization |
| 4 | Challenge over C's `i/n` | Numerically equivalent; built an explicit discrete-step version matching the C loop exactly | Consistency check |
| 5 | Can crystal growth be race-free concurrency? | Yes: monotonic growth + spatial partitioning + deterministic arbitration; boundary arbitration ≈ 0 | ✅ Theory |
| 6 | Does undo break concurrency? | My first answer was wrong; fade-out undo stays lock-free (≈ growth only), **only hard delete collapses it** | ⚠️ Corrected |
| 7 | Formalize the idea | Got **MCCM**: two grow-only sets + `owner=argmin` + alpha as pure rendering function | ✅ Modeling |
| 8 | Anything similar in the wild? | Nothing identical; foundation is the **CALM theorem** (iff), mechanism predecessor is CRDT | Literature positioning |
| 9 | Robust to load interference? | Strong at result layer; no blocking propagation at performance layer; but bounded by makespan | ✅ Layered result |
| 10 | Is a random seed start better? | Changes only the process, not the result (argmin determinism); recommend "random seed + Poisson constraint" | ❌ No result change |
| 11 | Can it start from any number of nodes? | Yes — provided **monotonicity + deterministic merge**; multi-party overwrite breaks it | Precise boundary |
| 12 | Optimal worker count K\* vs. scale | Lock-free → coordination ≈ 0 → K\* ≈ ∝N until it hits core/memory ceiling | ✅ Scaling law |
| 13 | Redo in Julia | Three invariants PASS; naive version speedup **0.2~0.4×** (negative) | ⚠️ Exposed implementation flaw |
| 14 | Shared grid with partitioned writes | Speedup turns positive and rises with N (N=400 **1.94×**) | ✅ Optimization |
| 15 | Remove read scans with lerp + crystal properties | Incremental owner + monotonic pruning (**66.7%** skipped) + lerp trajectory prediction | ✅ Optimization |
| 16 | Effect of folding on K\* | Not monotonic (two factors compete); **K\* itself is ambiguously defined** | ⚠️ Open question |
| 17 | Continue working after mid-run folding | Consistency / homomorphism / associativity all PASS; **operations must map to folded coordinates** | ✅ Pitfall corrected |
| 18 | Large-scale folding in Julia | N=4000 f=4 **6.7×** faster, memory **16×** lower; gains grow with scale | ✅ Verified |
| 19 | Re-select K every round after folding | Not worth it: scan cost ≈ **10×** a single round | ❌ Negative result |
| 20 | Predict K\* with lerp | Two-point fit of a wide U-shaped valley; **56.6%** cheaper than full scans, but dearer than fixed K | Partially holds |
| 21 | Is folding + prediction better under continuous growth? | **Folding is the real win (81.4% saved long-run); prediction is a 285% burden** | ⚠️ Corrected |
| 22 | Fold bright/dark regions on demand | **Fold dark, keep bright**: 2.76× compression, bright-region retention **0.961**; reversed, bright collapses to 0.101 | ✅ Holds |
| 23 | Transpose then reuse the lattice | Isomorphism PASS, commutes with folding; but ghost-claim boundary and **3.17×** cost → not worthwhile | Conditional negative |

**Tally**: of 23 questions, ~11 positive conclusions, 7 negative/corrected, 5 boundary clarifications.
Negative results are recorded too — that is a defining feature of this exploration.

---

## 1. Model core

```
σ(x) = (B(x), T(x))          B = claim set, T = tombstones; both grow-only
owner(x) = argmin B(x)       deterministic arbitration: distance first, grain id breaks ties
alpha(x,t) = f(t - t_fade)   monotonically decreasing pure rendering function, not part of state
merge ⊔ = set union → commutativity / associativity / idempotence (CRDT semilattice)
```

**Three invariants**:

| ID | Invariant | Guaranteed by |
|---|---|---|
| I1 | No overlapping writes | Spatial partitioning + argmin |
| I2 | Monotonicity | B/T grow only, alpha moves one way |
| I3 | Deterministic convergence | ⊔ satisfies the three CRDT laws |

**Theoretical position**: a special case of the CALM theorem (consistent + coordination-free implementation ⟺
monotonic logic) applied to spatial growth; mechanistically 2P-Set / LWW-Register, but with geometric tags
`(distance, id)` instead of timestamps → no clock synchronization. Separating alpha from state lets visual
undo preserve monotonicity.

---

## 2. Three threads running through everything

### Thread A: monotonicity is the master key
From "undo semantics" to "any number of start nodes" to "incremental owner + pruning", every positive result
comes from one property: **the union of grow-only sets is a semilattice operation**. Whoever breaks monotonicity
(hard delete / multi-party overwrite / dependence on prior state) must return to global coordination.
This is the single most useful invariant of the whole exploration.

### Thread B: measurement beats intuition (corrected many times)
- Asked "is lerp faster?" → measured no (interpolation is not the bottleneck)
- Answered "undo breaks concurrency" → measured no (fade-out is lossless), admitted error and re-ran
- Measured interference with total time → bogus data; measuring "other workers' completion time" was correct
- Used "minimum area CV" to pick K\* → K=2 always winning was a geometric coincidence, an uninformative metric
- Single `@elapsed` → noise made K\* jump between 2/6/7; switched to min / median
- Judged "is predicting K worth it?" → intuition said yes, measurement showed probe cost kills it

### Thread C: optimize the real bottleneck
- Naive Julia version copies the whole grid per thread → speedup 0.2~0.4× (negative)
- Switched to shared grid + partitioned writes → positive
- Found the bottleneck was read scans → incremental owner + monotonic pruning → 1.94×
- Found folding saves **memory bandwidth** → larger scale, larger gains (N=4000, 6.7× faster)

---

## 3. Key figures at a glance

| Topic | Key number |
|---|---|
| Concurrency speedup (pure compute) | 8 threads, 3.0~4.5× |
| MCCM real workload speedup | N=400, 1.94× (optimized) |
| Monotonic pruning | 66.7% of claims skipped |
| lerp trajectory prediction | 100% closer to truth than "stay put" |
| Folding memory | f=2/3/4 → 4×/9×/16× lower |
| Folding time (N=4000) | f=4, 6.7× faster |
| K\* full-scan cost | ≈ 10× a single round |
| lerp K prediction | 56.6% cheaper than full scan, <20% performance cost |
| Continuous-growth folding | T=100 long run, 81.4% saved, last round 19× |
| Adaptive folding | 2.76× compression + bright retention 0.961 |
| Transpose cost | 3.17× a fresh grid allocation |

---

## 4. Practical decision guide

| Scenario | Recommendation |
|---|---|
| General concurrency | Just fix K = core count; the valley is wide under monotonic structures, no need to chase exact K\* |
| Grid too large / memory pressure | Fold with f=2~4; **post-fold operations must map to folded coordinates** |
| Continuously growing network | Always fold (bounded sawtooth vs. unbounded growth); do not re-predict K each round |
| Want to preserve precision in active regions | Adaptive folding: fold dark, keep bright (use `cnt` as brightness signal) |
| Need mirror / symmetric layout | Transpose-and-reuse is fine, but ensure historical owner priority is not better than new claims |
| Need true "delete" | Monotonic premise collapses; global coordination is mandatory |
| Task granularity too fine | Parallel overhead > benefit (Windows process pool measured 0.4×) |

**Do not**: re-scan K every round (10× cost); lerp-predict K every round (+285%); use pure transpose reuse as an
optimization (3.17×); pick K\* with an uninformative metric (area CV); draw conclusions from a single timing.

---

## 5. Open questions / boundaries

1. **K\* definition ambiguity**: "optimal parallel worker count (by time)" vs. "number of random seed nodes (nuclei)"
   are two different things, mixed in earlier experiments and not yet strictly separated.
2. **Adaptive folding storage**: currently reduces *effective cell count* while the physical array keeps holes;
   real memory savings need compact storage / sparse indexing.
3. **Brightness signal**: high `cnt` does not necessarily mean "important"; if dark regions have business value,
   use `op` priority or a custom weight instead.
4. **Transpose ghost claims**: historical excellent owners transposed into a new active region cause pollution;
   a "history aging" mechanism is needed (not yet implemented).
5. **Predictor's applicable domain**: only pays off when K's range is far larger than core count, or coordination
   overhead is significant; MCCM's lock-free valley is too wide to justify it.
6. **Untested conjecture**: the monotonic + coordination-free merge structure might connect to state aggregation
   in distributed / federated training, or to growth-style interpretability views; no experiments yet.

---

## 6. File index

### Formal model
- `docs/MODEL.en.md` — definitions / invariants / theorems / performance model / failure boundaries / related work (CALM, CRDT) / robustness
- `docs/MODEL.zh-CN.md` — Chinese version

### Extended experiments (each with its own document)
| Document | Topic | Companion script |
|---|---|---|
| `docs/FOLDING.en.md` | Folding correctness + large scale + K\* scan + lerp K prediction | `fold_large.jl`, `fold_kstar.jl`, `lerp_predict_k.jl` |
| `docs/GROWING.en.md` | Continuous growth: folding is the win, prediction a burden | `growing_fold.jl` |
| `docs/ADAPTIVE_FOLD.en.md` | Fold dark / keep bright and the reverse comparison | `adaptive_fold.jl` |
| `docs/TRANSPOSE_REUSE.en.md` | Transpose isomorphism / ghost claims / cost | `transpose_reuse.jl` |

### Kernel and original experiments
- `julia/mccm_fast.jl` — high-performance kernel: incremental owner + monotonic pruning + lerp prediction + shared-grid partitioned writes
- `julia/run_experiment.jl` — correctness / speedup / pruning / lerp verification
- `crystal_model.py` — Python reference kernel (three invariants + CRDT laws + failure boundaries)
- `crystal_robustness.py` — load-interference robustness (result layer + performance layer)
- `crystal_concurrency.py` — concurrency speedup (thread / process pool)
- `crystal_fade_undo.py` — undo semantics comparison (fade-out / hard delete)
- `examples/crystal_growth.py` — Manim dendrite / polycrystal animations
- `examples/lerp_discrete.py` — discrete linear interpolation (cf. C's `i/n`)

### Reproduction commands

```bash
# Python
python crystal_model.py && python crystal_robustness.py \
  && python crystal_concurrency.py && python crystal_fade_undo.py

# Julia (with -t 8)
julia --startup-file=no -t 8 julia/run_experiment.jl
julia --startup-file=no -t 8 julia/fold_large.jl
julia --startup-file=no -t 8 julia/fold_kstar.jl
julia --startup-file=no -t 8 julia/lerp_predict_k.jl
julia --startup-file=no -t 8 julia/growing_fold.jl
julia --startup-file=no -t 8 julia/adaptive_fold.jl
julia --startup-file=no -t 8 julia/transpose_reuse.jl
```

---

## 7. Note on AI assistance

The core ideas, formal definitions, algorithm design, and conclusions were proposed and reviewed by the authors;
AI assistance (WorkBuddy AI) was used for code writing, experiment scripts, and documentation organization.
All results were actually run and verified locally. Exploratory study, not peer-reviewed work — corrections welcome.

MIT license — see [LICENSE](../LICENSE).
