# Monotonic Crystal Concurrency Model (MCCM)

> Abstracting "crystal network growth" as a lock-free concurrency model. Core result:
> **monotonicity + spatial partitioning + deterministic arbitration = a grow-only, spatially partitioned CRDT with priorities**.
> Convergence is not a convention — it is derived from the semilattice structure.

---

## 0. In one sentence

Each nucleus is an independent worker writing only its own spatial region (I1); growth is monotonic (I2);
boundary conflicts are resolved by deterministic tags (I3). Undo never deletes — it only appends a tombstone
and fades out monotonically — so no lock is needed at any point in the lifecycle.

---

## 1. Formal definitions

**Definition 1 (Space)** Space `S ⊆ Z²` is a finite set of lattice cells. Each cell `x ∈ S` belongs to at most one grain.

**Definition 2 (Grain / worker)** A grain is `gᵢ = (idᵢ, cᵢ, Pᵢ)`, where `idᵢ ∈ N` is unique, `cᵢ ∈ S` is the nucleus,
and `Pᵢ` is the local frontier state. Each grain is an independently schedulable worker.

**Definition 3 (Ownership tag · deterministic arbitration)** A tag is `τ = (d, id)` with `d = ‖x − cᵢ‖` the distance
from the cell to the nucleus. Define a total order:
`τₐ ≺ τ_b ⟺ (dₐ < d_b) ∨ (dₐ = d_b ∧ idₐ < id_b)`.
When frontiers meet, `min τ` wins — a pure function, unambiguous, requiring no communication or negotiation.

**Definition 4 (State = two grow-only sets)** A cell's state is `σ(x) = (B(x), T(x))`:

| Component | Meaning | Property |
|---|---|---|
| `B(x) ⊆ Tags` | Set of tags claiming this cell | grow-only set |
| `T(x) ⊆ Tags` | Set of tombstone markers | grow-only set |

`owner(x) = argmin B(x)`; `phase(x) = fading ⟺ T(x) ≠ ∅`.

**Definition 5 (Local operations)**

- `claim(i, x)`：`B(x) ← B(x) ∪ {(dᵢ(x), idᵢ)}` (light up / claim, grow-only)
- `retire(i, x)`：`T(x) ← T(x) ∪ {(dᵢ(x), idᵢ)}` (mark retired, grow-only)
- `grow(i)`：frontier advances along crystal directions; still a composition of `claim`s

**Definition 6 (Merge · semilattice operation)** `σ = σ₁ ⊔ σ₂` is defined cell by cell:

```
B(x) = B₁(x) ∪ B₂(x)        T(x) = T₁(x) ∪ T₂(x)
```

**Key design**: opacity `α(x)` is **not state**, but a pure rendering function
`α(x, t) = f(t − t_fade)` with `f` monotonically decreasing. `t_fade` is determined by `T(x)`.
Thus "fading out" is merely appending a tombstone tag plus a natural change in the rendering layer —
the state itself remains grow-only.

---

## 2. Three invariants

| ID | Invariant | Meaning | Guaranteed by |
|---|---|---|---|
| **I1** | No overlapping writes | Each cell belongs to one grain's write domain at a time | Spatial partitioning + `owner = argmin` |
| **I2** | Monotonicity | `B` and `T` grow only; `α` moves one way (growth 0→1, undo 1→0) | grow-only sets + monotone rendering function |
| **I3** | Deterministic convergence | Same operation set, any arrival order → same final state | `⊔` satisfies commutativity / associativity / idempotence |

---

## 3. Three theorems

**Theorem 1 (Lock-free convergence)** A system satisfying I1–I3 converges without locks or central coordination.
*Proof sketch*：`B` and `T` are grow-only sets; set union is commutative `A∪B=B∪A`, associative
`(A∪B)∪C=A∪(B∪C)`, and idempotent `A∪A=A` — exactly the three conditions for a CRDT semilattice.
`owner = argmin` is a pure function, so all replicas agree on ownership for the same `B`. ∎

**Theorem 2 (Undo compatibility)** Fade-out undo does not break I1–I3.
*Proof sketch*：`retire` only appends tags to `T` (grow-only), and `α` is monotone in time;
the whole process still only grows and merges commutatively. Hard deletion requires removing an element
from `B`, which a grow-only set cannot do — it would require a 2P-set or global rebuild, breaking I2/I3. ∎

**Theorem 3 (Coordination complexity)** Boundary arbitration is `O(1)` per contact point; global coordination is `O(0)`.
*Proof sketch*：arbitration is a pure comparison of two tags, computable locally by each worker,
with no message round-trips. The only "global" step is the final `⊔`, which is a per-cell independent union. ∎

---

## 4. Performance model

Let `n` be the number of grains, `m` frontier points per grain, `r` local rounds, and `b` boundary contacts:

```
W_local = n · r · O(m²)          local work (parallelizable, no sharing)
W_coord = O(b)                    boundary arbitration (pure function)
S(p) = W_total / (W_local/p + W_coord + W_overhead)
```

As `W_coord → 0` and granularity matches core count, `S(p) → p`. Measurements (`crystal_fade_undo.py`):

| Undo method | ×4 speedup | Explanation |
|---|---|---|
| Growth only | 1.12× | baseline with no shared writes |
| Fade-out undo | 1.07× | still grow-only, curve ≈ growth only |
| Hard delete | 0.32× | global lock serializes, `W_coord` inflates |

---

## 5. Failure boundaries (conditions where the model degrades)

1. **Arbitrary overwrite**: changing a finalized element `A→B→A` breaks grow-only → requires a global lock, degrading to ordinary concurrency.
2. **Too-fine granularity**: when `W_local/p < W_overhead`, speedup is negative (Windows process pool at 0.4× is an example).
3. **Shared random access**: if computation requires random reads/writes to a shared structure, `O(1)` arbitration inflates to `O(N)` coordination.
4. **Non-monotonic semantics**: when true "erasure" is required (not just visual fade-out), dirty rectangles / rollback are needed and the monotonic premise collapses.

---

## 6. Correspondence with prior workspace results

| This model | Workspace counterpart |
|---|---|
| Monotonicity premise | `Method Overview §1`: conditions for incremental rendering |
| `claim`/`fade` + monotone α | `Method Overview §1.5`: undo semantics (alpha fade instead of hard discard) |
| lerp growth syntax | `lerp` in `crystal_growth.py` / `node_linking.py` |
| Deterministic arbitration | id competition in `PolycrystalGrowth` / claimed locking in `MultiSourceNodeLinking` |
| Shared-free concurrency | `crystal_concurrency.py` / `crystal_fade_undo.py` measurements |
| Concurrency granularity = grain/scene | Earlier finding: "one process per point is pointless; scene-level parallelism 3×" |

---

## 7. Related work: does anything similar exist?

**Conclusion: nothing identical, but all three building blocks have mature predecessors.** This model combines them under crystal semantics.

### 7.1 CALM theorem — theoretical foundation (more fundamental than Theorem 1)

CALM = **Consistency As Logical Monotonicity**. Hellerstein and Alvaro, in
*Keeping CALM: When Distributed Consistency is Easy* (arXiv:1901.01930, 2019;
original work Alvaro et al., CIDR 2011), give the **precise statement**:

> A program has a consistent, coordination-free distributed implementation **if and only if** it can be expressed in monotonic logic.

This is a **necessary and sufficient condition** (iff), stronger than the one-directional derivation of Theorem 1.
Theorem 1 is in fact a special case of CALM applied to spatial growth. The companion languages
**Bloom / Dedalus** (bloom-lang.net, GitHub `bloom-lang/bud`) build this analysis into a language,
with the motto "disorderly programming — because order is expensive".

### 7.2 CRDT — mechanistic predecessor (industrially mature)

Shapiro et al. 2011 established CRDTs; mature libraries include **Yjs, Automerge, Riak**, with data types
such as G-Set, 2P-Set, OR-Set, and LWW-Register (see crdt.tech). Correspondence and differences:

| This model | CRDT counterpart | This model's change |
|---|---|---|
| `B`, `T` dual grow-only sets | The two G-Sets of a 2P-Set | `T` only drives visual fade-out, no real deletion |
| `owner = argmin B` | LWW-Register | Uses **geometric tags `(distance, id)`** instead of physical timestamps → no clock synchronization |
| Merge `⊔` | Semilattice union | Same |

**Difference**: general-purpose CRDT libraries carry no spatial/crystal semantics, and do not separate alpha from state.

### 7.3 Crystal growth simulation — semantic predecessor (mature in materials science)

Phase-field, level-set, and cellular automaton (CA) methods are standard for dendrite/grain growth,
with GPU-accelerated 3D dendrite simulations (e.g. *Computational Materials Science* 2017).
But they pursue **physical fidelity** and do not discuss distributed consistency, concurrency, or convergence —
different goals from this model.

### 7.4 Unique points of this model

1. Geometric invariants `(distance, id)` replace timestamps for deterministic arbitration (no clock sync, no LWW "last-writer-wins" dispute);
2. Alpha is demoted to a pure rendering function, thoroughly separating "visual undo" from "data state" (from workspace §1.5);
3. CALM monotonicity is instantiated in a concrete spatial-growth structure, with an executable verification kernel.

---

## 8. Load-interference robustness

"Robustness" must be split into two layers, with different conclusions:

### 8.1 Result layer — strong robustness

Load skew, timing jitter, and mid-flight worker failure **all leave the final state unchanged**. This is a direct
consequence of I3: merge `⊔` is order-independent, and grow-only sets are idempotent (repeated claim/retire
has no side effects). `crystal_robustness.py` measures: out-of-order arrival ✓, replay of all operations after
failure ✓, identical final-state fingerprints.

### 8.2 Performance layer — no blocking propagation (but bounded by makespan)

The key metric is not total time (determined by the slowest worker, masking differences) but
**the completion time of the other workers**. Measurements (8 workers, slow worker adds 4ms per op, median of 3):

| Configuration | Other workers' completion | Amplification |
|---|---|---|
| Lock-free · baseline | 0.004 s | — |
| Lock-free · with interference | 0.002 s | ≈1× (unchanged within noise) |
| Locked · baseline | 0.008 s | — |
| Locked · with interference | 0.095 s | **12×** |

The slow worker's own extra cost (0.202 s) does **not propagate** to others in the lock-free version;
the locked version amplifies it 12× via critical-section blocking. This is the value of "no shared writes + no locks":
a slow node only slows its own share.

**Boundary**: total time is still bounded by the slowest worker (makespan lower bound), and if the slow node holds
a globally required prerequisite (e.g. boundary arbitration depends on it), others still wait.
What is resisted is "interference propagation", not "eliminating the slowest node".

---

## 9. Verifiability

`crystal_model.py` is the reference kernel and `crystal_robustness.py` the robustness experiment, directly verifying:

- **I3**: same operation set, three arrival orders → identical final states;
- **CRDT three laws**: commutativity, associativity, idempotence of `⊔`;
- **I2**: after fade-out, `B/T` still grow only and `α` still decreases monotonically;
- **Failure boundary**: demonstrates that "hard delete" cannot be expressed with grow-only semantics.

Run with `python crystal_model.py`.
