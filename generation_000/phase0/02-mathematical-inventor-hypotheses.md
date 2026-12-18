# Agent 02 — Mathematical Inventor: Hypotheses for Phase 0

Date: 2026-12-19
Phase: 0 only. No training, no prototype, no GitHub actions.
Input: `GENERATION-000-CHARTER.md`, especially §2 (unconstrained P/E/G/C is a
gated-RNN reparameterization) and §3 (constrained RIU v0 sketch).

Deliverable: mathematical hypotheses stated precisely enough to be falsified,
a complexity/break-even derivation, and competing mechanisms that are not the
RIU, so Phase 1 chooses by evidence rather than by name.

Notation: state `s_t ∈ R^D`, input `x_t ∈ R^m`, `⊙` elementwise product,
`||·||` Euclidean norm, MAC = one multiply-accumulate.

---

## 0. Summary of position

1. The RIU becomes a testable candidate only under hard constraints (§1).
   Without them it is a reparameterization and there is nothing to test.
2. Even with constraints, there is a lower bound the proposal ignores:
   **deciding that a unit may sleep requires computing its prediction and
   its residual.** Synchronous RIU therefore costs `Ω(D)` per step plus the
   input projection, no matter how small the wake fraction `p` is. Sparsity
   saves correction and communication cost only. Truly sub-`D` per-step cost
   requires scheduled/lazy wake-up (§1.7), which is a different, stronger
   mechanism with its own failure modes.
3. Naive break-even vs a GRU at equal state size `D` is vacuous: the RIU is
   cheaper even at `p = 1` because it has far fewer parameters and far less
   per-step expressivity (§2.3). The only meaningful claim is about the
   **accuracy-vs-cost Pareto frontier**, not a single break-even point.
4. Two competing mechanisms with different fundamental units are proposed:
   discrete program-fragment rewriting units (§4) and continuous-time
   phase/oscillator units (§5), plus a sketched third (hyperdimensional
   binding state, §6). Each can win where the RIU loses and vice versa.

---

## 1. RIU v0, formalized

### 1.1 State partitioning

- `D = N · d`: `N` units, each holding `s_i,t ∈ R^d`. Reference scale for
  arithmetic below: `D = 1024`, `d = 16`, `N = 64`. `d` is a hyperparameter;
  `d → D` recovers a monolithic RNN, `d = 1` recovers per-coordinate gating.
  The architecture claim requires intermediate `d` to be better than both
  extremes; that is itself a testable hypothesis (H6, §3).
- Units are distinguishable only by (a) their predictor parameters,
  (b) their position in a fixed sparse communication graph (§1.5),
  (c) optionally a learned per-unit gate bias. Correction weights are
  **shared across units** in v0 (parameter economy + forces units to be
  interchangeable processors, which is part of the claim).

### 1.2 Sensory projection E — the hidden dense cost

Residuals require the observation in state space: `u_t = E x_t ∈ R^D`,
partitioned as `u_i,t ∈ R^d`, and `r_i,t = u_i,t − ŝ_i,t`.

If `E` is a dense learned `D × m` matrix, it costs `mD` MACs every step and
can dominate the whole budget (at `m = D`, `E` alone costs as much as one
GRU gate). v0 therefore constrains `E` to one of:

- **(E-a) Fixed sparse random projection**: each state coordinate reads
  `k_E ≪ m` input coordinates (e.g. `k_E = 8`), cost `k_E·D`, no learning,
  no collapse risk. Preferred for v0.
- **(E-b) Low-rank learned**: `E = A B`, rank `r_E ≪ min(m, D)`,
  cost `r_E (m + D)`. Collapse risk (§7.6) must be controlled.

A learned dense `E` is explicitly out of scope for v0: it reintroduces the
dense computation the architecture claims to avoid, and lets `E` and `P`
co-adapt into trivial solutions.

### 1.3 Cheap local predictor class P

Per unit, prediction uses only that unit's own previous state:

    ŝ_i,t = A_i s_i,t−1 + b_i

where `A_i` is restricted to one of two classes (v0 tests both as variants):

- **(P-diag)** `A_i = diag(a_i)`, `a_i ∈ (0,1)^d` via `a_i = σ(α_i)`.
  Copy-with-decay per coordinate. Cost `d` MACs/unit, `2D` parameters total.
- **(P-rot)** `A_i` block-diagonal with `2×2` blocks
  `ρ·R(θ)` (rotation-scaling, `ρ ∈ (0,1)`, `θ ∈ R`). Oscillator dynamics:
  can extrapolate periodic behaviour analytically. Cost `2d` MACs/unit.

Hard rules: no cross-unit terms in `P`; spectral radius `ρ(A_i) < 1`
strictly (stability, §7.1); `P` may not see `x_t`. Any variant where `P`
is a general MLP is not RIU v0 — it is the dense-predictor ablation.

### 1.4 Wake rule

Normalized surprise per unit:

    z_i,t = ||r_i,t|| / (σ_i · sqrt(d))

where `σ_i` is a per-unit running scale (EMA of `||r_i||/sqrt(d)`, decay
fixed in advance, e.g. 0.99; σ is **not** learned by gradient — see §7.5).

- **Primary rule (threshold)**: unit wakes iff `z_i,t > τ`, single global
  `τ` fixed before the experiment (not per task, not learned). Wake fraction
  `p_t = |W_t| / N` is then an *output* of the system, data-dependent,
  and must be reported as a time series, not only a mean.
- **Budget guard (optional cap)**: if `|W_t| > k_max`, keep the `k_max`
  largest `z_i,t`. This bounds worst-case compute but changes the mechanism
  (units compete); if used, `k_max` and cap-hit frequency are reported.
- Pure top-k (always wake exactly `k`) is **not** v0: it forces compute when
  nothing is surprising and caps response when everything is, destroying
  the very signal (`p_t` tracks surprise) that the architecture claims.

### 1.5 Sparse residual communication

- Fixed directed graph on units, out-degree `κ` (reference `κ = 6`):
  ring neighbours plus fixed random shortcuts, drawn once, published with
  the experiment. No learned dense routing in v0 (learned routing is a
  separate hypothesis; it also costs dense score computation).
- Only woken units send. Message from unit `j`: `φ(r_j,t) = tanh(U r_j,t)
  ∈ R^{d_m}`, `U` shared, `d_m ≤ d`.
- Only woken units receive-and-integrate in v0. (Variant where sleeping
  units accumulate messages into a buffer is noted as v0.1; it changes the
  cost model because buffer writes are per-edge per-step.)

### 1.6 Correction operator C and full update

For woken unit `i ∈ W_t`:

    s_i,t = ŝ_i,t + g_i ⊙ [ V r_i,t + Σ_{j→i, j∈W_t} M φ(r_j,t) ]

- `V ∈ R^{d×d}` shared, `M ∈ R^{d×d_m}` shared, `g_i ∈ (0,1)^d` per-unit
  learned gate (static parameter, not input-dependent in v0 — an
  input-dependent gate `G(r)` as in the original proposal is an ablation,
  because it adds a per-woken-unit network and another collapse path).
- For sleeping unit `i ∉ W_t`: `s_i,t = ŝ_i,t`. The residual is discarded.
  This is the defining act of the architecture: **unexplained input below
  threshold is forgotten by construction.** §7.2 bounds the resulting error.

Readout: `y_t = R s_t` (or small MLP) — readout cost is common to all
baselines and excluded from comparisons, but stated.

### 1.7 The scheduling variant (v0-sched) — where sub-D cost could live

Synchronous v0 computes `ŝ`, `r`, `z` for all `N` units every step: `Ω(D)`.
To go below that, a unit must predict *when* it will next need to wake and
sleep until then, extrapolating in closed form:

- With P-rot/P-diag, `ŝ_i,t+h = A_i^h s_i,t + (Σ_{ℓ<h} A_i^ℓ) b_i` is
  analytic. If inputs arrive as sparse events (most `x_t = 0` or unchanged),
  a unit can compute the earliest `h` at which its error bound could cross
  `τ` and register a wake time in a priority queue. Per-step cost becomes
  `O(events · (d + κ d_m)) + O(log N)` queue operations.
- This only works if the input stream itself is event-sparse or piecewise
  constant. On dense input (every step brings new information to every
  unit), the error bound crosses immediately and v0-sched degenerates to
  synchronous v0 plus queue overhead.
- Hypothesis H7 (§3) states this boundary precisely. v0-sched is **not**
  required for Generation 000; it is recorded so that "event-driven" claims
  are not smuggled into synchronous results.

### 1.8 Learning rules: local candidate vs BPTT control

Same architecture, two training methods, reported separately. Conflating
"architecture works" with "local learning works" is prohibited.

- **Control (BPTT)**: full backprop through time, with the hard wake rule
  replaced during training by a soft surrogate
  `w_i = σ((z_i − τ)/T)` multiplying the correction term, temperature `T`
  annealed toward 0; hard rule at evaluation. Train/eval mismatch is a
  measured quantity (report accuracy at `T→0` hard rule, not soft).
- **Local candidate L1 (predictor-only local)**: predictor parameters update
  from own residual only:
  `Δα_i ∝ r_i,t ⊙ s_i,t−1 ⊙ a_i ⊙ (1−a_i)` (gradient of `½||r_i||²`),
  `Δb_i ∝ r_i,t`. Correction/readout still trained by BPTT. This tests
  whether prediction can be learned locally without claiming full local
  credit assignment.
- **Local candidate L2 (three-factor)**: correction weights update as
  `ΔV ∝ δ_t · e_i,t` where `e_i,t` is a per-unit eligibility trace
  (`e ← λe + ∂s_i/∂V` local term) and `δ_t` is a broadcast scalar/vector
  task-error modulator. No weight transport, no backward pass through time.
  Predicted weakness: multi-step credit assignment (§7.7).


---

## 2. Complexity per step and break-even vs dense GRU

### 2.1 RIU v0 cost as a function of wake fraction p

Let `p = |W_t|/N ∈ [0,1]` (use mean `p̄` for budgeting, but report the
distribution; worst-case `p_t` determines latency).

| Component | MACs / step | Notes |
|---|---|---|
| Sensory projection E-a | `k_E · D` | fixed sparse; E-b: `r_E(m+D)` |
| Prediction ŝ (P-diag) | `D` | P-rot: `2D` |
| Residual + norm + compare | `≈ 3D` | subtract, square-accumulate, scale |
| Wake selection | `O(N)` threshold | top-k cap adds `O(N log k_max)` |
| Correction, woken units | `pN · d²` | shared `V` applied per woken unit |
| Messages, woken senders | `pN · (d·d_m + κ·d·d_m)` | encode once, integrate per edge |
| **Total** | `C_RIU(p) = (k_E + 4)D + p·D·(d + d_m(1+κ))` | using `N·d = D` |

Key structure: a **fixed floor** `(k_E+4)D` paid even at `p = 0`, plus a
term linear in `p`. Sparsity can only remove the second term.

Reference numbers (`D=1024, d=16, N=64, k_E=8, d_m=16, κ=6`):
floor `= 12·1024 ≈ 12.3k` MACs; slope `= 1024·(16 + 16·7) = 1024·128
≈ 131k` MACs at `p=1`. So `C_RIU(0.1) ≈ 25k`, `C_RIU(1) ≈ 143k` MACs/step.
Parameters: `E` fixed (0 learned), predictor `2D`, `V` `d²=256`,
`U,M` `2·d·d_m=512`, gates `D` — total learned ≈ `3.3k`, i.e. the RIU at
`D=1024` is a **very small model wearing a large state**. This matters in §2.3.

Memory traffic: state `D` floats read+written every step (prediction and
residual touch every unit), so bandwidth is `Ω(D)` even when `p=0`. On CPU,
for small `d`, gather/scatter over woken units and branch misprediction on
the wake test can cost more than the MACs saved. FLOPs are a lower bound on
cost, never the headline metric; wall-clock at fixed thread count is.

### 2.2 Dense GRU cost

GRU with hidden size `D`, input size `m`: three gates, each `(D+m)·D` MACs:

    C_GRU = 3D(D + m),    params ≈ 3D(D + m)

Reference (`D=1024, m=64`): `C_GRU ≈ 3.34M` MACs/step, params ≈ 3.34M.

### 2.3 Break-even, and why the naive version is vacuous

Solve `C_RIU(p*) = C_GRU`:

    p* = [3D(D+m) − (k_E+4)D] / [D(d + d_m(1+κ))]
       = [3(D+m) − (k_E+4)] / (d + d_m(1+κ))

Reference numbers: `p* = [3·1088 − 12]/128 ≈ 25.4`. Since `p ≤ 1`, the RIU
is cheaper than the GRU at **every** wake fraction — by ~23× even at `p=1`.
This is not evidence for the architecture. It is evidence that the comparison
is unfair: the GRU has ~1000× more parameters. A cheaper-but-weaker model
always "wins" a cost-only break-even.

Three comparisons are meaningful; all three must be reported:

1. **Iso-state** (same `D`): measures raw cost; expected RIU win, proves little.
2. **Iso-parameter**: GRU hidden size `D_G` chosen so `3D_G(D_G+m) ≈ params_RIU`.
   At reference RIU params ≈3.3k, `D_G ≈ 20` — a tiny GRU. If the RIU cannot
   beat *that* on accuracy, its large sparse state is worthless.
3. **Iso-accuracy / Pareto** (the real claim): sweep sizes for both families,
   plot accuracy vs measured CPU wall-clock/step (and vs MACs). The RIU
   hypothesis is that its frontier dominates the GRU frontier on sparse-event
   tasks and is dominated on dense tasks. A single operating point proves
   nothing; frontier crossing is the result.

Under iso-accuracy, break-even wake fraction `p*` becomes an empirical
quantity: the largest mean wake fraction at which RIU still matches GRU
accuracy at lower wall-clock. Pre-registering a target (proposal: RIU must
match GRU accuracy within 1 percentage point at ≤0.5× wall-clock with
`p̄ ≤ 0.3` on the sparse-event task) makes H1 (§3) falsifiable. The exact
thresholds are for the Independent Validator to approve before any run.

### 2.4 Where the original 4.00× claim sits

The proposal's arithmetic (10% correction + 15% overhead ⇒ 4×) implicitly
assumes correction cost ≈ full-update cost and overhead ≈ 15% of it. In v0
terms that means `(k_E+4)D + 0.1·D(d+d_m(1+κ)) = 0.25·C_full`. Whether this
holds depends entirely on what `C_full` is (iso-state GRU: easily true and
meaningless; iso-accuracy competitor: unknown until measured). The 4× figure
should not be quoted as a property of the architecture.


---

## 3. RIU hypotheses: prediction, kill observation, risk

Each hypothesis is stated so a defined observation kills it. Threshold values
marked ◊ are proposals for the Validator to fix before experiments.

**H1 — Sparse-cost advantage (core claim).**
Prediction: on a sparse-event stream (mostly predictable state, rare
meaningful change), RIU v0's accuracy-vs-wall-clock frontier dominates a
GRU's; concretely ◊ iso-accuracy within 1pp at ≤0.5× GRU wall-clock/step,
mean wake fraction `p̄ ≤ 0.3`, single global `τ`.
Kill: no point on the RIU frontier beats the GRU frontier, or the win
requires per-task `τ` tuning, or `p̄ > 0.3` at iso-accuracy.
Risk: win is an artefact of task design (task secretly encodes the wake
structure). Mitigation: shifted + dense tasks mandatory (charter §6).

**H2 — Wake fraction tracks surprise.**
Prediction: `p_t` is low during predictable stretches, spikes at genuine
change points, and mean `p̄` is materially lower on sparse than on dense
input (◊ at least 2× difference) without retuning `τ`.
Kill: `p̄ ≈ 1` on all tasks (sparsity never engages), or `p̄ ≈ 0` with
accuracy collapse (units never wake), or `p_t` uncorrelated with injected
change points.
Risk: σ_i adaptation (§7.5) normalizes away the signal, making `z_i`
stationary by construction and `p_t` uninformative.

**H3 — Graceful degradation under shift.**
Prediction: under mid-stream distribution shift, `p_t` rises (system
"notices"), accuracy drops less than a compute-matched GRU's, and accuracy
recovers as predictor adapts; no silent failure mode where error grows
while `p_t` stays low.
Kill: shifted accuracy drop ≥ GRU's, or large error with low `p_t`
(blindness), or `p_t` saturates at 1 permanently after shift (no recovery).
Risk: discarded sub-threshold residuals accumulate (§7.2); many small
shifted errors, each below `τ`, sum to a large state error that never
triggers a wake. This is the single most likely failure mode.

**H4 — Local learning (separate claim, separate verdict).**
Prediction: L1 (local predictor learning) matches BPTT-trained predictor
quality (residual distribution, downstream accuracy ◊ within 2pp).
L2 (three-factor) is predicted to work on short-horizon tasks and fail on
multi-hop/long-credit tasks — that boundary is the result either way.
Kill: L1 materially below BPTT control; or L2 fails even short-horizon.
Risk: local predictor objective (minimize own residual) conflicts with task
objective — a unit can minimize residual by becoming insensitive, destroying
information the readout needed (§7.6).

**H5 — CPU wall-clock follows the FLOP model.**
Prediction: measured wall-clock/step is affine in `p̄` with floor/slope
ratio roughly matching §2.1, and RIU beats dense GRU wall-clock at the
H1 operating point on the target CPU at fixed threads.
Kill: sparse overhead (branching, gather/scatter, cache misses) makes
wall-clock flat or worse despite fewer MACs — the classic sparse-on-CPU trap.
Risk: small `d` (16) makes per-unit operations too small for SIMD; the
fixed `Ω(D)` floor dominates and `p` barely matters.

**H6 — Intermediate unit size is optimal.**
Prediction: at fixed `D` and budget, accuracy/cost is best for intermediate
`d` (◊ `8 ≤ d ≤ 64`), worse at `d=1` (no unit-level structure, wake noise)
and `d=D` (monolithic, no sparsity).
Kill: monotone improvement toward either extreme ⇒ "unit" concept adds nothing.
Risk: optimum `d` is task-specific, weakening the architecture claim to a
tuning knob.

**H7 — Scheduled wake-up boundary (v0-sched, later phase).**
Prediction: sub-`D` average per-step cost is achievable iff input is
event-sparse/piecewise-constant; on dense input v0-sched ≥ synchronous cost.
Kill: scheduled variant wins on dense input too (would refute the error-bound
argument and demand explanation) or loses even on event-sparse input
(queue overhead dominates).
Risk: error-bound computation itself costs more than the step it skips.

---

## 4. Competing mechanism A — Program-fragment rewriting units

Different fundamental unit: not a vector cell, but a **discrete reusable
fragment** (a small program/rule: pattern → transformation). State is a
multiset of active fragments plus a working buffer; update is
match-and-rewrite, not vector arithmetic.

- **State**: working memory `w_t` (structured tokens) + library `F` of
  fragments, each `f = (pattern, rewrite, cost)`.
- **Update**: find fragments whose pattern matches part of `w_t`; apply the
  best-scoring rewrite (score = match quality − λ·description length);
  if none matches above threshold, fall back to a small generic processor
  and record the episode as a candidate new fragment.
- **Learning**: fragment induction by compression — a recurring episode
  subsequence is promoted to a fragment iff it reduces total description
  length (MDL criterion) on held-out episodes; fragments that stop paying
  for themselves are pruned. No gradients.
- **Cost/step**: matching cost `O(|F| · match)` naive — the honest weakness;
  indexing (pattern hashing) is part of the mechanism, and its cost is counted.

Falsifiable claim A: on tasks with recurring compositional structure, fragment
units reach a target accuracy with ◊ ≥5× fewer training episodes than
GRU/RIU (sample efficiency is the claim, not per-step cost), and generalize
compositionally (novel combinations of known fragments) where vector models
interpolate and fail.
Kill A: sample-efficiency advantage absent, or matching/indexing cost makes
wall-clock uncompetitive at equal accuracy, or fragment library grows without
bound (MDL criterion fails to prune).
Predicted weakness (state it before testing): distribution shift — fragments
encode yesterday's structure; shifted accuracy should drop *more* than
GRU/RIU. Our fragment experiment (recurring 37.5%→80.8%, shifted
28.3%→22.9%) is consistent with both the claim and the weakness.
Mathematical risks: combinatorial matching blow-up; credit assignment for
fragment induction is search, not optimization (no gradient signal);
library interference (overlapping patterns, rewrite non-confluence —
order of application changes result); MDL threshold is a sensitive knob
that can be tuned to fake the result.

## 5. Competing mechanism B — Phase/oscillator units (continuous time)

Different fundamental unit: a **phase** `θ_i ∈ S¹` with natural frequency
`ω_i` (and optionally amplitude). State lives on a torus, not in `R^D`;
communication is phase coupling, computation is synchronization pattern.

- **Dynamics**: `dθ_i/dt = ω_i + Σ_j K_ij sin(θ_j − θ_i − ψ_ij) + I_i(t)`,
  integrated analytically between input events (free evolution is exact:
  `θ_i(t+h) = θ_i(t) + ω_i h` when uncoupled/weakly coupled).
- **Input** enters as phase-resetting impulses; **readout** is a function of
  relative phases (e.g. which units are phase-locked to which).
- **Learning**: adjust `ω_i`, `K_ij`, `ψ_ij` by local phase-difference rules
  (Hebbian/STDP-like: coupling strengthens when units fire in consistent
  phase relation). BPTT through an ODE solver as control.
- **Cost**: per input event `O(κ)` coupling updates for affected units;
  between events, zero steps — time itself does the computation. This is
  the only candidate here whose cost scales with *events*, not with `T·D`,
  without needing a wake-prediction bound.

Falsifiable claim B: on timing/periodicity/order tasks (predict next event
time, sequence order over long gaps, rhythm continuation), oscillator units
match GRU/RIU accuracy at cost independent of gap length, where RIU/GRU pay
per-step cost across the whole gap.
Kill B: accuracy requires dense numerical integration (analytic advantage
evaporates), or readout from phases cannot express the needed distinctions,
or synchronization collapse (all units lock to one phase, state capacity → 0).
Predicted weakness: dense symbolic input (language-like) — phases are a poor
code for arbitrary high-dimensional content; expect RIU/GRU to dominate there.
Mathematical risks: phase wrapping makes losses non-convex and gradients
periodic (many equivalent minima); coupling can cause either total sync
(capacity collapse) or chaos (positive Lyapunov exponent, error explosion);
frequency learning is ill-conditioned over long horizons (small `Δω` ⇒ large
phase error at large `t`); stability analysis is per-regime, no global guarantee.

## 6. Competing mechanism C (sketch) — Hyperdimensional binding state

Unit: none — a single high-dimensional bipolar/binary hypervector
`h ∈ {−1,+1}^D`, `D` large (e.g. 8192), updated by algebraic operations:
binding `⊗` (elementwise product / XOR), bundling `⊕` (sum + sign),
permutation `ρ` for sequence order. `h_t = sign(ρ(h_{t−1}) + bind(k_t, v_t))`
style updates; readout by similarity search against a cleanup memory.

Claim C: compositional structure (role–filler binding) generalizes
systematically, and per-step cost is `O(D)` *bitwise* operations — extremely
cheap on CPU (64 coordinates per machine word), possibly beating RIU
wall-clock despite larger `D`.
Kill C: interference capacity (~`sqrt(D)` items before SNR collapses) is
exceeded by task demands, or cleanup-memory search cost dominates.
Risks: capacity/interference bounds are hard mathematical ceilings, not
tuning problems; learning the codebook is the unsolved part; similarity
readout is `O(|memory|·D/64)` per query.


---

## 7. Mathematical risks of RIU v0 (consolidated)

### 7.1 Stability
Sleeping dynamics contract (`ρ(A_i)<1`), but woken update Jacobian
`J_i = A_i + g_i⊙V·(∂r_i/∂s_i) + message terms` can have spectral radius
> 1, especially with shared `V` applied by many units simultaneously
through the graph (effective Jacobian is block-sparse with `κ` coupling;
Gershgorin bound grows with `κ·||M||·||U||`). No global stability guarantee
exists for the switched (wake/sleep) system: switching between individually
stable modes can still diverge. Mitigation to test: constrain `||V||`,
`||M||` spectral norms; report state-norm time series as a required diagnostic.

### 7.2 Error accumulation from discarded residuals
Let `e_t` be state error vs a hypothetical always-wake system. Sleeping step:
`e_{t+1} ≤ ρ·e_t + ||r_discarded,t||`, with `||r_discarded|| ≤ τσ√d` per
unit by construction. Steady-state bound: `e_∞ ≤ τσ√d/(1−ρ)`. As `ρ→1`
(long memory), the bound explodes: **the units that remember longest
accumulate the most silent error.** Worse, the bound is per-unit; correlated
sub-threshold residuals across units (exactly what a distribution shift
produces) sum coherently in the readout. This is H3's kill mechanism.

### 7.3 Gradient flow through thresholding
Hard wake rule: gradient w.r.t. `τ`, `σ_i`, and the wake decision itself is
zero almost everywhere. Soft surrogate training fixes differentiability but
introduces train/eval mismatch and a temperature hyperparameter; as
`T→0`, gradients through `w_i` vanish or explode (`σ'((z−τ)/T)/T`).
Sleeping units receive gradient only through predictor path `Π a_i` over
sleep duration — vanishing for long sleeps, so precisely the long-memory
behaviour is hardest to train by BPTT.

### 7.4 Dead units and threshold collapse
- Dead unit: never wakes ⇒ correction path never trained for it ⇒ its
  residual stays uninformative ⇒ never wakes. (L1 local predictor learning
  partially breaks the cycle; BPTT-only training does not.)
- If `τ` were learned with a compute penalty `λ·p̂`: optimum collapses to
  `τ→∞` (wake none) for large `λ`, `τ→0` (wake all) for small `λ`; the
  interesting middle is a knife-edge in `λ`. Hence `τ` fixed, `λ` absent,
  in v0 — and any future learned-`τ` variant must show a stable interior optimum.
- Symmetric collapse: all units wake every step (`p=1`) reduces RIU to a
  structured RNN with extra overhead — must be reported, not hidden by
  averaging `p` over tasks.

### 7.5 Scale normalization traps
`z_i = ||r_i||/(σ_i√d)` with EMA `σ_i`: after a shift, `σ_i` adapts upward,
`z_i` re-normalizes, wake rate returns to baseline while the world is still
shifted — adaptation erases the alarm. Slow EMA delays this; frozen `σ_i`
(after warmup) preserves alarm but makes `τ` scale-sensitive across tasks.
v0 must pick one, state it, and H2/H3 results are only valid for that choice.
Proposal: frozen-after-warmup for the shift test, EMA variant as ablation.

### 7.6 Trivial / collapse solutions
- Predictor + projection co-adaptation: `E` learns to emit what `P` predicts
  (residual → 0, state carries no input information). Blocked in v0 by
  fixed sparse `E` (E-a); returns immediately if E-b/dense E is allowed
  without an information-preservation objective.
- Insensitivity collapse under L1: unit minimizes own residual by predicting
  a constant and ignoring input — locally optimal, globally destructive.
  Requires readout/task pressure on the predictor, which pure local learning
  does not provide. This is a principled objection to L1, to be answered by
  measurement (H4), not by assumption.
- Gate collapse: `g_i → 0` (correction disabled, pure predictor rollout)
  can be a local optimum early in training.

### 7.7 Local learning credit assignment
L2's three-factor rule assigns credit via eligibility traces with decay `λ`;
effective credit horizon `~1/(1−λ)` steps. Tasks needing longer credit
(multi-hop reasoning over long gaps) are outside its reach by construction,
not by tuning. Any L2 success claim must state the horizon it was tested at.

### 7.8 Expressivity ceiling (honest bound)
Shared correction `V`, diagonal/block predictor, fixed graph: RIU v0's
per-step function class is strictly weaker than a GRU's at equal `D`.
There exist update functions (dense cross-coordinate mixing every step)
that RIU v0 cannot represent at any `p`. The bet is that natural streams
rarely need them. Dense-task results (charter §6 task 3) measure the price
of that bet; a large dense-task deficit is not a bug to tune away, it is
the architecture's stated trade-off — but it caps where RIU could ever deploy.

---

## 8. Decision structure for Phase 1

| Candidate | Fundamental unit | Claimed advantage | Predicted weakness | Decisive test |
|---|---|---|---|---|
| RIU v0 | vector cell + cheap predictor | accuracy/cost frontier on sparse-event streams | silent error accumulation; dense input | H1+H3 (frontier + shift) |
| A: fragments | discrete program/rule | sample efficiency, compositional generalization | shift; matching cost | episodes-to-accuracy, shifted split |
| B: oscillators | phase on S¹ | cost independent of gap length; timing | dense symbolic content; sync collapse | long-gap timing task |
| C: hyperdimensional | single algebraic state | bitwise-cheap composition | capacity ceiling ~√D | binding/recall load sweep |

Phase 1 should not pick a winner by argument. Minimum decisive set:
one sparse-event task (RIU home), one recurring-compositional task
(fragment home), one long-gap timing task (oscillator home), one dense
task (everyone's away game), each with a shifted split, GRU frontier as
common reference. A candidate that wins only at home and collapses away
is a special-purpose mechanism — possibly still valuable, but not a
general architecture, and must be labelled as such.

## 9. What this report does not claim

- No novelty claim: predictive coding, sparse/event-driven computation,
  oscillator networks, fragment/program induction, and hyperdimensional
  computing all have prior art. Novelty, if any, is in the specific
  constraint combination + measured frontier, pending Agent 01/06 review.
- No performance claim: every number above is arithmetic on stated
  reference dimensions, not a measurement.
- Thresholds marked ◊ are proposals requiring Validator approval before
  any experiment; changing them after seeing results invalidates the test.
