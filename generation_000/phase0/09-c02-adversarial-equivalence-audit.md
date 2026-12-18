# C02 Adversarial Equivalence Audit (Agent 06)

Date: 2026-12-19. Read-only research and math analysis. Nothing implemented,
trained, benchmarked, or pushed.

User standard applied throughout: fundamental novelty is primary; a candidate
proven equivalent to an existing mechanism is archived even if faster; CPU
efficiency is a constraint, not the goal; recombination of published
mechanisms does not satisfy the novelty standard.

## Verdict up front

**Recommendation: KILL** (as a main-invention candidate; archive C02, retain
at most as a bounded reference/kill-test).

C02 decomposes, component by component, into published mechanisms, and the
decomposition is exact, not analogical:

1. The error recursion `w[t] = A d[t-1] + j[t]`, `c[t] = Q(w[t])`,
   `d[t] = w[t] - c[t]` is, by definition, **filtered error-feedback coding**
   (predictive vector coding with predictor `A` and a coordinate-erasure
   quantizer `Q`).
2. The set `{d : M(d) <= tau}` is **exactly** the maximal output admissible
   set `O_inf` of Gilbert & Tan (1991) for `(A, C=[1 0], Y=[-tau,tau])`.
   The "three-scalar future bound" is the finite determination of that set
   for this specific 2x2 matrix — an elementary corollary, proved below in
   four lines.
3. The correction policy reduces to **coordinatewise send-on-delta
   thresholding** of `u` and `v` at threshold `tau`, plus one extra trigger
   case. The "optimization" `argmin ||c||_0 s.t. M(d-c) <= tau` has the
   closed form `N_min = a + b + (1-a)(1-b)c` in three Boolean threshold
   tests; no solver, no new primitive.
4. Under first-coordinate readout the two-state unit is **exactly** a scalar
   second-order recurrence `u_t = u_{t-1} - beta u_{t-2} + r_t`.
5. Greedy partial correction is **not** sequence-optimal (explicit
   counterexample, §5), and no current-information-only deterministic
   tie-breaking rule can guarantee sequence optimality (§5).
6. No learning rule, coupling rule, or readout is specified, so there is no
   distinct learning/execution behaviour to rescue novelty; the parts that
   are specified are the parts that are equivalent.

What survives after removing known components: the specific closed form
`M(u,v)=max(|u|,|v|,|v-beta u|)`, the Boolean simplification, and the common
non-expansive norm `V` — all elementary specializations of MOAS / polyhedral
Lyapunov theory for one 2x2 companion matrix. That is, at most, a distinct
but incremental engineering observation. It does not meet the project's
"not recombination" standard.

Numerical checks run for this audit (consistency evidence, not proof;
proofs are given analytically): 50,000 random `(beta,u,v)` × 300 steps,
`max(sup|e_k| - M) = 0.0`; `max(V(A d) - V(d)) = 0.0`; Boolean formula
matched brute-force minimum over 100,000 random cases, 0 mismatches.

---

## 0. Candidate restated, and two specification gaps that matter

```
A(beta) = [[0,1],[-beta,1]], 0<beta<1
w[t] = A(beta) d[t-1] + j[t]        (pre-correction error)
c[t] = Q(w[t])                      (transmission)
d[t] = w[t] - c[t]                  (retained error)
M(u,v) = max(|u|,|v|,|v-beta*u|)
Q selects fewest coordinates from {(0,0),(u,0),(0,v),(u,v)}
  such that M(w-c) <= tau. Tie-breaking unspecified.
```

Gap 1 — **transmitted scalars are full-precision reals.** `c_i` is either
`0` or exactly `w_i`. `Q` is therefore not a finite-alphabet quantizer; it is
a coordinate-erasure / sparsification operator. Communication is counted in
scalars, not bits: one transmitted scalar costs 32 bits (FP32) plus
index/mask overhead. Any comparison with sigma-delta (finite bits per step)
or with bit-level methods must use bits, and on that accounting C02's
"1 scalar saved" is "32+ bits and an index saved, at the price of the
trigger computation". This is the same accounting used by Delta Networks /
EvNets (real-valued delta transmission), so C02 inherits their cost model,
not sigma-delta's.

Gap 2 — **the future bound is about a hypothetical input-free continuation.**
After correction, `M(d[t]) <= tau` guarantees the first-coordinate error
would stay `<= tau` forever *if no further input arrived*. In a network,
input `j[t+1]` arrives next step and `w[t+1] = A d[t] + j[t+1]` can exceed
any bound before correction. The operational guarantee is only the
post-correction bound `|d[t]_u| <= tau` (and `|d[t]_v| <= tau`), which
ordinary coordinatewise thresholding also provides (§3). The infinite-horizon
framing adds no operational guarantee beyond the per-step one when inputs
arrive every step; it matters only for genuinely silent intervals, where
event-based estimation already provides bounded-error guarantees (§2).

---

## 1. Equivalence to generalized error-feedback / predictive vector coding / sigma-delta

### 1.1 Exact mapping to filtered error feedback

Define quantization/erasure error `xi[t] = c[t] - w[t] = -d[t]`. Then

```
w[t] = j[t] + A d[t-1] = j[t] - A xi[t-1]
c[t] = w[t] + xi[t] = j[t] + xi[t] - A xi[t-1]
C(z) - J(z) = (I - A z^-1) Xi(z)
det(I - A z^-1) = 1 - z^-1 + beta z^-2
```

This is the defining structure of error-feedback quantization / noise
shaping: output equals input plus filtered quantization error, with noise
transfer operator `(I - A z^-1)`. Classical first-order sigma-delta has NTF
`(1 - z^-1)`, second-order `(1 - z^-1)^2 = 1 - 2z^-1 + z^-2`. C02's scalar
determinant `1 - z^-1 + beta z^-2` is a different polynomial (equal to the
classical second-order one only if `beta=1` and the middle coefficient were
`-2`, which it is not), so:

- **Generalized error-feedback mechanism: exact mathematical equivalence.**
  C02 *is* an instance, with matrix filter `A` and erasure quantizer `Q`.
- **Classical second-order sigma-delta: not equivalent.** Different NTF,
  different quantizer alphabet (real-valued erasure vs finite levels),
  different purpose (sparsity of transmission vs in-band SNR via
  oversampling; C02 has no oversampling, no decimation).
- **Predictive vector coding (DPCM family): exact equivalence of structure.**
  DPCM (Cutler 1952 lineage) predicts from reconstructed history, quantizes
  the prediction error, and feeds the reconstruction back so encoder/decoder
  stay synchronized. C02's sender retains `d[t]`, i.e. exactly the
  encoder-side copy of decoder error; `A d[t-1]` is the prediction of the
  error's evolution. The only specialization is predictor = companion
  matrix `A` and quantizer = coordinate erasure chosen by the `M<=tau` rule.
- **Sigma-Delta Quantized Networks (O'Connor & Welling, ICLR 2017): similar
  prior art, closer in application.** Neurons communicate discretized
  activation changes when accumulated change crosses a threshold; computation
  scales with change, not network size. C02 differs in using a two-state
  linear predictor and an MOAS-shaped trigger region instead of a scalar
  accumulator and interval threshold. That is a change of trigger-region
  shape inside the same mechanism family.

Differences that remain (and why they do not create novelty):

| Aspect | C02 | Error-feedback / DPCM / SDQN |
|---|---|---|
| Information access | sender knows exact downstream error `d` | same (encoder mirrors decoder) |
| State capacity | 2 reals/unit retained error | accumulator state, same class |
| Causal constraints | causal, current `w` only | same |
| Numerical behaviour | exact real transmission when sent; error bounded by `tau` post-correction | finite-bit quantization error, shaped spectrum |
| Compute/memory cost | trigger test per unit per step (§7) | accumulator + threshold per unit per step |
| Learning behaviour | **unspecified** | SDQN: pretrained nets converted; DPCM: no learning |

Algebraic equivalence here is strong because the recursion is *identical in
form*, not merely similar. The residual differences are parameterizations
(predictor matrix, trigger region, erasure vs finite alphabet), i.e. the
standard design space of the existing family.

### 1.2 The quantizer is a deadzone erasure, a known sparsifier

`Q(w)_i ∈ {0, w_i}` with the choice driven by threshold tests (§3) is
coordinatewise hard-thresholding / deadzone sparsification, applied to the
error state rather than to activations. Hard thresholding with retained
residual is error-feedback sparsification (the same structure as error
compensation in distributed SGD gradient compression, and as the
accumulator in EvNets, §2). No new operator is introduced.

---

## 2. Equivalence to event-based state estimation, MOAS, event neural networks

### 2.1 M(d) is exactly a maximal output admissible set (proof)

Gilbert & Tan (1991) define, for unforced `x(t+1)=A x(t)`, `y(t)=C x(t)`,
the maximal output admissible set `O_inf` = {initial states whose output
stays in constraint set `Y` for all `t>=0`}, and show that in discrete time
`O_inf` is generally representable by finitely many functional inequalities.

Claim: for C02's `A`, `C=[1 0]`, `Y=[-tau,tau]`,
`O_inf = {d=(u,v) : M(u,v) <= tau}`, and
`sup_{k>=0} |C A^k d| = M(u,v)`.

Proof. Error coordinates `e_0=u`, `e_1=v`, `e_{k+2}=e_{k+1}-beta e_k`
(from `A(u,v)=(v, v-beta u)`). So `e_2 = v-beta u` and
`M = max(|e_0|,|e_1|,|e_2|)`, attained within three steps. It remains to
show no later term exceeds `M`. Invariant: if a pair `(x,y)` satisfies
`max(|x|,|y|,|y-beta x|) <= M`, then the next pair `(y, y-beta x)` satisfies
it too, because the new third term is
`|(y-beta x) - beta y| = |(1-beta) y - beta x| <= (1-beta)|y| + beta|x| <= M`
for `0<=beta<=1`. By induction all `|e_k| <= M`. ∎

So the headline mathematical object of C02 — "future error bounded by three
scalar tests" — is the finite determination of `O_inf` for this matrix,
with determination index 2. Gilbert & Tan's theory already guarantees such
finite inequality representations exist and gives algorithms to generate
them; computing one for a 2x2 companion matrix is a textbook exercise
within that theory, not a new result about admissible sets.

Classification: **exact mathematical equivalence** (the trigger region *is*
an MOAS), under the stated restrictions (fixed `beta`, input-free
continuation, first-coordinate output, symmetric interval constraint).
Outside those restrictions (inputs arriving, multilayer coupling, learned
time-varying `beta`) the MOAS guarantee does not directly apply — but that
weakens C02's guarantee, it does not add novelty; robust/disturbance
variants of admissible sets also exist in the control literature
(Kolmanovsky & Gilbert lineage).

### 2.2 Event-based state estimation (Trimpe 2017)

Trimpe's emulation-based event-based estimation: each agent runs a local
copy of a centralized observer, transmits only when innovation (measurement
minus prediction) exceeds a threshold, and the event-based scheme emulates
the centralized observer up to **guaranteed bounds** with reduced
communication; stability extends to distributed control. Predictive/self
triggering variants compute future transmission times in advance.

Mapping to C02: sender-side copy of downstream state (retained `d`),
innovation-like quantity `w`, threshold trigger, guaranteed post-trigger
error bound, communication reduction as the objective. Differences: C02
transmits a *subset of coordinates* of a 2-vector (partial transmission),
uses an MOAS-shaped (polytopic) trigger region instead of a norm ball, and
is proposed inside a learned network rather than for a known plant/observer.
Partial/coordinate-wise transmission and polytopic trigger regions are
within the event-triggered control design space (coordinate-wise and
set-membership triggers are standard variants); the learned-network setting
is application context, not mechanism. Classification: **equivalent under
restricted assumptions / similar prior art** — same mechanism family, with
C02 a specialization (2-state linear error dynamics, polytopic region,
coordinate erasure). The one property C02 could claim — exact infinite-
horizon bound from three tests — is the MOAS property of §2.1, already
published in 1991.

### 2.3 Event Neural Networks (EvNets, Dutson et al., ECCV 2022)

EvNet neurons keep state variables including `d`, the not-yet-transmitted
delta (long-term memory), and `b`, the downstream best estimate; a
transmission policy sends `d` when `||d||` exceeds a per-neuron threshold
`h_i`; cost scales with amount of change; roughly order-of-magnitude
compute reduction reported on video tasks, convertible from existing nets
without retraining.

Mapping: EvNets' retained delta `d` is C02's retained error `d[t]`; the
threshold policy is C02's trigger; downstream estimate update by received
delta is C02's correction. Differences: C02's delta evolves under linear
dynamics `A` between transmissions (EvNets' delta accumulates input-driven
changes), C02 can transmit one of two coordinates, and C02's trigger region
is polytopic (`M<=tau`) rather than a norm ball (`||d||<=h`). None of these
changes the mechanism class: stateful neuron + retained unsent error +
threshold-triggered delta transmission. Classification: **similar prior
art, mechanism-equivalent family**; C02 = EvNet-style transmission wrapped
around a second-order linear recurrent unit (§4) with an MOAS trigger.

Note the direction of the comparison on guarantees: EvNets' retained-delta
design already prevents the silent-drift failure (unsent error is kept, not
discarded) that motivated C02 over RIU. C02 does not add a guarantee class
EvNets lacks in operational (inputs-arriving) conditions; its extra
guarantee is the input-free MOAS bound of §2.1.

---

## 3. Correction policy = Boolean thresholding of fixed linear projections

Let `a = 1[|u|>tau]`, `b = 1[|v|>tau]`, `c = 1[|v-beta u|>tau]`. Residuals:

| Correction | Residual | `M(residual)` | Feasible iff |
|---|---|---|---|
| none | `(u,v)` | `max(|u|,|v|,|v-beta u|)` | `a=b=c=0` |
| send `u` | `(0,v)` | `|v|` | `b=0` |
| send `v` | `(u,0)` | `max(|u|, beta|u|)=|u|` (beta<=1) | `a=0` |
| send both | `(0,0)` | `0` | always |

Hence minimum transmitted count is exactly

```
N_min = a + b + (1-a)(1-b)c
```

(verified against brute force, 100k random cases, 0 mismatches; proof is
the table). Consequences, each damaging to a novelty claim:

1. **The policy is coordinatewise send-on-delta, plus one extra case.**
   If `|u|>tau`, `u` must be sent; if `|v|>tau`, `v` must be sent —
   independently, exactly as in send-on-delta / Delta Networks / EvNets.
   The only deviation from independent thresholding is the case
   `a=b=0, c=1` (both coordinates within `tau` but `|v-beta u|>tau`),
   where one coordinate (either) must additionally be sent. The entire
   "future-bound-aware partial correction" mechanism is therefore:
   independent thresholding + an occasional extra transmission. It never
   *saves* a transmission relative to independent thresholding at the same
   `tau`; it only adds transmissions in the `c`-case to buy the
   input-free future bound. Any efficiency claim must therefore be made
   against a *larger* `tau` baseline or a different error criterion, not
   against same-`tau` thresholding, which C02 strictly dominates in cost.
2. **Implementation is three fixed linear projections + thresholds.**
   `M(d) = ||H d||_inf` with `H=[[1,0],[0,1],[-beta,1]]`. The trigger is a
   polytopic (convex, centrally symmetric) region — a norm ball of the
   polyhedral norm `M`. Thresholding a fixed polyhedral norm of the error
   state is set-membership event triggering, a known design choice.
3. **The `argmin ||c||_0` framing is decoration.** There is no combinatorial
   optimization; the feasible set structure collapses to Boolean logic.
   Presenting it as sparse optimization overstates the mechanism.

Classification: **exact reduction** to Boolean thresholding of fixed linear
projections; mechanism-equivalent to coordinatewise send-on-delta with a
polytopic trigger region.

---

## 4. Reduction to scalar second-order recurrence

Under first-coordinate readout, with downstream state
`h_t=(u_t,v_t)`, `h_t = A h_{t-1} + c_t`:

```
u_t = v_{t-1} + c_t^u
v_t = v_{t-1} - beta u_{t-1} + c_t^v
=> u_{t+1} = u_t - beta u_{t-1} + (c_{t+1}^u + c_t^v - c_t^u)
```

So the observable dynamics are exactly the scalar recurrence
`u_{t+1} - u_t + beta u_{t-1} = r_t` with effective input
`r_t = c_{t+1}^u + c_t^v - c_t^u`. The characteristic polynomial
`lambda^2 - lambda + beta` has roots `(1 ± sqrt(1-4beta))/2`: real decaying
modes for `beta<1/4`, damped oscillation with modulus `sqrt(beta)` for
`beta>1/4`, undamped at `beta=1` (period 6), a unit root at `beta=0`
(memory of one mode persists; `A_0(u,v)=(v,v)`).

This is the standard companion-form realization of a second-order linear
recurrence — the same object as higher-order linear recurrent units
(H-LRU-style `m`-th order recurrences rewritten with companion-like blocks),
oscillatory/SSM blocks, and classical AR(2) models. The two-state framing
adds no expressive power beyond the scalar recurrence plus the choice of
how `r_t` is formed from transmitted coordinates.

Caveats (algebraic ≠ execution/learning equivalence): the reduction is
exact for the *observable* `u` given the correction stream `c`. It does not
by itself prove that a scalar-recurrence implementation has identical
transmission sparsity (the effective stream `r_t` can be denser than `c`),
identical routing cost, or identical learning dynamics (gradients w.r.t.
`beta` and upstream weights pass through the hard trigger either way).
But the burden flips: any claimed advantage of the two-state form must be
located in sparsity/cost/learning, and §3 shows the sparsity is that of
coordinatewise thresholding, §7 shows the cost case is unproven and
structurally difficult, and no learning rule is specified at all.

Classification: **exact mathematical equivalence** of observable dynamics
under first-coordinate readout and a given correction stream; the unit
itself is a known second-order linear recurrent unit.

---

## 5. Counterexamples: greedy and tie-breaking

### 5.1 Greedy partial correction increases total transmission

`beta=0.5`, `tau=1`. Step 1: `w=(1.2, 0.8)`. Greedy sends `u` only
(`a=1,b=0`), retained `d=(0,0.8)`, cost 1. Full correction sends both,
retained `(0,0)`, cost 2. Step 2: input `j=(0.4,0.4)` both cases.
Greedy: `w = A(0,0.8)+(0.4,0.4) = (1.2,1.2)`, must send both, cost 2.
Full: `w=(0.4,0.4)`, sends nothing, cost 0. **Totals: greedy 3, full 2.**
Greedy per-step minimization is not sequence-optimal; it can be strictly
worse than the naive full-correction policy it is meant to improve on.
This refutes any claim that partial correction minimizes communication;
only an average-case claim could survive, and none has been measured or
bounded. (The retained `0.8` is precisely the error-feedback state doing
its known job — deferring, not eliminating, transmission.)

### 5.2 Tie-breaking is unspecified and cannot be fixed causally

Tie case: `a=b=0, c=1`, e.g. `beta=0.5, tau=1, d=(-0.75,0.75)`,
`M(d)=1.125`; sending `u` alone (residual `(0,0.75)`) or `v` alone
(residual `(-0.75,0)`) both restore `M<=1` at equal cost. The two choices
leave different retained errors, and which is better depends on future
inputs: with next input `(0.5,0.5)` one choice leads to total 3 scalars
vs 1 for the other; with `(-1.5,-1.5)` the ranking reverses (direct
substitution; same structure as §5.1). Therefore **no deterministic rule
using only current information can guarantee sequence-level optimality**
over unrestricted future inputs: for any fixed tie-break, an adversarial
continuation makes it the worse choice. Fixing this requires prediction of
future inputs (extra mechanism, extra cost, and entry into predictive
scheduling prior art) or acceptance of a heuristic. As specified, C02 is
not even a complete deterministic algorithm.

### 5.3 What these counterexamples do and do not kill

They kill: sequence-optimality, "partial correction minimizes
communication", and completeness of the specification. They do not kill a
possible average-case engineering benefit — but average-case benefit is an
empirical claim requiring measurement against the §3 baseline
(coordinatewise thresholding), which by §3 transmits *no more* than C02 at
equal `tau`. The plausible empirical claim is therefore narrow: at equal
*task accuracy*, C02's polytopic region might permit a larger `tau` than a
norm-ball region. That is a trigger-region shape tuning claim, incremental
by construction.

---

## 6. The V norm claim

`V(u,v)=max(|u|,|v|,|v-u|)`. Note `V = M` at `beta=1`. Claim:
`V(A(beta) d) <= V(d)` for `beta in [0,1]`.

Verification: `A d = (v, v-beta u)`, so
`V(A d) = max(|v|, |v-beta u|, |(v-beta u)-v|) = max(|v|, |v-beta u|, beta|u|)`.
`v-beta u = (1-beta)v + beta(v-u)`, a convex combination, so
`|v-beta u| <= max(|v|,|v-u|) <= V(d)`; also `|v|<=V(d)`, `beta|u|<=V(d)`.
Hence `V(A d) <= V(d)`. ∎ (Numeric check: max difference 0.0 over 50k
random cases.)

So `V` is a **common polyhedral Lyapunov / non-expansive norm** for the
whole family `{A(beta): beta in [0,1]}`, including time-varying `beta_t`.
This is correct and mildly elegant. It is also standard machinery:
polyhedral Lyapunov functions and invariant polytopes are classical in
control (the unit ball of `V` is an invariant polytope; cf. MOAS/`O_inf`
theory, §2.1 — indeed `{V<=tau}` is `O_inf` for `beta=1` and is invariant
for all smaller `beta`). Limitations: non-expansive is not contractive —
no decay rate follows (at `beta=1` dynamics are periodic, `A^6=I`; at
`beta=0` one mode persists exactly), so `V` gives boundedness, not
stability margin, not gradient stability during learning, and nothing once
inputs `j` or sender/receiver `beta` mismatch enter. Classification:
**correct, distinct-but-incremental observation** within known polyhedral
Lyapunov theory; not a fundamental contribution, and not load-bearing for
the architecture claim.

---

## 7. Analytical CPU break-even (no microbenchmark performed)

Per unit per step, C02 unavoidably pays, *whether or not anything is sent*:

- error update `w = A d + j`: ~1 multiply, 3 adds;
- trigger tests: `|u|,|v|,|v-beta u|` vs `tau` (the third reuses `v-beta u`
  only if implementation shares it): ~3 abs + 3 compares + Boolean logic;
- retained-error update and downstream state update `A h_bar + c`: similar
  small constant;
- mask/index generation for sent coordinates, and a scan over all units to
  find them (dense scan `O(N)` per step even at zero activity), or
  branch-per-unit with misprediction cost when activity is irregular.

The only saving is downstream mixing: if sent scalars feed a dense mixing
matrix `W` (fan-out `D` per scalar), dense execution costs `~2ND` MACs/step
for `N` units; C02 costs `O(N)` trigger overhead + `p·2ND` MACs where `p`
is the fraction of scalars sent, but each sent scalar triggers a column
axpy of length `D` that reads a `W` column (`4D` bytes FP32) with gather/
index overhead and worse cache/SIMD behaviour than streaming `W` once in a
dense GEMV/GEMM. Break-even requires roughly

```
p  <  1 - (trigger+scan overhead)/(2ND) - (sparse-column inefficiency)
```

with the inefficiency term growing as `D` shrinks and as activity becomes
less clustered. Regimes:

- **Small fan-out / unit-local coupling (`D` ~ O(1)–O(10)):** trigger
  overhead is comparable to total dense cost; C02 cannot win. This is the
  regime of the unit as specified (no coupling specified at all).
- **Large fan-out, very low `p`, clustered activity:** a win is
  arithmetically possible — this is exactly the regime Delta Networks /
  EvNets / sigma-delta networks already exploit, with cheaper triggers
  (one compare vs three) and, per §3, no more transmissions at equal `tau`.
  C02's trigger is strictly more expensive than the EvNet/Delta trigger
  while sending a superset of coordinates at equal threshold. Against the
  strongest existing baseline, C02 starts behind on both overhead and
  transmission count; it can only recover via larger-`tau`-at-equal-accuracy,
  an unmeasured empirical hope.
- **Dense or shifted input:** `p -> 1`, C02 = dense cost + trigger overhead
  + scatter overhead: strictly slower than dense, precisely when input is
  surprising. No mechanism in C02 bounds `p` away from 1.
- **SIMD opportunity cost:** dense recurrence+mixing vectorizes across
  units (AVX2/AVX-512: 8–16 FP32 lanes); per-unit branching destroys lane
  utilization unless reformulated branchless-masked, in which case the
  masked-off lanes still consume cycles and the saving collapses to memory
  traffic only. Block-structured execution (send/skip whole blocks)
  restores regularity but `p_block = 1-(1-p)^B` for independent activity
  (e.g. `p=0.10, B=16` → only ~18.5% of blocks skippable), so it needs
  learned clustering of activity — an additional unsolved mechanism.
  Bit-level methods (ternary/LUT/popcount) change the arithmetic itself
  and have their own prior art (BitNet, T-MAC-style LUT inference); they
  are not a rescue for C02, they are a different candidate family.

Conclusion: no analytical break-even advantage over existing event/delta
baselines is established; against dense, advantage exists only in a regime
already occupied by prior art with cheaper triggers. CPU efficiency was a
constraint, not the goal — but C02 does not clearly satisfy even the
constraint better than incumbents.

---

## 8. Does an existing method achieve the same guarantees at equal/lower cost?

Yes, componentwise and in combination:

| C02 property | Existing method | Cost comparison |
|---|---|---|
| Retained unsent error, threshold delta transmission | EvNets (2022), Delta Networks (2017), SDQN (2017) | 1 threshold test vs C02's 3 |
| Guaranteed bounded estimation error with reduced communication | Trimpe event-based estimation (2017) | norm/innovation trigger, proven bounds |
| Exact future-output bound from finite inequalities | Gilbert & Tan MOAS (1991) | general theory + algorithms |
| Error-feedback / noise-shaped transmission | sigma-delta, DPCM, error-compensated sparsification | finite-bit options C02 lacks |
| Second-order oscillatory recurrent unit | AR(2)/companion realizations, H-LRU/SSM blocks | identical observable dynamics (§4) |
| Block/bit-level CPU efficiency | Block-Sparse RNNs (Narang et al. 2017), Gray et al. block-sparse kernels, BitNet/T-MAC lineage | hardware-aligned; C02 scalar branching is not |

No property of C02 requires C02. The combination — EvNet-style transmission
+ AR(2) unit + MOAS trigger region — is a recombination of the rows above,
which the project standard explicitly rejects as novelty.

---

## 9. What survives after removing known components?

1. Closed form `M(u,v)=max(|u|,|v|,|v-beta u|)` for this `A` — elementary
   MOAS finite determination (§2.1). *Distinct but incremental.*
2. Boolean collapse `N_min=a+b+(1-a)(1-b)c` — elementary consequence of
   the residual table (§3); if anything it deflates the mechanism.
   *Distinct but incremental (as a simplification observation).*
3. Common non-expansive norm `V` for `beta in [0,1]` — polyhedral Lyapunov
   observation (§6). *Distinct but incremental.*
4. The specific assembly in a neural unit — *recombination*, excluded by
   the project standard.

No precise mathematical property has been identified that is present in
C02 and absent from prior work at the mechanism level. Originality claims
based on not having found the exact assembly in search results are not
evidence; the assembly's components and their governing theories are all
published, several for decades.

### Verdict by category

| Claim | Category |
|---|---|
| Error recursion = filtered error feedback / predictive vector coding | Exact mathematical equivalence |
| Trigger region `{M<=tau}` = MOAS `O_inf` for `(A,[1 0],[-tau,tau])` | Exact mathematical equivalence (restricted: fixed beta, input-free, first-coordinate output) |
| Correction policy = Boolean thresholding / coordinatewise send-on-delta + extra trigger | Exact reduction |
| Observable dynamics = scalar AR(2) recurrence | Exact mathematical equivalence (given correction stream, first-coordinate readout) |
| Relation to Trimpe event-based estimation | Equivalent under restricted assumptions / similar prior art |
| Relation to EvNets / Delta Networks / SDQN | Similar prior art, same mechanism family, cheaper triggers |
| Relation to classical sigma-delta | Similar family (error feedback), not equivalent (NTF, alphabet, purpose differ) |
| `V` common non-expansive norm | Distinct but incremental |
| Closed-form `M`, Boolean simplification | Distinct but incremental |
| Fundamental architectural novelty | **Not established; contradicted by above** |
| CPU advantage over strongest baseline | Unknown, analytically unfavourable (§7) |
| Learning behaviour advantage | Unknown — no learning rule specified |

## Recommendation: KILL

Archive C02 as a main-invention candidate under the user's standard
(equivalent ⇒ archive, even if faster — and faster is itself unproven).
Retain the report and counterexamples as negative-result record; C02 may
serve as a bounded reference implementation for trigger-region comparisons
only if a future candidate needs that control. Do not advance to
mathematical review as a novelty candidate: the mathematics is already
settled by the reductions above, and what remains (average-case trigger-
region tuning) is engineering optimization, explicitly out of scope as the
primary objective. Redirect search to mechanism space where a property can
be named that prior work lacks — per prior consultation, the learning-rule
× computational-organization interface is the least-charted axis, but that
is a search direction, not a claim.

## Sources

- Gilbert & Tan, "Linear Systems with State and Control Constraints: The
  Theory and Application of Maximal Output Admissible Sets", IEEE Trans.
  Automatic Control 36(9), 1991. http://web.eecs.umich.edu/~grizzle/GilbertFest/Gilbert(65).pdf
- Trimpe, "Event-based State Estimation: An Emulation-based Approach",
  2017. https://arxiv.org/pdf/1703.08342
- Dutson, Li & Gupta, "Event Neural Networks", ECCV 2022.
  https://arxiv.org/abs/2112.00891
- O'Connor & Welling, "Sigma Delta Quantized Networks", ICLR 2017.
  https://openreview.net/pdf/37af0925979873cd3ef970a6c387f5570ddbcfa0.pdf
- Narang, Undersander & Diamos, "Block-Sparse Recurrent Neural Networks",
  2017. https://arxiv.org/pdf/1711.02782
- Higher-order / block-diagonal linear recurrent units (companion-form
  recurrences). https://arxiv.org/html/2602.12021v3
- DPCM predictive coding background (Cutler 1952 lineage).
  https://www.sciencedirect.com/topics/computer-science/predictive-coding
