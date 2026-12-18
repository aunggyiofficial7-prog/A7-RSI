# Stage 1B — Adversarial Impossibility & Equivalence Attack

Agent 06, Adversarial Researcher. 2026-12-19.
Standard: fundamental novelty primary; recombination does not count;
equivalent candidate archived even if faster. CPU-native, $0, no
pretrained models. C01 (RIU) and C02 (two-state bounded correction)
already KILLED. This report attacks the search space itself, especially
learning-rule x computational-organization. No architecture equations
invented. No other Stage 1 work read.

Labels: **[Proven]** = theorem/derivation under stated assumptions.
**[Published]** = result in cited literature. **[Hypothesis]** = my
judgement, not evidence.

## 0. Headline verdict

The learning-rule axis is not empty; it is a dense catalogue in which
almost every "local / sparse / forward-only / event-driven" proposal
reduces, under its own stated assumptions, to one of: gradient descent
(exact, approximate, estimated, or smoothed), a three-factor Hebbian
rule, a bandit/zeroth-order estimator, or an index/routing data
structure. The dormant-memory recovery property is **provably dead
without a clue** (Section 4.1) and **reduces to learned hashing /
bandits / adaptive indexes with a clue** (Section 6). What remains
open is narrow and must be named as a separation, not as a mechanism
(Section 7).

## 1. Reduction catalogue — learning rules

For each family: reduction, assumptions, escape property.

### 1.1 Backprop / BPTT / truncated BPTT / RTRL
- **[Published]** Exact gradient of a fixed scalar loss. BPTT stores
  trajectory; truncated BPTT is BPTT on a window (biased gradient of
  full-horizon loss); RTRL is exact online gradient at O(n^4)/step for
  n hidden units, eligibility traces drop the Jacobian-propagation term
  and keep only the direct component (exact iff no recurrent coupling).
  https://arxiv.org/html/2603.15195
- Reduction trap: any rule computing dL/dtheta exactly, by any route
  (reverse, forward, settling, nudging in the limit), is gradient
  descent, not a new learning mechanism. Implementation locality does
  not change the algorithm's identity.
- Escape: an update that is provably **not** the gradient (nor an
  unbiased/biased estimator with vanishing bias) of any fixed scalar
  objective under the same information access, yet converges to
  solutions gradient methods cannot reach under equal budget. Note
  "not a gradient" alone is easy (any rotation field); the burden is
  the separation in reachable solutions per unit cost.

### 1.2 STE / surrogate gradients
- **[Published]** Forward uses hard function, backward substitutes a
  chosen derivative. This is gradient descent on a surrogate smoothed
  objective, with bias controlled by surrogate choice.
- Escape: none within the family; a rule whose update cannot be
  written as Jacobian-transpose times error for any surrogate Jacobian.

### 1.3 Hebbian / Oja / STDP / three-factor
- **[Published]** DeltaW = f(pre, post) is Hebbian; Oja adds decay =
  PCA; STDP is timing-kernel Hebbian; three-factor adds a global
  modulator M(t): DeltaW = M(t) f(pre,post). With M = reward prediction
  error this is policy-gradient / actor-critic credit assignment in
  synaptic clothing; with M = global error derivative it approximates
  backprop.
- Information limit **[Proven, counting]**: a scalar modulator carries
  at most log2(levels) bits/step of *which-synapse* information: zero.
  It can say "good/bad" but not "which of 10^6 synapses". Specificity
  must come from local eligibility, which only marks recently active
  synapses — the credit-assignment content is bounded by eligibility
  overlap statistics. Any claim of precise credit from a scalar signal
  plus local traces must show the trace itself encodes the missing
  information, and count trace maintenance cost (dense per-synapse
  state, updated every step: hidden dense cost, Section 3).
- Escape: a modulator with proven higher information content per unit
  cost than scalar broadcast, that is not itself a routed error vector
  (that would be backprop/feedback alignment).

### 1.4 Predictive coding
- **[Published]** Whittington & Bogacz 2017: for certain parameters PC
  weight change converges to backprop; fixed-prediction variants give
  exact backprop updates.
  https://www.biorxiv.org/content/10.1101/035451v1.full
  https://arxiv.org/html/2106.13082v6
- Reduction: PC trained supervised = backprop implemented by settling.
  Unsupervised PC = generative model / free-energy minimization, known
  since Rao & Ballard 1999.
- Escape: PC variant whose equilibrium update provably differs from
  both backprop and free-energy gradient, with a benefit. Settling
  time (iterative inference per step) must be counted as compute;
  most PC efficiency claims omit it. **[Hypothesis]** this omission is
  the single most common hidden cost in PC proposals.

### 1.5 Feedback alignment / DFA / sign symmetry / weight mirrors
- **[Published]** Random fixed feedback B replaces W^T; forward weights
  align to B. Update is still error-vector times local Jacobian —
  approximate gradient descent with a learned-by-alignment feedback
  path. Bartunov et al. 2018: FA/target-prop fall well short of
  backprop at ImageNet scale without extra alignment mechanisms.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC7930909/
- Escape: none claimed by the family itself; it is explicitly a
  backprop approximation. Novelty claims here are dead on arrival.

### 1.6 Equilibrium propagation
- **[Published]** Two-phase nudge; update approaches BPTT gradient as
  nudge strength beta -> 0; finite beta = biased gradient estimator.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC7930909/
- Escape: operation at finite beta where bias is the mechanism, with
  proven advantage over the exact gradient it approximates. Settling
  cost counted.

### 1.7 Target propagation / difference target propagation
- **[Published]** Propagates target activations through learned
  approximate inverses. Equivalent in intent to gradient descent;
  inverse models are extra networks with their own training cost
  (hidden dense cost).
- Escape: as 1.5. Dead as novelty.

### 1.8 Synthetic gradients
- **[Published]** Each layer learns to predict its future gradient.
  The predictor is trained on true gradients when they arrive; total
  system still computes exact gradients, just asynchronously.
- Reduction: backprop with a learned delay-compensator. Escape: none.

### 1.9 Evolutionary / zeroth-order / forward gradient
- **[Published]** ES/ZO estimate gradient of Gaussian-smoothed
  objective; estimator variance carries dimension factor d; ZO-GD is
  GD slowed by factor ~d in query complexity (Nesterov & Spokoiny).
  Intrinsic dimension, not parameter count, is the mitigating quantity.
  http://williampixell.github.io/Course/AIE6003/AIE6003W14.pdf
- Reduction: gradient estimation. Escape: a search distribution /
  perturbation structure whose variance provably beats the dimension
  bound for the problem class — that is a result in derivative-free
  optimization, and must be claimed there, against that literature.

### 1.10 Forward-only (Forward-Forward, local losses, greedy layerwise)
- **[Published]** Each layer optimizes a local objective (goodness,
  similarity, local prediction). This is greedy layerwise training
  (Hinton 2006 lineage) with new local losses. No global credit crosses
  layers, so compositional credit assignment is absent by construction;
  performance ceiling is the known cost.
- Escape: local objectives with a proven composition theorem — local
  optima compose to global optimum for a stated function class where
  greedy layerwise provably fails. Nobody has this in general.
  **[Hypothesis]** this is one of the few genuinely open slots.

### 1.11 Delta rule / LMS / Widrow-Hoff and gated variants
- **[Published]** DeltaNet/Gated DeltaNet: delta-rule writes to
  recurrent state, gating adds forgetting. Any "write only the
  surprising part" rule with error = target - prediction and outer
  product update is the delta rule; adding a gate is gated delta rule.
  This killed C01/C02 territory already.
- Escape: write rule not expressible as (key, error) outer product
  with scalar/vector gate.

## 2. State-variable renaming traps

**[Proven pattern, from C01/C02 audits]** Each disguise below is exact
under stated readout/coupling assumptions; a candidate must prove it
is *not* in the left column, not merely rename variables.

| Disguise | Actually is | Test |
|---|---|---|
| Two-state unit, first-coordinate readout | Scalar AR(2) companion recurrence | Eliminate second coordinate algebraically |
| Predict-then-correct with retained error | Filtered error feedback / DPCM / sigma-delta family | Write w=A d+j, c=Q(w), d=w-c; compute noise-transfer operator |
| Threshold on future-error bound | Maximal output admissible set (Gilbert & Tan 1991) | Is the safe set {d: sup future output <= tau}? |
| Wake-on-surprise units | Event-triggered estimation (Trimpe) / Delta Networks / EvNets | Compare vs last transmitted value; who retains unsent error? |
| Surprise-gated memory write | Titans / delta rule with gate | Is update outer product of key and error? |
| Learned routing to blocks | MoE gating / learned hashing / bandit | Is a score computed per candidate block? (then dense, Sec. 3) |
| Oscillator/phase units | Kuramoto / AKOrN / SSM with complex eigenvalues | Diagonalize: complex diagonal recurrence = SSM |
| Program/fragment units | DreamCoder / Stitch / library learning | Is unit a stored subprogram with MDL induction? |
| "Energy" settling dynamics | Hopfield / equilibrium propagation / PC | Is update gradient of an energy/free energy? |
| Attention-free token mixing | State-space model / linear attention | Is mixing a fixed or input-dependent linear operator? |

Rule: equivalence of observable dynamics + equal information access +
equal cost class = same mechanism, whatever the variables are called.
Algebraic equivalence alone does not prove equal learning behaviour —
but the burden of showing a learning-behaviour difference is on the
candidate, with the difference named before experiments.

## 3. Hidden dense computation

Where sparse/local claims hide O(N) or O(N^2) cost. Each must be
counted in any future candidate's cost model; omitting any one is
grounds for rejection without experiment.

1. **Deciding to sleep costs a scan.** Synchronous event-driven system
   pays Omega(N) prediction + residual + threshold per step regardless
   of wake fraction p. Sparsity saves correction, not the step.
   Sub-N cost needs scheduled/lazy wake-up with closed-form
   extrapolation — only valid for event-sparse input, and the wake
   queue itself is metadata to maintain.
2. **Routing scores are dense.** Scoring all N blocks to pick top-k is
   O(N) per query (MoE router, attention, learned hash query against
   all centroids). Sublinear routing needs an index; index maintenance
   is item 4.
3. **Topology gradients are dense.** RigL grows connections using
   instantaneous dense gradient information at update intervals; the
   "sparse training" cost includes periodic dense gradient computation.
   https://research.google/blog/improving-sparse-training-with-rigl
4. **Index maintenance.** LSH/learned indexes suffer update overhead as
   parameters/data drift; MONGOOSE exists precisely to schedule LSH
   updates adaptively. https://iclr.cc/virtual/2021/oral/3430
   Learned indexes: static RMI invalidated by inserts; ALEX pays
   gapped arrays + leaf retraining. https://arxiv.org/pdf/1905.08898
5. **Eligibility traces are dense state.** Per-synapse trace updated
   every step = O(parameters) memory traffic per step, even if weight
   updates are sparse.
6. **Settling/iterative inference.** PC/EP/energy methods pay
   iterations-to-equilibrium per input; rarely counted.
7. **Metadata per unit.** Thresholds, running variance (sigma EMA),
   last-transmitted value, wake queue, index entries: each is bytes
   read/written per step. At small unit size metadata can exceed the
   state it manages.
8. **Periodic rebuild / redistribution.** Sparse topology
   redistribution, index rebuild, hash table rehash: amortized cost
   must be stated with the rebuild trigger's worst case under shift,
   not just average case. Shift is exactly when rebuilds cluster.

## 4. Information-theoretic impossibility / lower bounds

### 4.1 Dormant-memory recovery: P <= BH/N **[Proven]**
Setup: N dormant blocks, read budget B blocks/step, horizon H steps,
target block I uniform over N, no clue about I, feedback from reading
a wrong block reveals only "not this one".
- Claim: P(find I within H) <= min(1, BH/N), for any adaptive strategy.
- Proof sketch: adaptivity gains nothing because posterior over
  unsearched blocks stays uniform; total distinct blocks examinable
  <= BH; I is uniform. Formally sum over strategies of indicator
  I in searched set; expectation = E|S|/N <= BH/N.
- Numbers: N=1024, B=16, H=8 => <= 12.5%. Target 90% is impossible
  in this setup. This part of the earlier consultation is correct.
- Assumptions that matter: (a) I uniform — a nonuniform prior helps
  only to the extent of its concentration; worst-case/shifted target
  restores the bound. (b) Feedback only eliminates — richer feedback
  (similarity scores) is a clue, see below. (c) Reading a block is the
  only access — metadata/index reads are also access and must count
  against B or be costed separately.

**What clue beats it, exactly:** to reach recovery probability q,
clue must shrink effective candidate set to <= BH/q. For q=0.9,
N=1024, B=16, H=8: candidate set <= 142, i.e. clue must supply at
least log2(1024/142) = **2.85 bits** about I at recovery time
(Fano-style counting; **[Proven]** as counting bound). In general
bits needed >= log2(N q / (BH)).
**What maintaining the clue costs:** the clue is a function of current
input/context and stored metadata. Three ways to get it, all known:
(i) index over blocks keyed by content/context — learned index / LSH,
maintenance cost Section 3.4, and index probe reads count as access;
(ii) router scoring blocks from context — dense O(N) scoring unless
indexed, then (i); (iii) prior learned from history predicting which
blocks become relevant — contextual bandit / sequence prediction,
regret lower bounds apply (4.3), and under distribution shift the
prior is exactly what breaks. There is no fourth way: information
about I must be stored somewhere before recovery or computed from
input at recovery; both are costed, known mechanisms.
**Verdict:** dormant recovery as stated is dead. With clue, it is
indexing/routing/bandits. A survivor would need a clue-maintenance
method with proven lower total cost (maintenance + probe + failure)
than learned-index/LSH/bandit baselines under shift — a data-structure
result, claimable only against that literature.

### 4.2 Local credit assignment **[Proven counting / Published]**
- Exact credit for all parameters from one scalar loss requires either
  reverse-mode traversal (backprop: O(parameters) work, stored
  activations), forward-mode per-direction (variance/query cost grows
  with dimension, 1.9), or settling to equilibrium (1.4/1.6, iteration
  cost). No known rule gets exact credit cheaper; this is the
  computational content of the weight-transport / locking problems.
- Scalar-modulator three-factor rules: information bound in 1.3.
- Open slot: approximate credit with a *proven* bias/variance/cost
  tradeoff strictly better than truncated BPTT + eligibility traces at
  equal memory traffic. **[Hypothesis]** unclaimed in general; most
  proposals never compare against that baseline.

### 4.3 Bandit / streaming-memory lower bounds **[Published]**
- Classical bandit regret Omega(sqrt(KT)); streaming bandits with
  sublinear arm memory: tight regret Omega((TB)^alpha K^{1-alpha}),
  alpha = 2^B/(2^{B+1}-1), B passes — memory restriction provably
  costs regret. https://ar5iv.labs.arxiv.org/html/2306.07903
- Experts with limited memory: roughly sqrt(n) memory necessary and
  sufficient for o(T) regret vs adaptive adversary.
  https://arxiv.org/pdf/2303.01673
- Consequence: any "learn which memory/compute to use, sublinear
  state" mechanism inherits these bounds in its bandit reduction.
  Beating them requires structure (context with proven mutual
  information to relevance) — and exploiting context is contextual
  bandits / learned routing, known.

### 4.4 Sublinear retrieval of re-relevant memory
- **[Proven]** Exact retrieval from N items with no index structure:
  Omega(N) worst case. With index: query sublinear, but build/update
  cost and space are the price (B-tree, LSH, learned index tradeoffs
  are decades-mapped). Approximate retrieval: LSH optimality results
  bound query time vs approximation factor.
- A "new mechanism" here must state which classical tradeoff it beats
  and prove it; otherwise it is an index.

## 5. Memory-access / CPU reality (analytical)

- **[Published]** SpMV-class kernels are memory-bandwidth bound with
  arithmetic intensity <= ~1/6 flop/byte (CSR, double); irregular
  access and low SIMD efficiency keep them far below peak.
  https://arxiv.org/html/1711.05487
  https://faculty.cc.gatech.edu/~echow/pubs/ics26-liuPS.pdf
- **[Proven arithmetic]** Sparse format pays index bytes per nonzero:
  value+index traffic can exceed dense value-only traffic unless
  density is low enough. Break-even density must be computed per
  format; "90% sparse" is not automatically faster.
- Branching per unit vs branchless masked SIMD: data-dependent
  branching risks misprediction; masked execution pays full width.
  Either way, per-unit decisions at scalar granularity fight the
  hardware. Block granularity helps only if activity clusters into
  blocks: P(empty block) = (1-p)^B for independent activity
  **[Proven]**; p=0.10, B=16 => only 18.5% blocks skippable. Learned
  clustering of activity is itself a mechanism needing proof and
  maintenance cost — and block-sparse RNNs are prior art.
- Cache: random block access = cache-line granularity; reading 16
  scattered blocks costs up to 16 lines regardless of bytes used.
  Sequential dense scan prefetches. Any read-budget claim must count
  lines, not scalars.
- **[Hypothesis]** At prototype scale (state fits L2), dense SIMD
  baselines are so cheap that sparse overhead rarely wins wall-clock;
  efficiency claims need scale where state exceeds cache, which $0
  CPU prototype may not reach. Novelty-first standard makes this
  secondary, but CPU constraint still applies as a filter.

## 6. Routing / index equivalence

A proposed mechanism is "just" a known one when:
- **Learned hashing / LSH**: context/query mapped to bucket(s), only
  bucket contents processed; hash learned or scheduled updates =>
  MONGOOSE/SLIDE family. https://iclr.cc/virtual/2021/oral/3430
- **Contextual bandit**: choose subset of arms/blocks by predicted
  reward, learn from observed reward only => bandit regret bounds 4.3.
- **Adaptive data structure**: structure reorganizes by access pattern
  (splay, move-to-front, ALEX gapped arrays) => amortized analysis
  literature applies; worst case under adversarial shift is the test.
- **MoE routing**: learned router scores experts, top-k dispatch;
  router cost + load balancing + expert capacity are known costs.
- **Learned index**: model predicts position/partition, bounded local
  search corrects => RMI/ALEX/PGM family.
  https://arxiv.org/pdf/1905.08898
Escape requires: selection function not representable as score-and-topk,
hash-to-bucket, or predict-and-correct, **or** a proven cost bound
beating all three families under equal assumptions including
maintenance and shift.

## 7. Verdict

### Provably dead (do not re-propose)
1. Dormant-memory recovery >=90% at N=1024,B=16,H=8 without clue —
   impossible (12.5% bound). With clue: indexing/routing/bandit.
2. Wake-on-surprise / predict-and-correct unit as novelty — C01/C02,
   exact equivalences.
3. Local rule that is exact gradient by another route (PC, EP limit,
   synthetic gradients, FA) claimed as new learning mechanism.
4. Scalar-modulator precise credit assignment — information bound.
5. Sparse execution speedup claimed from FLOP counts without scan,
   routing, metadata, index maintenance, and cache-line accounting.
6. Sublinear retrieval / routing claimed without stating which
   classical tradeoff (space, update, approximation, regret) is beaten.

### Open (not proven dead, no candidate yet)
1. Forward-only/local objectives with composition theorem (1.10).
2. Approximate online credit with proven tradeoff beating truncated
   BPTT + eligibility traces at equal memory traffic (4.2).
3. Clue maintenance for memory recovery with proven total-cost
   advantage over learned index/LSH/bandit under shift (4.1) — a
   data-structure separation, if it exists.
4. Activity clustering learned jointly with representation, with
   maintenance cost counted, beating block-sparse baselines (Sec. 5).
   **[Hypothesis]** likely recombination; burden of proof high.
5. Non-gradient update with separation in reachable solutions per
   cost (1.1 escape). No known instance.

### Precise property a survivor must have
A candidate survives Stage 1 only if it names, before any experiment,
a property P such that:
- P is stated mathematically (capability under explicit information
  access, state, and cost accounting including Sections 3 and 5);
- every family in Sections 1, 2, 6 provably lacks P under the same
  accounting, or P's absence in prior work is shown by explicit
  reduction failure, not by absence of search results;
- P is falsifiable at prototype scale with a kill criterion;
- the clue/information P requires is identified, with maintenance cost
  counted (Section 4.1 discipline applied generally).

If no such P can be named, the honest Stage 1 conclusion is that the
learning-rule x computational-organization axis, as currently framed,
contains no demonstrated opening — and search should move axis or
accept recombination-grade work explicitly. **[Hypothesis]** P, if it
exists, is most likely in open slots 1–3 above; I cannot name a
concrete P today, and inventing one here would repeat the C01/C02
error.
