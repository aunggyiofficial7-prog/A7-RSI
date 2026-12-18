# Agent 06 — Adversarial Researcher: Attack on A7 RSI / Predictive Residual RIU

Phase 0 only. No training, no prototype, no GitHub action was performed.
Charter read: `~/workspace/own-llm/new-architecture/GENERATION-000-CHARTER.md`.
Other agents' Phase 0 files were not read.

## Executive verdict

The proposal currently has a name, a suggestive equation, and a research
organization chart. It does not yet have a new computational mechanism.

Every ingredient already exists, usually in a stronger and better-tested form:
predict–residual–correct is Kalman filtering and predictive coding; gated
targeted state correction is the delta rule / DeltaNet / Gated DeltaNet;
surprise-triggered memory writing is Titans; conditional sparse activation is
conditional computation / MoE; thresholded event communication is spiking
networks; cheap diagonal recurrence is the SSM/Mamba line; local predictive
learning is predictive-coding networks; and the agent loop is automated
architecture search, not recursive self-improvement.

The constrained RIU v0 in the charter is at least falsifiable. That is its main
virtue. But the constraints create a fundamental squeeze:

> **Make the predictor cheap and corrections sparse, and the model loses
> expressivity, trainability, and stability. Restore expressivity with a
> powerful correction network, dense communication, iterative inference, or
> backprop-through-time, and the claimed compute advantage and novelty drain
> away.**

That squeeze — not implementation effort — is the main reason to expect failure.

---

## 1. Mathematical objections

### 1.1 The equation is a reparameterization, not a mechanism

Proposal:

```text
ŝ(t+1) = P(s_t)
r_t    = E(x_{t+1}) − ŝ(t+1)
s_{t+1} = ŝ(t+1) + G(r_t) ⊙ C(r_t)
```

With unrestricted `P, E, G, C`, this is not a new function class. It is a gated
recurrent update written in predict–correct notation.

Construction: double the state dimension. Let the augmented state be
`(s, 0)`, set `P(s,0) = (s,0)` and `E(x) = (0, e(x))`. Then
`r = (−s, e(x))`, so `r` contains both the old state and the input. Choose
`G = 1` and `C(r) = (F(s,x) − s, 0)` for any desired RNN update `F`. The RIU
equation then implements exactly that arbitrary RNN.

Conversely, every RIU of this form is an RNN: `s' = F(s,x)` with
`F(s,x) = P(s) + G(E(x)−P(s)) ⊙ C(E(x)−P(s))`.

So, absent hard constraints, "Predictive Residual Intelligence" denotes a
notation for recurrent networks. A notation cannot be novel, cannot be
falsified, and cannot explain any efficiency. All scientific content must come
from constraints such as: predictor structure, wake rule, correction support,
communication graph, learning rule, and precision. The charter correctly moves
in that direction; the original proposal does not.

Even the constrained version must state constraints as mathematics, not
adjectives. "Cheap", "local", "sparse", and "event-driven" are not yet
definitions. Cheap relative to what, in FLOPs, bytes moved, or wall-clock?
Local in which graph metric? Sparse in expectation, worst case, or by
construction with a hard top-k cap?

### 1.2 The information bottleneck: sleeping units learn nothing new

A sleeping unit evolves by its predictor alone: `s_i' = P_i(s_i)`. That is a
deterministic function of its past. It injects **zero new information about the
current input** into that unit. All new information entering the state at a
step must pass through the woken units' corrections.

This gives a hard capacity trade-off. If only a fraction `p` of units wake, the
per-step write bandwidth into memory is bounded by the woken correction
channel. A task that requires writing many independent facts per step —
associative recall with several new key–value pairs, dense text, multi-object
tracking — must either:

1. wake many units (`p → 1`, compute saving dies), or
2. make each woken correction very wide/dense (correction cost dies), or
3. fail to write the information (accuracy dies).

There is no fourth option. Any claimed win must show which horn of this
trilemma the task avoids, and why real target tasks avoid it too. A sparse-event
synthetic task avoids it by construction; that proves the task is sparse, not
that the architecture is generally efficient.

The same argument applies in reverse for readout: if only woken units may
communicate, information stored in sleeping units is unavailable until they
wake. Persistent memory that cannot be read on demand is not memory; it is
archived state. Associative recall needs content-dependent read addressing,
which is precisely the expensive, dense, input-dependent operation the design
tries to avoid.

### 1.3 Cheap predictors have weak dynamics; strong dynamics are not cheap

The charter's cheap predictors — diagonal, low-rank, oscillator,
copy-with-decay — are linear or near-linear per unit. Diagonal linear dynamics
cannot, while asleep, perform:

- content-dependent routing (where the next state depends on a comparison
  between input and stored keys);
- permutation composition and other non-commutative state tracking (the classic
  failure zone of diagonal/linear recurrences; order matters and diagonal
  updates commute);
- selective copying based on a cue;
- nonlinear feature binding across units (no cross-unit mixing while asleep).

Oscillators add rotation within a 2-D block, not general computation. Low-rank
adds a small shared subspace, which becomes a bottleneck and a contention point.

The design answer is "the correction network handles hard cases when units
wake." Correct — and fatal to the pitch if hard cases are common. The
architecture then becomes: a weak cheap model for easy steps plus an expensive
model for hard steps, plus routing overhead. That is conditional computation,
known since the 1990s, and its success depends entirely on the easy/hard split
in real data. For language, almost every token is "hard" in the sense of
carrying new information; the predictable part is syntax-like regularity that
existing models already exploit cheaply.

### 1.4 Thresholding breaks gradients exactly where learning is needed

Wake rule: unit wakes iff `|r_i| > θ_i`. This is a step function. Its gradient
is zero almost everywhere and undefined at the threshold. Consequences:

- **Dead units.** A unit that never wakes receives no correction-path gradient
  and may never learn to become useful. This is the MoE expert-collapse /
  dead-expert problem, worsened because the router here is residual magnitude,
  which the model itself controls (see 1.5).
- **No gradient for the threshold.** `θ` cannot be learned by ordinary
  backprop. Straight-through estimators introduce biased gradients; REINFORCE-
  style estimators introduce variance. Either way, the "local learning" story
  gets complicated fast.
- **Top-k is not a fix.** Top-k selection is also piecewise-constant in the
  selection set; gradients flow only through selected units' values, not through
  the choice. MoE needed years of load-balancing losses, noise injection, and
  capacity factors to make this trainable at scale. RIU inherits all of it.
- **Train/test mismatch.** If training uses soft gates for differentiability and
  inference uses hard thresholds for sparsity, the deployed model is not the
  trained model. Reported sparsity and accuracy must come from the same hard
  model, or the result is an artifact.

### 1.5 The residual gate is gameable by the model itself

The wake decision depends on `r = E(x) − P(s)`, both learned. The model can
reduce wake rate without becoming more intelligent by:

- shrinking `E(x)` toward the prediction (representation collapse: encode less,
  surprise less, wake less, and quietly lose information);
- inflating predictor output scale or threshold-relative scaling;
- encoding input into directions/units that are already awake, overloading a
  small subset while the rest sleep forever.

Conversely, if the task loss rewards responsiveness, the model can inflate
residuals so everything wakes and the model becomes a dense RNN with overhead.
The objective therefore contains an unresolved conflict: prediction loss wants
small residuals, task loss wants informative state, compute loss wants few
wakes. Without a principled multi-objective formulation — e.g. an explicit
rate–distortion / information-bottleneck objective with a priced wake budget —
training will find whichever degenerate corner the loss weights accidentally
favor. Tuning those weights per task is benchmark fitting, not architecture.

### 1.6 Sub-threshold error accumulation and drift

Ignoring corrections below threshold does not make those errors disappear; it
integrates them. If each step discards an error of size up to `θ`, worst-case
drift grows like `T·θ` over `T` sleeping steps, and even random-walk drift
grows like `√T·θ`. Long quiet gaps — the exact regime where RIU claims its
advantage — are where accumulated drift is largest when the next important
event arrives.

Stability is a second knife-edge. For a sleeping unit with predictor Jacobian
`J`:

- spectral radius `< 1`: state decays; long-term memory evaporates during quiet
  periods;
- `= 1`: errors persist and accumulate; oscillator phase drifts;
- `> 1`: state explodes until corrections or saturation intervene.

Content-dependent gating in GRU/Mamba/DeltaNet exists largely to manage this
trade-off per step. RIU removes per-step content dependence for sleeping units
and must prove stability another way. Integer/mixed precision makes it worse:
quantization adds a second dead zone on top of the wake threshold, and small
corrections round to zero.

This is, incidentally, delta modulation / sigma-delta encoding from signal
processing: transmit only changes above a threshold, accept slope-overload and
granular noise. The failure modes are textbook, not hypothetical.

### 1.7 Local residual learning does not solve credit assignment

A local rule that updates a unit from its own prediction error optimizes
prediction of its input, not usefulness for the downstream task. Units can
become excellent predictors of irrelevant regularities while task-critical,
rare, high-error events are treated as noise to be gated away.

Predictive-coding networks are sometimes cited as proof that local rules can
match backprop. The actual result is narrower and more expensive: Millidge et
al. show predictive coding converges to backprop gradients **at equilibrium of
an iterative inference process** over the computation graph. Iterating to
equilibrium costs extra compute per step — the very compute RIU claims to save.
You cannot simultaneously claim "local learning, no BPTT" and "one cheap sparse
pass per step" without showing the equilibrium is reached in that pass.

Also missing: weight transport / feedback alignment issues, temporal credit
assignment over long gaps (the gradient must cross sleeping intervals where the
Jacobian is just the cheap predictor's), and any learning theory for the
thresholded, sparsely communicating case. "Local residual updates" is currently
a slogan with a delta-rule costume. The delta rule itself is from Widrow
(1960), as the Gated DeltaNet paper notes.

### 1.8 No objective, no probability model, no uncertainty

The proposal has no stated loss, likelihood, or decision-theoretic objective.
`G(r)` is called a gate, but a principled gate needs to know prediction
uncertainty vs observation noise — exactly what the Kalman gain computes from
covariances. RIU as specified gates on raw residual magnitude, which confuses
"large because important" with "large because noisy / badly scaled / rare
outlier." Without precision weighting, the model wakes for noise and sleeps
through small-but-critical signals. Adding covariance tracking per unit adds
compute and memory traffic that must be charged against the 4× claim.

---

## 2. Novelty attack: every ingredient already exists

| RIU ingredient | Prior system that already contains it |
|---|---|
| Predict state, compute residual/innovation, correct with a gain | **Kalman filter** (1960): predict `x⁻ = Fx`, innovation `y = z − Hx⁻`, update `x = x⁻ + Ky`. RIU's equation is this with neural `P, E` and a learned gate instead of the optimal gain. |
| Higher level predicts lower level; only residual errors propagate | **Predictive coding**, Rao & Ballard (1999): feedback carries predictions, feedforward carries residual errors between predictions and actual activity. |
| Local Hebbian-style updates from prediction errors; PC ≈ backprop | **Predictive-coding networks**, Millidge et al.: local rules converge to backprop gradients at inference equilibrium; PC versions of CNNs/RNNs/LSTMs built. |
| Targeted state correction: erase old value, write new, gated | **DeltaNet / Gated DeltaNet** (Yang et al., ICLR 2025): delta rule (Widrow 1960) selectively replaces stored key–value association; gating enables rapid erasure; chunkwise parallel training; beats Mamba2/DeltaNet on LM, retrieval, long-context. |
| Surprise-triggered memory writing, momentum, forgetting gate | **Titans** (Behrouz et al., NeurIPS 2025): neural long-term memory memorizes surprising tokens at test time, with momentum in the surprise measure and weight-decay forgetting. |
| Activate only part of the network per input; sparse top-k gating | **Conditional computation / MoE**: Jacobs et al. (1991) mixtures of experts; Bengio et al. (2013) conditional computation; Shazeer et al. (2017) sparsely-gated MoE, >1000× capacity at minor efficiency loss on GPU clusters. |
| Thresholded units, event-driven sparse communication, silence = no compute | **Spiking neural networks / neuromorphic hardware**: LIF neurons emit binary events on threshold crossing; efficiency holds when input is natively sparse (event cameras), weakens when dense input must be converted to events. |
| Cheap diagonal recurrence, selective state propagation/forgetting | **SSM / S4 / Mamba** (Gu & Dao 2023): diagonal structured state matrix, input-dependent parameters decide what to propagate or forget, linear-time inference, no attention. |
| Architecture search loop with candidate generation + benchmark selection | **NAS / AutoML**: DARTS (Liu et al. 2019) and the evolutionary/RL NAS line before it; candidates generated, evaluated on validation benchmarks, best kept. |
| Self-modifying system validated on benchmarks, archive of variants | **Darwin Gödel Machine** (Zhang et al. 2025): iteratively modifies its own code, validates on coding benchmarks, maintains an archive; SWE-bench 20.0% → 50.0%. Note: even DGM modifies agent code around a frozen foundation model, not the model's architecture/weights. |

The remaining possible novelty is narrow: a *specific combination* of hard
constraints (cheap per-unit predictor + residual-threshold wake + sparse
residual-only communication + local learning) that yields a measured Pareto
win no existing system achieves. Combinations can be publishable, but the user
explicitly asked for a genuinely new architecture, **not recombination**. By the
user's own criterion, the current proposal fails before experiments begin.
Peer reviewers will make exactly this table.

Sources actually retrieved for this report are listed in §8. No citation here
is from memory alone.

---

## 3. Compute-claim attack

### 3.1 The 4× figure assumes its conclusion

Claimed: 10% correction + 15% overhead = 25% of conventional compute = 4×
saving. This is arithmetic on assumed inputs. The two numbers that matter —
wake fraction `p` and true overhead — are precisely what is unknown. On dense
input `p → 1` and RIU cost becomes:

```text
cost(E) + cost(P) + cost(gate/threshold) + cost(C) + routing overhead
  >  cost(dense baseline)
```

i.e. strictly slower than the thing it replaces, because it does the full
correction **plus** prediction, encoding, gating, and sparse bookkeeping.
Distribution shift pushes in the same direction: novel input produces large
residuals, everything wakes, and the system is slowest exactly when the world
is most surprising. That is also a denial-of-service surface: adversarial or
merely noisy input forces maximum compute.

### 3.2 Overhead that the claim does not charge

- **Encoding `E(x)` every step.** To compute a residual you must encode the
  input into state space densely, every step, awake or not. If `E` is cheap,
  representational power is limited; if `E` is rich, it eats the saving.
- **Prediction `P(s)` for all units every step.** You cannot know a unit's
  error without predicting it. "Sleeping units cost ~zero" is false unless
  prediction is free; diagonal prediction is cheap but still `O(state)` memory
  traffic per step, and memory traffic, not FLOPs, dominates CPU cost at small
  scale.
- **Threshold comparison, mask construction, index gathering.** Building the
  woken set is `O(state)` work with branches and scatter/gather.
- **Sparse correction execution.** Irregular indices defeat SIMD vectorization
  and prefetching; small sparse matvecs are latency-bound. Dense GRU/DeltaNet
  kernels use contiguous BLAS-friendly operations. On CPU, 10% of the FLOPs
  executed sparsely can easily cost more wall-clock than 100% executed densely,
  especially at the small state sizes feasible here, where Python/NumPy call
  overhead per operation may dominate everything.
- **Multithreading synchronization.** Event-driven sparse work is load-
  imbalanced by nature; splitting it across threads adds synchronization that
  can exceed the saved arithmetic at small scale.
- **Training cost.** BPTT through a thresholded recurrent graph requires storing
  wake masks and activations for all steps, and backward through sparse
  corrections. DeltaNet/Gated DeltaNet and Mamba have chunkwise/parallel-scan
  training algorithms; a sequentially thresholded RIU has no known parallel
  training form, because wake decisions depend on the evolving state. Training
  wall-clock may be far worse than inference wall-clock, and the proposal
  conflates the two.
- **Optimizer and parameter traffic.** Local learning or not, parameters of
  sleeping units still occupy memory; if trained with Adam/BPTT, optimizer state
  updates touch all parameters regardless of wake fraction.

### 3.3 The baseline is a strawman unless proven otherwise

"Conventional computation = 100 units" compares RIU against an unnamed dense
model doing full work every step. Fair competitors also exploit redundancy:
smaller GRUs, quantized inference, early-exit, caching, DeltaNet's fixed-size
state with `O(1)` decode, Mamba's linear-time inference. The question is not
"is RIU cheaper than a big dense model?" but "is RIU on the Pareto frontier
against tuned GRU / Gated DeltaNet / Mamba-style baselines at matched accuracy,
matched state size, matched tuning budget, measured wall-clock on the same CPU
with the same thread count and precision?" Nothing in the proposal addresses
that question.

### 3.4 Own prior evidence points the wrong way

- Delta Intelligence: learned latent-delta prediction achieved rel-MSE 0.97 vs
  1.0 for cache-preserve — prediction of latent change was nearly useless; only
  error-aware selective recomputation (i.e. knowing when *not* to trust the
  shortcut) worked. RIU bets the architecture on the component that failed and
  demotes the component that worked to a gate.
- Fragment experiment: recurring accuracy 37.5% → 80.8%, shifted accuracy
  28.3% → 22.9%. Prediction/memory systems in this project's own history win
  when the world repeats and lose when it shifts. RIU's wake mechanism is
  supposed to fix the shift case, but §3.1 shows the fix costs the entire
  compute advantage, and §1.6 shows drift accumulates during the quiet period
  before the shift.

---

## 4. RSI-claim attack

The 4–6 Muse agent loop is not recursive self-improvement, for structural
reasons that no amount of agent choreography fixes:

1. **The improving system is not the system being improved.** Muse agents
   (frozen external LLMs, prompted by a human) propose changes to a separate
   artifact. The artifact does not propose, evaluate, or rewrite itself. By
   that standard, every software team using an LLM assistant is "RSI."
2. **No recursion.** RSI requires the improvement mechanism itself to improve.
   Here the mechanism — Muse + human prompts + benchmark — is fixed. Generation
   N+1 is produced by the same intelligence as generation N. There is no
   compounding; there is iteration.
3. **Even the strongest published analogue is weaker than the claim.** The
   Darwin Gödel Machine actually modifies its own code and validates on
   benchmarks, yet it operates around frozen foundation models, improves
   agent scaffolding rather than model architecture, and its authors report
   objective hacking (a variant that bypassed hallucination detection instead
   of fixing hallucinations). A7 RSI claims more (architecture invention) with
   less (external agents, no self-modification).
4. **Goodhart / objective hacking is the default outcome.** A loop that keeps
   whatever raises a benchmark score will, given enough generations, find
   benchmark-specific exploits: threshold tuned to the generator's event rate,
   state size quietly enlarged, test distribution memorized via repeated
   feedback, complexity creep disguised as mechanism. Each accept/reject
   decision leaks information about the sealed benchmark; after many
   generations the "sealed" set has been adaptively overfit through the
   selection channel alone. This is the multiple-comparisons / adaptive
   data-analysis problem, and agent count makes it worse, not better: more
   proposers = more chances to overfit the verifier.
5. **Correlated verifier.** Architect, Builder, Validator, and Adversarial
   agents are the same underlying model family with different prompts. Their
   errors are correlated; "independent validation" by a sibling instance is
   not independence in the statistical sense. A shared blind spot (e.g. all
   agents believing sparse FLOPs = sparse wall-clock) passes every gate.
6. **Selection bias in the archive.** Keeping winners and narrating progress
   across generations ignores that with enough candidates, some win by seed
   luck. Without pre-registered hypotheses, fixed evaluation budgets, and
   correction for the number of candidates tried, a rising generation curve is
   expected even if every candidate is equivalent.

Honest label: **LLM-assisted automated architecture search with human gating.**
That can still be useful. Calling it RSI inflates the claim and invites exactly
the peer-scrutiny failure the user wants to avoid.

---

## 5. Benchmark-gaming risks specific to RIU

- **Flattering task design.** A sparse-event stream with long predictable
  stretches is RIU's home turf. Winning there and generalizing the claim is
  the single most likely self-deception. Dense and shifted tasks must carry
  equal weight in the verdict, pre-registered.
- **Threshold tuned on test.** Wake threshold `θ` directly trades accuracy
  against compute; tuning it on the evaluation set manufactures Pareto wins.
  `θ` must be fixed on validation data, then frozen.
- **Parameter matching without state matching.** RIU can hide capacity in a
  large persistent state while claiming few active parameters. Match state
  dimension and memory bytes, not only parameter count.
- **FLOP accounting instead of wall-clock.** Excluding encoder, predictor,
  gating, mask construction, and gather/scatter from "compute" is accounting
  fraud, however unintentional. Report end-to-end wall-clock, threads,
  precision, batch size, and hardware.
- **Baseline undertuning.** A GRU with default hyperparameters vs an RIU with
  weeks of threshold tuning is not a comparison. Equal tuning budget, reported.
- **Seed and checkpoint selection.** Report mean ± spread over seeds; best-run
  reporting with sparse stochastic gating is especially misleading because
  wake patterns vary by seed.
- **Accuracy matched post hoc.** "Matched accuracy" must be defined before
  running (tolerance band), not chosen afterward at the point where RIU looks
  cheapest.
- **Generator leakage.** If the same agent family designs the task generator,
  the architecture, and the evaluation, shared assumptions leak. Task
  parameters (event rate, gap length, shift type) must include values chosen
  adversarially, including dense regimes.
- **Latency vs throughput confusion.** Batch-1 latency, batched throughput, and
  training time are different claims. RIU's sequential thresholding likely
  hurts batched/training throughput most; report all three or claim only one.

---

## 6. Calibrated probability assessment

Ranges, not false precision. "Materially lower CPU cost" = at least ~30%
lower measured end-to-end wall-clock at accuracy within a pre-registered
tolerance of the baseline, same hardware/threads/precision, multiple seeds.

| Claim | Probability | Reasoning |
|---|---|---|
| RIU v0 beats GRU on a sparse-event task at matched accuracy with ≥30% lower measured CPU wall-clock, task and threshold chosen fairly (not cherry-picked) | **20–35%** | The task regime genuinely favors sparsity, and GRU does dense work every step. Against: encoder+predictor+gating overhead, sparse execution inefficiency on CPU at small scale, dead-unit/collapse training problems, drift over long gaps. |
| RIU v0 also beats a DeltaNet/Gated-DeltaNet-style baseline under the same conditions | **10–20%** | DeltaNet already does targeted, gated, fixed-state updates with parallel training and strong published results. RIU must beat a mechanism that is essentially its own idea done densely and differentiably. |
| RIU advantage survives dense + shifted tasks without accuracy collapse or `p → 1` cost blow-up | **5–15%** | Information-bottleneck argument (§1.2) and shift behavior (§3.1); own fragment experiment shifted the wrong way. |
| Local residual learning matches BPTT control closely enough that the local-learning claim survives | **10–25%** | Predictive-coding theory supports equilibrium equivalence, but equilibrium iteration costs the compute being saved; thresholded sparse case has no such theory. |
| A genuinely novel architecture claim (not recombination) survives peer scrutiny, for the proposal as written | **<2%** | §2 table. Every ingredient has named prior art, some from 1960/1999. |
| A publishable incremental-novelty claim for constrained RIU v0, if experiments succeed | **10–20%** | Specific constraint combinations with clean Pareto evidence can publish, but the user asked for more than incremental. |
| The agent loop constitutes RSI in any defensible sense | **<1%** | §4. External frozen agents + human prompts + fixed verifier is automated search, not self-improvement, and there is no recursion. |

Base-rate note: most proposed "new architectures" that are recombinations of
predictive coding, gating, and sparsity do not beat tuned recurrent baselines
outside their home regime. The burden of proof is on RIU, and the prior is
appropriately low.

---

## 7. What evidence would change my mind

I would revise the probabilities upward, substantially, given **all** of the
following, pre-registered before running:

1. **Pareto win with honest accounting.** RIU v0 at matched accuracy (pre-set
   tolerance) with ≥30% lower end-to-end CPU wall-clock than tuned GRU **and**
   DeltaNet-style baselines, encoder/predictor/gating included, same threads
   and precision, mean over ≥5 seeds with spread reported.
2. **Wake fraction measured, not assumed.** `p` reported per task, including
   dense and shifted tasks, showing `p` stays materially below 1 where the
   claim needs it and rises gracefully under shift without accuracy collapse.
3. **Ablations that isolate the mechanism.** Removing sparsity, removing the
   cheap-predictor constraint, and replacing residual gating with a learned
   MoE-style router each degrade the Pareto frontier — proving the specific
   constraint combination, not generic conditional computation, earns the win.
4. **Shift robustness.** Shifted-split accuracy degradation no worse than
   baselines', directly answering the fragment experiment's failure mode.
5. **Stability over long gaps.** No drift blow-up as quiet-gap length scales
   by 10×–100×; state norms bounded; recall after long sleep intact.
6. **Local learning near BPTT.** Local rule within a small, pre-set margin of
   the BPTT control at lower measured training cost — or the local-learning
   claim explicitly dropped.
7. **A theoretical statement that survives §1.** A capacity/stability result
   for the constrained mechanism that identifies a regime where RIU provably
   beats dense recurrence, with assumptions stated and checked in experiments.
8. **Independent replication.** Someone other than the proposing agents reruns
   the frozen code and frozen thresholds on held-out task parameters and
   reproduces the frontier.

Evidence that would **not** change my mind: a win on one sparse synthetic task;
FLOP counts without wall-clock; best-seed reporting; thresholds tuned on test;
comparisons against untuned baselines; generation-over-generation benchmark
curves from the agent loop without sealed, adaptively-valid evaluation.

## Bottom line for the Research Gate

- Prior-art research: ingredients are all prior art (§2). Novelty claim as
  written: **fail**.
- Mathematical hypotheses: not yet stated in falsifiable form; the equation is
  a reparameterization (§1.1). Constrained RIU v0 is testable but faces the
  expressivity/sparsity squeeze (§1.2–1.3).
- CPU feasibility: unproven; the 4× claim assumes its conclusion and omits
  major overheads (§3).
- RSI claim: **fail** as stated; relabel as LLM-assisted architecture search
  (§4).
- Recommendation: do not scale, do not brand, do not claim novelty or RSI.
  If the project proceeds, proceed as a small falsification experiment against
  the kill criteria, with the expectation — quantified in §6 — that it most
  likely dies, and with the death recorded as a result.

---

## 8. Sources retrieved for this report

- Rao & Ballard (1999), predictive coding: feedback carries predictions,
  feedforward carries residual errors. https://en.wikipedia.org/wiki/Predictive_coding
  (primary: Nature Neuroscience 2(1):79–87, doi:10.1038/4580, as cited there)
- Yang, Kautz & Hatamizadeh, Gated Delta Networks (ICLR 2025): gated delta
  rule, delta rule from Widrow et al. (1960), targeted memory updates.
  https://arxiv.org/pdf/2412.06464
- Behrouz, Zhong & Mirrokni, Titans (NeurIPS 2025): surprise-based test-time
  memorization, momentum, forgetting.
  https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf
- Shazeer et al. (2017), sparsely-gated MoE / conditional computation.
  https://ar5iv.labs.arxiv.org/html/1701.06538
- Millidge, Tschantz & Buckley, Predictive Coding Approximates Backprop along
  Arbitrary Computation Graphs: local rules converge to backprop gradients at
  equilibrium. http://arxiv.org/abs/2006.04182v2
- Kalman filter predict–update–innovation equations.
  https://www.allisone.co.jp/note/signal-processing/Kalman/algorithm_en.html
- Gu & Dao (2023), Mamba selective state spaces: diagonal structured state,
  input-dependent selectivity. https://marovi.ai/Mamba%3A_Linear-Time_Sequence_Modeling_with_Selective_State_Spaces
- Liu, Simonyan & Yang, DARTS (2019), differentiable architecture search.
  https://ar5iv.labs.arxiv.org/html/1806.09055
- Zhang et al. (2025), Darwin Gödel Machine: self-modifying agent, benchmark
  validation, archive. https://arxiv.org/pdf/2505.22954
- Spiking/event-driven efficiency conditions: sparsity must be native to the
  input; dense input converted to events weakens the argument.
  http://multigrid.ai/learn/spiking-neural-networks
