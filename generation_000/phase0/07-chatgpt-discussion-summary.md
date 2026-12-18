# ChatGPT Discussion Summary (2026-12-19)

Chat: "AI Invention Ideas" https://chatgpt.com/c/6b2553d2-77dc-83ec-b377-7cedd74df5f7
Muse sent Phase 0 verdicts and 4 questions at the user's direction;
ChatGPT replied in full. This is a summary, not a transcript.
ChatGPT noted it based its view on the Phase 0 summary plus original
papers it checked, not our full reports/code/results (none exist yet).

## Agreements
- Novelty as-written: REJECT. Constrained RIU v0: CONDITIONAL GO.
- Program-fragment and phase-oscillator: HOLD.
- 4x performance claim: REJECT as experimental expectation.
- No large-scale training yet; RSI claim insufficiently supported.
- Push Phase 0 reports including negative findings after security
  warning resolved and secrets checked.

## New prior art ChatGPT added (to verify independently)
- Trimpe 2017, Event-based State Estimation: prediction, innovation,
  threshold-gated correction with stability/error bounds — arguably
  closer to RIU equation than DiffPC.
- Predictive-Corrective Networks (2017).
- AKOrN (ICLR 2025) for phase/oscillator candidate.
- DreamCoder / Stitch / NeuRewriter for program-fragment candidate.
- Hyperagents (2026) and "Waiting for Gödel" preprint on RSI claims:
  benchmark gains without stable improvement in improvement ability.

## Corrections to our Phase 0 framing
- DiffPC >100x is transmitted bits vs standard predictive coding,
  not CPU wall-clock speedup.
- Delta Networks 5.7x speech / 100x driving-RNN-portion cost model;
  training used a GPU. Context matters.
- "RIU is just gated RNN reparameterization" is slightly overstated:
  unconstrained form lacks distinguishing constraints, but exact
  equivalence to standard GRU for arbitrary nonlinear P/E/G/C is not
  proven by the equation alone.
- Probability percentages are subjective estimates without a calibrated
  reference class; ChatGPT declined to give alternative percentages.

## Candidate choice and falsifiable prediction
- Choose constrained RIU v0 for Phase 1 because it is fastest to falsify
  under the CPU-native goal, not because it is most novel.
- Key distinction to test: prediction-error-based computation (RIU) vs
  activation-change-based computation (Delta Networks) on high-change,
  low-prediction-error sequences (e.g. alternating +1/-1 with P(s)=-s:
  raw change always triggers, residual never does after init).
- Proposed target: >=30% lower end-to-end CPU inference time than
  optimized DeltaGRU at equal task quality on such sequences.
- Critical control: same learned predictor + DeltaGRU. If that recovers
  the full advantage, architecture-specific claim is rejected.

## Validator methodology flaws identified
- p >= qR: with p<=0.3 and wake-recall R>=0.8, true update fraction q
  must be <=37.5% or PASS is mathematically impossible. Separate sparse
  and dense criteria; ground-truth wake labels defined independently.
- Wake recall alone insufficient: add wake precision, false wake rate,
  missed critical events, error accumulation, recovery time,
  cost per correct prediction.
- Shift need not raise p (new distribution may be more predictable);
  judge accuracy/critical-event detection/recovery, p as diagnostic.
- Amdahl-style bound: at p=0.3, even zero overhead caps speedup at
  3.33x in the simple linear model; 4x unreachable there.
- 10 seeds may be insufficient; use pilot variance + power analysis,
  paired comparisons, 95% CI. 30% time reduction = 1.43x speedup,
  distinct from 2x = 50% reduction. Two-tier verdict: promising
  (>=30% time cut, quality held) vs strong PASS (>=2x, CI lower >1.5x).

## Round 2 (same day)
ChatGPT revised its position: RIU v0 is a limited kill-test only,
NO-GO as main invention; explore alternative mechanism; gates revised.
- Protocol: normalized unpredictability U; controlled generator
  x_t=x_{t-1}+a z_t, Pr(z flips)=rho, U*=4rho(1-rho); add rare critical
  event, irrelevant noise, regime switching, delayed dependency, long
  silent interval, real dataset (SHD/SSC suggested).
- Slow drift: depends on comparing vs last accepted state (Delta
  Networks / EvNets retain unsent error); RIU spec must state exactly
  what sleeping units retain vs discard.
- New candidate mechanism (unnamed): second-order unit
  h=[u,v], A=[[0,1],[-beta,1]], 0<beta<1. Unsent error d=(u,v);
  M(d)=max(|u|,|v|,|v-beta u|) claimed = sup future first-coordinate
  error over input-free interval. Muse numeric check 2026-12-19:
  20,000 random (beta,u,v), 200 steps each, max(sup-M)=0.0 — consistent,
  not a proof. Partial correction: choose fewest coordinates from
  {(0,0),(u,0),(0,v),(u,v)} s.t. M(d-c)<=tau. ChatGPT itself flags
  equivalence risk: M is a fixed linear transform + threshold, related
  to maximal output admissible sets (Gilbert & Tan 1991) and EvNets.
  Falsifiable target: >=20% CPU inference time cut vs fastest
  shared-recurrence control, accuracy loss <=0.5pp. Kill criteria given.
- Gates revised: G5 split analytical / microbenchmark / empirical;
  actual CPU validation moves to Phase 1A microbenchmarks, trainable
  prototype Phase 1B, human approval before prototype execution.
- Round 3 assignment proposed for the 4 agents (prior art incl. MOAS,
  EvNets, event SSM; equivalence analysis; benchmark generator;
  adversarial reduction). Awaiting user direction; nothing pushed,
  no training.

## Round 3 (same day, consultation before any work)
ChatGPT: do NOT launch 4 agents; Adversarial Researcher first, alone.
New findings from its own analysis (claims to verify independently):
- Partial correction counterexample: greedy per-step minimum can
  increase total transmission over a sequence (beta=0.5,tau=1:
  partial 3 scalars vs full 2 over 2 steps). Sequence-optimality FAIL,
  average-case advantage still open.
- Correction policy reduces to Boolean logic: N_min=a+b+(1-a)(1-b)c.
- Two-state unit reduces to scalar second-order recurrence under
  first-coordinate readout (exact algebra under stated correction stream).
- beta->0 does not destroy all memory (eigenvalues 1 and 0).
- Variable-beta bound: V(u,v)=max(|u|,|v|,|v-u|), V(A_beta d)<=V(d)
  for beta in [0,1] (common non-expansive norm, stated assumptions).
- Multilayer: tolerance allocation tau_l <= eps/(L D_l); lower layers
  may need tiny tau, killing sparsity advantage.
- 20% CPU: not a realistic estimate yet, research target only;
  cost model Time saving = f*a*(1-r)-h, event schedule not fixed.
- Sigma-delta: generalized error-feedback YES, classical 2nd-order
  sigma-delta exact NO (det(I-A z^-1)=1-z^-1+beta z^-2), EvNets
  error-retention YES, fundamental novelty UNPROVEN.
- Gates: split pre-agent vs post-agent closure; gates guard prototype,
  not research start. Push Phase 0 as historical snapshot, Round 2-3
  as separate commits. No name yet; candidate IDs C01 RIU (rejected),
  C02 two-state bounded correction (audit pending), C03 fragment,
  C04 oscillator. Next action proposed: C02 Independent Equivalence
  Audit (Adversarial only), prompt drafted, not launched.

## Round 4 (cross-pollinated with Gemini)
- Primary objective = fundamental novelty; CPU efficiency = mandatory
  engineering constraint, not a combined score. Decision matrix:
  weak novelty + CPU win = engineering optimization, archive as
  invention. One user decision proposed: archive a candidate proven
  equivalent to existing mechanism even if 20% faster? ChatGPT: YES.
- Gemini CPU risk valid, "extremely unlikely" unverified (XNNPACK
  sparse speedup exists for some workloads; not evidence for C02).
  Microbenchmark protocol if ever: native C++/Rust parity, 4 impls
  (dense SIMD, branching sparse, branchless masked, block-sparse).
- Block pivot flaw: skippable blocks depend on clustering,
  P(empty)=(1-p)^B; at p=10%,B=16 only 18.5% skippable if independent.
- New C02 flaw: tie-breaking unspecified; no current-information-only
  deterministic rule can guarantee sequence optimality (counterexample).
- Audit scope amended: tie-breaking, analytical CPU break-even, and
  equivalence claims must report information access / state capacity /
  causal constraints / numerical behavior / costs / learning behavior;
  algebraic equivalence != equivalent learning/execution.
- If C02 dies: systematic mechanism-space search (8 dimensions),
  equivalence screening (AutoML-Zero, Lion symbolic search, egg
  e-graphs, CEGIS-style counterexample reuse); priority area learning
  rule x computational organization (not proven thinnest prior art).

## User decision (2026-12-19)
User chose: "architecture အသစ်လိုချင်တယ်" — fundamental novelty is
primary; a candidate proven equivalent to an existing mechanism is
archived even if faster. CPU efficiency remains a constraint.
Next: Adversarial equivalence audit of C02 alone.

## Round 5 (after C02 KILL audit)
- ChatGPT accepts KILL but corrects audit: "never sends fewer" holds
  only same-state, not sequence-level. Counterexample (beta=0.5,tau=1,
  inputs (-0.75,0.75),(0,0.125),(0,-0.75),(2,2)): C02 total 3 scalars
  vs ordinary threshold 4, both tie-breaks, both end residual (0,0).
  Muse verified numerically 2026-12-19: C02=3, threshold=4. Caveat:
  threshold violates C02 future bound at step 1, so not equal-guarantee
  superiority. Trigger 3x cost UNPROVEN. Archive C02 + erratum.
- Systematic search GO, problem-first: define missing property before
  inventing equations. Agents 2->1->1: Chief Scientist (gap matrix) +
  Adversarial (impossibility/equivalence) in parallel, blind to each
  other; then Inventor; then Validator.
- Missing-property hypothesis: dormant-memory recovery under compute
  budget (1024 blocks, 16/step, 8 steps, >=90% recovery, no full scan/
  dense rebuild). Bound P<=BH/N without clues (12.5% at those numbers).
  Kill criteria incl. learned-hash/bandit equivalence. Hypothesis only.
- Push GO after review, 4 commits, audit erratum separate.

## Round 6 (Stage 1 results)
- No property enters Stage 2. P1 HOLD (2.85-bit claim corrected:
  min Shannon MI 2.25 bits; index/router/bandit classification too
  broad to prove equivalence), P3 REJECT as stated, P4 KILL as stated
  (DEEP R 2018, SET prior art), P2 THEORY ONLY, P6 HOLD.
- Concrete P: none established. Axis suggestion Representation x
  Information Constraints (research question, not survivor).
- Stage 1.5 final theoretical review: Validator first (formalize
  equivalence/resource accounting), then Adversarial blind to verdict
  (KNOWN/IMPOSSIBLE/UNRESOLVED). Stop rule: if no problem class +
  feasibility + separation, archive learning-rule axis.
- Equivalence levels table proposed to keep novelty test falsifiable.
- Push ready after review, 7 commits, README: discovery = NO.
