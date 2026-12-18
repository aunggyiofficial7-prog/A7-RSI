# Stage 1.5 — Independent Validator Formalization
Date: 2026-12-19. Role: Agent 05, Theoretical Feasibility Review (first of two sequential agents).
Standard (user): fundamental novelty primary; recombination does not count; a candidate proven equivalent to an existing mechanism is archived even if faster. CPU-native, $0, no pretrained models. No architecture invented here; no implementation, training, or push.

Purpose: make the novelty test itself falsifiable. If every memory selection is "routing", every local update "Hebbian", and every improvement signal "gradient estimation", no mechanism could ever pass and the test is vacuous. Conversely, failure to find prior art is not novelty. This report defines equivalence levels operationally, resource accounting rules, examines the P2 composition problem and the Representation x Information Constraints axis, and ends with a clean problem statement (Section 6) that the Adversarial agent receives without my conclusions.

Labels: [Proven] = mathematical deduction or published theorem under stated assumptions. [Published] = empirical/theoretical result in cited primary source. [Hypothesis] = unproven.

---

## 1. Mechanism equivalence: operational levels

A mechanism is specified as a tuple M = (state space S, input alphabet, transition/update rule, readout, resource profile). Two mechanisms M1 (candidate), M2 (prior art) are compared only after both are written in this form with all state, including metadata, indices, eligibility traces, and stored activations, made explicit. A comparison that leaves state implicit is invalid.

### Level E0 — Exact algebraic equivalence [KILL]
There exists a bijection between state spaces and identical transition/readout functions after substitution, for all inputs and all steps, in exact arithmetic.
Test: exhibit the substitution and prove equality of the composed functions, or produce a counterexample input sequence where outputs differ. C02 vs error-feedback and C02 vs MOAS were E0.
Falsifier for a KILL claim: one concrete input sequence, same initial state, where observable outputs or transmitted symbols differ beyond declared tolerance.

### Level E1 — Invertible reparameterization [KILL]
State/parameter spaces related by an invertible map (linear or nonlinear) that is computable within the resource budget, conjugating one dynamics to the other: f2 = phi o f1 o phi^-1, readout preserved.
Test: exhibit phi, phi^-1, and their cost. If phi requires materially greater resources (Section 3 thresholds), demote to E5.
Note: companion-form second-order unit vs scalar AR(2) under first-coordinate readout is E1/E0 for observable dynamics; sparsity/cost/learning equivalence does not automatically follow and must be checked separately at E4/E5.

### Level E2 — Renamed variables / same mechanism, new vocabulary [KILL]
E0 or E1 holds after only renaming symbols and/or regrouping terms. Test: mechanical symbol substitution yields the prior equations. Vocabulary ("surprise", "wake", "residual intelligence") carries zero evidential weight.

### Level E3 — Recombination of published components [KILL under user standard]
Every component (unit, update, communication, learning rule) is individually published, and the composition introduces no new mathematical property: i.e., every claimed property of the whole is a logical consequence of component properties plus interface compatibility, with no interaction term that is itself unproven in prior work.
Operational test, two parts, both required for KILL:
(a) Component mapping: each component mapped to a cited prior mechanism at E0-E2 or E4.
(b) Property inheritance: for each claimed property P of the candidate, show P follows from component guarantees. If the candidate claims a property that is NOT inherited — e.g. a bound, invariant, or separation that no component has and that does not follow trivially — E3 fails and the claim moves to E5/investigate. The burden then shifts: candidate must state P precisely and prove or falsify it; absence of P in prior work must be shown by reduction failure, not by search failure.

### Level E4 — Cost-preserving algorithmic reduction [KILL]
Prior mechanism M2 simulates candidate M1 (same input-output behavior up to declared tolerance, same learning behavior class) with resource profile componentwise <= candidate's, up to constant factors pre-declared in Section 3 (state bits, communication bits/step, memory traffic, latency, precision). Reduction must be constructive: give the simulating algorithm.
Test: exhibit simulation + resource ledger (Section 3). Any hidden dense scan, index rebuild, or precision increase in the simulation voids E4 unless charged in the ledger and still <= budget.

### Level E5 — Simulation requiring materially greater resources [INVESTIGATE, not KILL]
M2 can simulate M1 only with resource blow-up exceeding Section 3 thresholds (e.g. exponential precision, polynomially larger state with larger exponent, extra communication rounds changing latency class, or sample complexity larger by a factor that grows with problem size).
This is the only level at which a candidate may claim a separation. The claim must be stated as: resource R, candidate cost c1(n), best known simulation cost c2(n), ratio growing / exceeding threshold, under identical task, tolerance, and information access. A constant-factor difference is engineering, not fundamental novelty, under the user standard.

### Level E6 — Same broad purpose / similar terminology [INSUFFICIENT for KILL]
"M1 selects memory, therefore it is routing"; "M1 updates locally, therefore Hebbian"; "M1 uses an improvement signal, therefore gradient estimation"; "M1 chooses actions, therefore bandit". These are category labels, not reductions. E6 evidence may motivate investigation but cannot kill. A KILL requires E0-E4 with explicit mapping.
Symmetrically, E6 difference ("ours is called X, theirs is called Y") is insufficient for novelty.

### Decision rule
KILL iff E0, E1, E2, E3(a)+(b), or E4 is constructively exhibited. INVESTIGATE iff only E5/E6 relations are known and candidate states a precise property P with a falsifiable separation form. ARCHIVE-BY-DEFAULT if candidate cannot state P precisely: unstateable novelty is not novelty.

---

## 2. Renaming vs reparameterization vs general simulation

Renaming (E2): symbol-level identity. No mathematical content.
Reparameterization (E1): conjugacy by invertible map within budget. Mathematical content exists (the map) but mechanism is the same; e.g. rotating coordinates, companion vs modal form, error state vs transmitted-value state when the transform is exact and cheap.
General simulation: M2 reproduces M1's behavior possibly with different state, extra steps, extra precision, or stochastic approximation. Simulation is a spectrum; only cost-preserving simulation (E4) kills. Costlier simulation (E5) is exactly where separations live.

### SGD universality does not by itself kill non-gradient candidates [Published]
Abbe, Kamath, Malach, Sandon & Srebro (NeurIPS 2021) show mini-batch SGD/GD can simulate any sample-based (PAC) learning algorithm when gradient precision rho is fine enough relative to batch/sample size (b*rho small), including with polynomially many bits of precision; when b*rho^2 is large, SGD power collapses to statistical-query (SQ) learning. Source: https://arxiv.org/abs/2108.04190v2
Consequence for equivalence accounting: "a gradient method can simulate it" is E5, not E4, unless the simulation's precision, batch size, state, and step count fit the candidate's budget. The simulation in that result encodes an arbitrary algorithm into a differentiable model and gradient precision; precision is a resource and must be charged (Section 3). Conversely, a candidate claiming to beat gradient methods must specify the precision/batch regime; at unlimited precision the claim is false by this theorem [Proven under its assumptions].
Operational rule: any simulation-based KILL must report (precision bits per scalar, batch/sample count, state bits, steps, communication bits) for both sides. Missing any entry => verdict downgraded to UNRESOLVED, not KILL.

---

## 3. Resource accounting rules

All comparisons use a ledger with these entries; no entry may be omitted, zero entries must be justified.

1. State bits: total persistent bits, including parameters, optimizer state, eligibility traces, indices, routing tables, metadata, stored activations, error accumulators. State augmentation (adding coordinates to make a reduction work, e.g. doubling dimension) is charged at full bit cost; augmentation that grows with horizon/depth must be stated as a function of n, not a constant.
2. Precision: bits per scalar for state, parameters, messages, gradients. Exact-real arithmetic claims must be re-stated at declared finite precision; a bound that needs precision growing with n is a different claim. Default reference: FP32 state/parameters unless candidate declares otherwise; deviations charged.
3. Communication: bits per step across module/unit boundaries, including indices/addresses (a transmitted scalar costs value bits + index bits; "1 scalar" is not 1 bit and not free), plus number of communication rounds (latency class).
4. Memory traffic: bytes read+written per step at each level assumed (register/cache/RAM stated), including scans to decide sparsity: deciding to sleep still costs the scan unless a sublinear decision procedure with its own ledger is exhibited [Proven counting argument, Stage 1B].
5. Latency / wall-clock class: sequential depth per step; parallel width assumed; CPU reference is single-thread unless declared. FLOP counts alone are not evidence.
6. Sample / step complexity: examples or environment steps to reach declared quality, including warmup, index building, topology search, and rebuilds under shift. Periodic rebuild cost amortized must include worst case under stated shift, not only average.
7. Information access: what each unit/module may observe (local input, global error, labels, task identity, future inputs). A mechanism using strictly more information is not equivalent; a mechanism using strictly less information and matching performance states a candidate separation.

Materially greater resources (E5 threshold), pre-declared: simulation cost exceeding candidate by (a) any super-constant factor growing with problem size n in state bits, communication bits/step, memory traffic/step, sequential depth, or sample complexity; or (b) precision bits growing with n where candidate uses O(1); or (c) constant factor > 4x in wall-clock-class ledger entries at equal quality — (c) alone yields engineering interest, not fundamental novelty, and must be labelled as such.
Equalization rule: before comparison, fix task, tolerance/quality target, information access, precision reference, and n-scaling regime. Comparisons across different quality targets or information access are invalid.

---

## 4. P2 composition problem

Question: is there a condition under which existing methods provably cannot succeed, yet a solution is theoretically plausible?

Existing coverage [Published]:
- Feedback alignment / DFA: random feedback trains many deep nets; fails or degrades on some deep convolutional settings; alignment dynamics characterized (align-then-memorise; conditioning of alignment matrices). Akrout et al., Deep Learning without Weight Transport (2019): weight-mirror / Kolen-Pollack mechanisms learn ImageNet almost as well as backprop. Source: https://arxiv.org/pdf/1904.05391v5
- Modular pairwise kernel learning (Duan, Yu & Principe, IEEE TNNLS 2020): provably optimal modular training for classification without between-module backprop, under its kernel/feature-map construction, using implicit pairwise labels for hidden modules. Source: https://arxiv.org/abs/2005.05541
- Local error signals, equilibrium propagation (converges to gradient in beta->0 limit under assumptions), target propagation, synthetic gradients: each either approximates gradient, needs auxiliary models/inversion, or has restricted proven scope (Stage 1B catalogue).

Analysis:
1. "Train a deep network without backpropagation" is solved well enough empirically and in special-case theory that it cannot be the property P. [Published]
2. A provable-failure condition for ALL existing methods simultaneously would require a lower bound against a class containing DFA, local losses, modular kernel methods, EP, target prop, and synthetic gradients. No such published lower bound is known to me; these methods have incomparable assumptions, so a single condition defeating all of them likely also defeats any local method (information-theoretic reasons: a module that cannot observe downstream-relevant information cannot preserve it — Section 5). [Hypothesis, based on absence in searched literature; not proof of absence.]
3. Narrower conditions do exist where specific families provably fail: e.g. scalar-modulator three-factor rules carry 0 bits of which-synapse information per step (counting argument, Stage 1B) [Proven under stated channel model]; DFA alignment conditioning can make learning arbitrarily slow in constructed deep linear cases [Published]; local objectives that discard task-relevant information cannot be repaired downstream (data-processing inequality) [Proven].
4. Plausible-solution side: Duan et al. show composition CAN be exact in a structured setting, so composition is not impossible in general. The open region is: composition guarantees when (i) downstream task unknown at local-training time, (ii) representation bounded in bits, (iii) no pairwise-label oracle, (iv) depth > 2 modules. Whether a mechanism beats existing methods there at equal ledger cost is UNRESOLVED, not established.

Validator conclusion on P2: no condition is currently known where all existing methods provably fail and a solution is plausibly feasible with a stated separation. P2 remains THEORY ONLY. The sharpest formalizable sub-question is the information-retention one in Section 5.

---

## 5. Representation x Information Constraints: formal research question

Setup. Input X drawn from a distribution family. A local module computes bounded representation Z = f(X) with |Z| <= B bits (B declared, scaling in problem size stated), without access to downstream task identity T. Later, task T is revealed from a task family T_family; a downstream learner sees only Z (plus declared side information, charged in ledger) and must achieve quality within epsilon of the best learner seeing X directly, for tasks in T_family, with sample/compute budgets declared.

Known boundaries:
- If T_family includes tasks requiring independent bits of X beyond B, impossible by counting / data-processing [Proven]. Example: X=(x,y) independent bits, B=1, T asks x or y exactly: no f succeeds on both.
- If tasks share structure (sufficient statistic of dimension <= B exists), retention is possible in principle; classical sufficient-statistics / information-bottleneck theory applies [Published theory]. Novelty cannot be claimed for rediscovering sufficiency.
- The interesting regime is intermediate: task family structured but not known in advance, B below full-information size, distribution shift between representation learning and downstream use.

Feasibility argument form (required of any candidate): exhibit f and downstream procedure, with ledger (Section 3), achieving epsilon-quality on a declared task family where the best existing method (named, cited) at equal ledger provably or demonstrably cannot — or prove a lower bound for existing method classes and an upper bound (construction) beating it.
Separation form (required): resource R from Section 3, candidate cost vs best-known cost as functions of n (input dimension, task family size, depth, horizon), ratio super-constant or precision-class difference, identical information access and quality target.
Falsifiers: exhibit existing method matching ledger+quality (E4), or prove impossibility for the declared regime (counting/data-processing/SQ-style bound), or show candidate's advantage vanishes when index/metadata/precision are charged.

Status: this is a research question with sharp impossibility edges and classical sufficiency interior. No survivor property P is established by stating it. [Hypothesis that a separation exists in the intermediate regime; no evidence yet.]

---

## 6. CLEAN PROBLEM STATEMENT FOR ADVERSARIAL AGENT
(Adversarial receives this section plus resource constraints; not Sections 1-5 conclusions. Equivalence levels and ledger rules in Sections 1-3 ARE part of the rules of engagement and are given to Adversarial as definitions, without Validator verdicts on P2/axis.)

### Problem
Determine, with evidence, whether there exists a precisely stateable property P and problem class such that:
(a) P is a mathematical property of a learning/computation mechanism, stated with task family, information access, quality target, and scaling regime;
(b) no existing mechanism family — including backprop/BPTT/RTRL and approximations, STE/surrogate gradients, Hebbian/Oja/STDP/three-factor rules, predictive coding, feedback alignment/DFA/sign-symmetry/weight mirrors, equilibrium propagation, target propagation, synthetic gradients, evolutionary/zeroth-order/forward-gradient, forward-only/local losses, delta-rule variants, modular kernel learning, learned hashing/indexing, routing/MoE, contextual bandits, associative/fast-weight memory — achieves P at equal resource ledger (Section 3), shown by reduction failure or lower bound, not by search failure;
(c) a construction achieving P is theoretically plausible: feasibility argument or partial construction with ledger, not merely absence of impossibility proof;
(d) P is falsifiable on CPU at $0 scale in principle (declared observable, kill criterion).

Candidate regimes to attack (not endorsed): P2 depth-scalable credit assignment / local-objective composition under unknown downstream task and bounded representation; Representation x Information Constraints intermediate regime (Section 5 setup); dormant-memory recovery clue-maintenance total-cost separation; approximate online credit tradeoff; non-gradient update separation. Adversarial may also propose that all regimes collapse.

### Rules
- Equivalence levels E0-E6 and ledger rules (Sections 1-3) apply. KILL requires constructive E0-E4. E6 category labels do not kill. Simulation claims must report precision/batch/state/steps/communication.
- Novelty standard: recombination without non-inherited property does not count; equivalent-but-faster is archived.
- CPU-native, $0, no pretrained models, no implementation/training in this stage.

### Verdict required (exactly one, with evidence)
KNOWN — existing mechanism achieves every precisely stateable P in these regimes at equal ledger, or each regime's P collapses to E0-E4.
IMPOSSIBLE — stated regimes are provably impossible for any mechanism under constraints (counting, data-processing, information, or complexity bounds), so no P exists there.
UNRESOLVED — evidence insufficient to decide; specify exactly what theorem, construction, or measurement would decide it. UNRESOLVED does not authorize an Inventor.
Mixed verdicts per regime are allowed if each regime is labelled; overall verdict is the strongest applicable.

### Stop rule
If Stage 1.5 yields no defined problem class + feasibility argument + meaningful separation (E5 form), the learning-rule axis is archived. Stage 1 is not looped indefinitely. A further axis may be proposed only with a new precisely stated P.

---

## 7. Validator summary
- Novelty test is now falsifiable: E0-E4 kill constructively, E5 is the only separation level, E6 labels neither kill nor establish novelty.
- SGD universality is precision-conditional; simulation without ledger is not equivalence.
- P2: no known all-methods-fail condition with plausible feasible solution; theory only.
- Representation x Information Constraints: sharp impossibility edges, classical interior, intermediate regime unresolved; no P established.
- Clean problem statement issued in Section 6 for Adversarial attack under KNOWN/IMPOSSIBLE/UNRESOLVED with stop rule.

Sources:
- Abbe et al., On the Power of Differentiable Learning versus PAC and SQ Learning, NeurIPS 2021. https://arxiv.org/abs/2108.04190v2
- Duan, Yu & Principe, Modularizing Deep Learning via Pairwise Learning With Kernels, IEEE TNNLS 2020. https://arxiv.org/abs/2005.05541
- Akrout et al., Deep Learning without Weight Transport, 2019. https://arxiv.org/pdf/1904.05391v5
- Stage 1A gap matrix and Stage 1B adversarial report (local files 10/11 in this directory); ChatGPT Round 6 review summary (file 12), assessment only.
