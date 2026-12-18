# Stage 1.5 Adversarial Verdict (Agent 06)

Overall verdict: **UNRESOLVED** — no precisely stateable property P
meeting (a) task/information/quality/scaling specification,
(b) reduction failure or lower bound vs catalogue at equal ledger,
(c) feasibility argument + ledger, and (d) CPU $0 falsifiability
was established. Per stop rule: **archive the learning-rule axis;
do not loop Stage 1; UNRESOLVED does not authorize Inventor.**

Ledger applied throughout: state bits incl. metadata/index/trace,
precision bits, communication bits (value+index), memory traffic
incl. sleep-decision scans, latency class, sample complexity incl.
rebuild worst case, information access. Simulation claims without
precision/batch/state/steps/communication ledger = UNRESOLVED.

## Per-regime verdicts

### 1. P2 depth-scalable credit / local-objective composition
- Restricted form: **KNOWN**. Duan et al. modular pairwise-kernel
  learning is provably optimal for two-module classification without
  between-module backprop, using pairwise (weak) labels.
  https://arxiv.org/abs/2005.05541v1
- DFA/FA/EP/target-prop/GAIT-prop cover much of depth credit
  empirically; EP updates follow BP gradient in limit; GAIT-prop
  derived from BP, scales to ImageNet in its setting.
  https://openreview.net/pdf/0f7fd3fea3422258b4f78012022a4e28b90758ce.pdf
- Strong form (unknown downstream task + bounded representation,
  lossless): **IMPOSSIBLE** by counting/data-processing — bounded
  bits cannot retain arbitrary independent task information.
- Intermediate regime: **UNRESOLVED**. Deciding theorem: composition
  bound stating task-family structure + representation bits +
  local information access under which local objectives provably
  fail while a construction succeeds at equal ledger. Absent that,
  no separation, only gap.

### 2. Representation x Information Constraints
- **KNOWN** tradeoff: information bottleneck / sufficient statistics
  formalize compression vs relevance; exact minimal sufficient
  statistics are generally not small.
  https://ar5iv.labs.arxiv.org/html/1711.02421
- Strong unknown-task lossless bounded representation: **IMPOSSIBLE**.
- Intermediate: **UNRESOLVED**, same deciding theorem as above.
  This is a research question, not a survivor property.

### 3. Dormant-memory recovery clue maintenance
- Clue-free: **IMPOSSIBLE**, P <= BH/N (12.5% at N=1024,B=16,H=8).
  Corrected information requirement: min Shannon MI 2.25 bits
  (not 2.85; that was log guessing advantage).
- With clue: **KNOWN** families — learned indexes under shift
  (theoretical bounds, degradation to B-tree parity at high shift),
  sublinear linear bandits via approximate MIPS with regret bounds.
  https://arxiv.org/pdf/2411.06241
  https://arxiv.org/pdf/2103.02729
- Total-cost separation vs those families: **UNRESOLVED**; even if
  found, prima facie data-structure contribution, architecture
  novelty needs separate proof. Index/router/bandit classification
  is too broad alone to prove equivalence — mapping + ledger needed.

### 4. Approximate online credit beyond TBPTT+eligibility
- **KNOWN** family: UORO/KF-RTRL/OK-RTRL are RTRL influence-tensor
  compressions; OK optimal variance within its approximation class
  (includes UORO/KF-RTRL). Unified framework classifies them.
  https://arxiv.org/pdf/1902.03993
  https://jmlr.org/papers/volume21/19-562/19-562.pdf
- Outside-class bias-variance-cost tradeoff at equal memory traffic:
  **UNRESOLVED**, but any win is approximation-family optimization
  unless a property outside RTRL-approximation is named and proven.

### 5. Non-gradient update separation
- **KNOWN** simulation: SGD/GD simulate SQ always; with fine enough
  precision (b*rho small; poly bits) simulate any sample-based/PAC
  algorithm; coarse precision collapses to SQ power.
  https://arxiv.org/abs/2108.04190v2
- Therefore "non-gradient" alone separates nothing. Separation
  requires precision/batch/state/steps ledger showing simulation
  needs materially greater resources. No such ledger + construction
  pair presented: **UNRESOLVED**, not KILL and not survivor.

## Proven vs hypothesis
Proven: clue-free bound; counting impossibility strong forms;
Duan restricted optimality; OK in-class optimality; SGD simulation
precision dichotomy; learned-index shift bounds.
Hypothesis: any intermediate-regime separation; clue-maintenance
total-cost advantage; outside-class credit tradeoff advantage.

## Recommendation
Archive learning-rule axis as main-invention search under current
standard. Reopen only with a named P + deciding theorem/construction
pair at equal ledger. No Inventor, no prototype, no training.
