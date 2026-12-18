# Stage 1A — Chief Scientist Capability Gap Matrix
Date: 2026-12-19. Standard: fundamental novelty primary; recombination
does not count; equivalent candidate archived even if faster. CPU-native,
$0, no pretrained models. C01/C02 killed. No equations invented here.
Proven = published result/bound cited. Hypothesis = unproven gap claim.

Forbidden-equivalence (Gemini kill-list): a property is killed if its
only known solution family is backprop/BPTT/RTRL, STE/surrogate gradients,
Hebbian/Oja/STDP/predictive coding/local error-feedback, or
evolutionary/zeroth-order. Surviving means: gap is real AND no cited
method closes it under the stated resources — not that a new mechanism
exists.

## Summary matrix
| # | Missing property | Verdict |
|---|---|---|
| P1 | Dormant-memory recovery under compute budget | SURVIVES (conditional) |
| P2 | Depth-scalable credit assignment, no weight transport, outside kill-list families | SURVIVES (hard) |
| P3 | Continual stability+plasticity, bounded memory, no replay of old data | SURVIVES |
| P4 | Sparse topology discovery without any dense gradient/magnitude scan | SURVIVES (narrow) |
| P5 | Conditional routing without collapse/dead units, no aux loss | KILLED (aux-loss-free bias + expert-choice exist; remaining gap is tuning) |
| P6 | Online-write associative memory: exponential capacity + sublinear retrieval | SURVIVES (conditional, bounds tight) |
| P7 | Nonstationary online tracking beating dynamic-regret lower bounds | KILLED (impossible as stated) |
| P8 | Learned index under shift with zero rebuild cost | KILLED (systems engineering, recombination) |

## P1 Dormant-memory recovery (ChatGPT proposal, evaluated not assumed)
1. Capability: 1024 dormant blocks, read <=16/step, recover a block that
   became re-relevant after shift within 8 steps with >=90% probability,
   no full scan, no periodic dense rebuild, routing/index overhead counted,
   then re-learn from it.
2. Existing: SLIDE turns training into LSH search, CPU 3.5x vs TF-GPU on
   recommendation FC nets [1]; MONGOOSE learnable LSH + scheduler, up to
   8% accuracy, 6.5x speedup, 6x memory [2]; sublinear linear bandits:
   MIPS reduction, sublinear per-step, O~(sqrt T) regret, 72x speedup [3].
   None guarantees recovery of a *dormant, previously useless* block after
   shift within a fixed small window with index cost counted.
3. Allowed: clues observable at shift time + metadata maintained during
   dormancy within budget; no oracle target identity.
4. Limitation (proven): without clues P(find)<=BH/N=128/1024=12.5%.
   So property is impossible clue-free; survives only if learning
   maintains predictive clues cheaply. Index maintenance can eat gains
   (MONGOOSE scheduler exists precisely because rehashing is costly [2]).
5. Progress: >=90% recovery in 8 steps on >=10 held-out shifts, overhead
   counted, post-shift quality >= strongest matched baseline.
6. Kill: equivalent to learned hash/bandit/indexed retrieval at same
   budget; hidden dense search; clue is target identity in disguise.

## P2 Credit assignment without weight transport, outside kill-list
1. Capability: assign credit through depth/time, scaling with depth like
   backprop, with only local information, not isomorphic to BP/STE/
   Hebbian/PC/ES families.
2. Existing: feedback alignment, target propagation, equilibrium
   propagation, forward-only local losses all exist; local rules show
   performance/stability gap vs BP widening with depth, fragile
   metaparameters [4][5]. Bartunov et al. found FA/TP fall short at
   ImageNet scale (cited in [5] search record).
3. Allowed: local pre/post activity + bounded broadcast signal; no
   transposed weights, no stored full activation tape.
4. Limitation: exact gradient needs non-local information (weight
   transport); every known local approximation pays depth-scaling gap.
   No proof a non-kill-list family can close it — hypothesis.
5. Progress: depth-scaling curve matching BP within stated margin on
   held-out tasks, locality audited.
6. Kill: reduction to any kill-list family; gap widens with depth like
   known local rules.

## P3 Continual stability+plasticity, bounded memory, no replay
1. Capability: learn new distributions without catastrophic forgetting,
   fixed memory, no stored old samples, resource cost ~ new data only.
2. Existing: survey: objective is stability-plasticity trade-off +
   generalizability under resource efficiency; replay/regularization/
   architecture families, none closes it [6].
3. Allowed: current stream + bounded state; no old-data buffer.
4. Limitation: finite state vs unbounded task sequence — interference
   is information-theoretic unless tasks share structure (hypothesis
   where structure helps).
5. Progress: backward/forward transfer + intransience jointly beating
   replay-free baselines at equal state size, shifted splits.
6. Kill: needs replay/pretrained backbone; forgetting merely hidden by
   task-id oracle.

## P4 Sparse topology discovery with zero dense scan
1. Capability: find which connections to grow without ever computing
   dense gradients or scanning all inactive weights.
2. Existing: RigL grows by largest inactive gradients — needs dense
   gradient at mask updates [7]; Top-KAST keeps forward+backward sparse
   via magnitude top-k + exploration set [8]. SET grows randomly.
3. Allowed: sparse forward/backward only; per-step cost ~ active set.
4. Limitation: identifying best inactive connection is a search over
   inactive set; sublinear identification needs structure/clues,
   same BH/N-style bound as P1.
5. Progress: match RigL accuracy at equal FLOPs with zero dense-gradient
   steps, CPU wall-clock counted.
6. Kill: equivalent to RigL/Top-KAST/SET; hidden dense scan in routing.

## P5 Routing without collapse — KILLED
MoE collapse/dead experts are real, but aux-loss-free bias routing and
expert-choice routing already address it; remaining gap is coefficient
tuning/engineering, not a missing fundamental property. Kill per
"implementation optimization alone" rule. (Background only; no primary
source relied on for verdict beyond known MoE practice — flag: weakest
evidence in this report, recheck if revived.)

## P6 Online-write associative memory, exponential capacity, sublinear retrieval
1. Capability: write memories online, retrieve in sublinear time,
   capacity exponential in dimension, no metastable mixtures.
2. Existing: modern Hopfield capacity exponential; tight optimal bound
   via spherical codes + sublinear U-Hop+ arrangement [9]; fine-grained
   complexity: sub-quadratic retrieval only below pattern-norm threshold
   under SETH (search record).
3. Allowed: bounded dimension, online writes, CPU retrieval budget.
4. Limitation (proven-ish): capacity/retrieval-speed/norm trade-off
   bounds are tight in studied regimes; gap only in online-write +
   shift regime not covered.
5. Progress: retrieval accuracy + latency at capacity where Hopfield
   baseline mixes, online writes counted.
6. Kill: equivalent to Hopfield/attention; norm regime where SETH bound
   forbids speedup.

## P7 Beating dynamic-regret bounds — KILLED
Nonstationary online learning bounds are tight up to log factors
(O(sqrt(KT·VC log T)) etc.) [10]. Property as stated is mathematically
impossible; only constant-factor/engineering gains remain.

## P8 Learned index, zero rebuild — KILLED
Learned indexes degrade under dynamic/skewed workloads; retraining/
rebuild cost is the known issue, mitigations exist (caching, incremental
fine-tune) [11]. Remaining work is systems recombination, excluded.

## Ranked surviving properties
1. P1 dormant recovery (conditional on learnable clues; crisp bound,
   crisp kill criteria, directly CPU-budgeted)
2. P3 continual stability+plasticity no-replay (real gap, measurable)
3. P4 sparse topology zero dense scan (narrow, measurable, P1-like bound)
4. P2 credit assignment outside kill-list (largest prize, hardest,
   may be impossible)
5. P6 online associative memory (bounds tight; only online/shift corner)

## Sources
[1] SLIDE MLSys 2020 https://arxiv.org/pdf/1903.03129
[2] MONGOOSE ICLR 2021 https://iclr.cc/virtual/2021/oral/3430
[3] Sublinear linear bandits ICML 2022 https://proceedings.mlr.press/v162/yang22m.html
[4] Forward Target Propagation https://arxiv.org/pdf/2506.11030
[5] Two Routes to Scalable Credit Assignment https://arxiv.org/html/2003.01513v2
[6] Continual learning survey https://arxiv.org/html/2302.00487v3
[7] RigL ICML 2020 https://research.google/blog/improving-sparse-training-with-rigl
[8] Top-KAST NeurIPS 2020 https://proceedings.neurips.cc/paper/2020/hash/ee76626ee11ada502d5dbf1fb5aae4d2-Abstract.html
[9] Optimal Hopfield capacity NeurIPS 2024 https://export.arxiv.org/pdf/2410.23126
[10] Online learning dynamically changing envs COLT 2023 https://proceedings.mlr.press/v195/wu23a.html
[11] Learned indexes dynamic workloads https://arxiv.org/html/1902.00655
