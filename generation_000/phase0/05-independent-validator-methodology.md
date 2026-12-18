# Agent 05 — Independent Validator: Evaluation Methodology

**Project:** A7 RSI / Predictive Residual Intelligence Units (RIU), Phase 0 only
**Date:** 2026-12-19
**Role:** Independent Validator. This report assumes nothing about whether the
architecture works. Its purpose is to define tests that can return **FAIL**.
**Scope respected:** no training, no prototype code, no GitHub actions.
**Input read:** `GENERATION-000-CHARTER.md` only. Other Phase 0 agents' files
were not read.

---

## 0. Summary verdict on the proposed testing plan

The proposed stack (GitHub Actions + Pytest + NumPy, PyTorch CPU baselines) is
adequate for correctness testing and small experiments. The proposed benchmark
list is not yet an evaluation methodology. Three problems:

1. Several named benchmarks are undefined or gameable at small scale
   ("sequence prediction", "OOD generalization", "multi-hop reasoning",
   "learning efficiency"). Undefined benchmarks always pass, because the
   result can be reinterpreted after the fact.
2. The list measures capabilities but not the actual claim. The claim is
   **efficiency at matched quality via sparsity**. A benchmark suite without
   iso-quality cost comparison, wake-fraction measurement, and ablations
   cannot confirm or refute it.
3. GitHub Actions runners are a noisy, uncontrolled benchmark environment.
   They are fine for CI/regression checks. A speedup claim decided only on
   Actions timings is not trustworthy (Section 5.4).

This report replaces the list with a falsifiable protocol: formal hypotheses
with nulls, a task suite where RIU can win and can lose, fair-matching rules,
a CPU measurement protocol, a statistical protocol, a sealed-benchmark
procedure for the RSI loop, pre-registered kill criteria, and a
pass / fail / inconclusive decision rule for human review.

One structural warning: the validator agents are Muse agents, same model
family as the builder agents. Independence here is **procedural** (sealed
data, frozen candidates, pre-registered criteria, separate evaluation code),
not cognitive. The protocol below is designed so that procedural independence
is enough: the criteria are fixed before results exist, and the sealed tasks
do not exist until the candidate is frozen.

---

## 1. Claims under test, stated so they can fail

Each hypothesis has a null. The burden of proof is on the architecture.

| ID | Claim | Null (what we assume until disproven) |
|---|---|---|
| H1 | On sparse-event streams, RIU matches baseline quality at materially lower end-to-end CPU cost. | Any cost advantage disappears at matched quality, or is an artifact of implementation/matching unfairness. |
| H2 | Sparsity is real and causal: wake fraction p is low where the world is predictable, and the advantage comes from selective waking, not from a smaller/cheaper model in disguise. | p ≈ 1 in practice, or random waking at the same p does as well, or removing sparsity changes nothing. |
| H3 | Under distribution shift, RIU degrades gracefully: p rises (it notices surprise) and accuracy falls no faster than baselines. | RIU fails silently — p stays low while accuracy collapses (the fragment-experiment failure mode: recurring 37.5%→80.8%, shifted 28.3%→22.9%). |
| H4 | Local residual learning is viable: it reaches quality close to backprop-through-time (BPTT) control, or reaches somewhat lower quality at enough cost advantage to matter. | Local learning is far below BPTT with no compensating advantage. (H4 is separable: H4 can die while H1 survives, and vice versa.) |
| H5 | Dense-input overhead is bounded: on dense, surprising input where p→1, RIU is not catastrophically slower or worse than baselines. | On dense input RIU is full compute plus overhead — materially slower than the baseline it claims to beat. |
| H6 | The RSI loop improves generations on sealed tasks beyond what selection noise and complexity growth explain. | Apparent generation-over-generation gains are adaptive overfitting to the benchmark plus bigger models. |

H6 cannot be tested in Generation 000. It is listed now because the sealed
procedure (Section 7) must be in place **before** the first generation is
selected, or every later generation inherits a contaminated benchmark.

Explicitly not claimed, and not to be smuggled in later: general intelligence,
language-model quality at scale, superiority to Transformers in general,
"world-first" novelty. Those are prior-art and scaling questions outside this
methodology.

---

## 2. Audit of the proposed benchmarks

| Proposed benchmark | Verdict | Problem / replacement |
|---|---|---|
| Associative recall | **Keep, tighten** | Good diagnostic for persistent state, but trivial versions saturate (ceiling effect) and template versions are memorizable. Use MQAR-style multi-query recall with length generalization (train short, test 2×/4× longer) and distractor load (Section 3, T2). |
| Sequence prediction | **Replace** | Undefined — every task here is sequence prediction. Replace with named generators with known ground truth (T1 sparse-event state tracking, T3 dense prediction), each with a stated chance/persistence floor. |
| Multi-hop reasoning | **Remove from Gen 000 gate** | At CPU-prototype scale, multi-hop QA measures template memorization and dataset artifacts, not architecture. Any result would be uninterpretable. Replace with compositional state tracking (permutation composition, T2b), which has exact ground truth and no language confound. Revisit multi-hop only at a scale where baselines are off the floor. |
| Continual learning | **Keep, strict protocol** | Only meaningful with a fixed task sequence, no task-boundary signal unless all models get it, and a replay/memory budget matched across models (Section 3, T4). |
| Catastrophic forgetting | **Keep, as a metric of T4** | Not a standalone benchmark. Report retention ratio on earlier tasks after later training, against baselines with equal memory budget. A model that never learned task A has zero forgetting and zero value — always report absolute A accuracy alongside retention. |
| OOD generalization | **Replace with shift taxonomy** | "OOD" undefined = gameable; any chosen shift can be the easy one. Replace with pre-registered shift types applied to every task: rate shift, dynamics shift, vocabulary/symbol shift, length shift (Section 3.6). |
| CPU efficiency | **Keep — this is the primary endpoint** | Must be end-to-end wall-clock at matched quality, with overhead breakdown. FLOPs alone are not evidence (Section 5). |
| Memory efficiency | **Keep, define** | Report three separate numbers: parameter bytes, persistent-state bytes, peak RSS. A model can "win" memory by moving storage from parameters into uncounted state. |
| Learning efficiency | **Define or drop** | Ambiguous between sample efficiency and compute-to-quality. Report both, separately: examples-to-threshold and wall-clock-to-threshold, with threshold fixed pre-hoc (Section 6.4). |

Missing from the proposal, and required:

- **Negative controls.** Persistence predictor (predict no change), majority/
  copy heuristics, shuffled-input control. On sparse-event tasks a
  persistence predictor is embarrassingly strong; if RIU does not beat it
  clearly, the task or the model is broken. This is the single cheapest
  sanity check in the suite and the one most likely to embarrass us early —
  which is the point.
- **Oracle and random-wake controls.** Oracle wake (wake exactly the units
  whose true state changed) bounds what perfect gating could achieve.
  Random wake at matched p tests whether the learned gate matters at all
  (H2). Without these, "sparsity works" is unfalsifiable.
- **Ablations.** No-sparsity RIU (all units wake), dense-predictor RIU
  (cheap-predictor constraint removed). If ablated versions match RIU, the
  constraint — the supposed architecture — contributes nothing.
- **Scaling curves.** Cost and quality vs state size, sequence length, and
  event rate. A single operating point can be cherry-picked; a curve is
  harder to fake and shows where the advantage inverts.

---

## 3. Task suite

Design principles:

- **Ground truth known.** Synthetic generators with exact labels for the
  gate tasks; one natural dense task (T3) as a reality check, not the gate.
- **RIU can win and can lose.** T1 favors RIU; T3 disfavors it; T2/T4 are
  neutral diagnostics. A suite where the candidate cannot lose is marketing.
- **No floor/ceiling.** Before the gate run, calibrate difficulty on
  baselines only (never on RIU) so the strongest baseline sits roughly in
  the 30–85% band on each task. If baselines are at 100% or at chance, the
  task cannot discriminate and must be re-difficulty'd — using baseline
  results only, recorded in the pre-registration.
- **Every task has a shifted split** (Section 3.6). Recurring-only success
  is the known failure mode from the fragment experiment.
- **Generators are seeded and versioned.** Train / validation / public-test /
  sealed splits differ by seed and, for sealed, by generator parameters
  (Section 7). Public test is for development; gate decisions use sealed.

### T1 — Sparse-event state tracking (PRIMARY GATE TASK)

A latent state of K channels/entities evolves by cheap predictable dynamics
(e.g., decay, rotation, deterministic cycle). At each step, with small
probability per channel, an intervention changes that channel's state.
The model observes the stream (possibly noisy/partial) and must answer
queries: current value of a queried channel, or next-step prediction.

- Sweep event rate: e.g. per-channel intervention probability in
  {0.001, 0.01, 0.05, 0.2}. The claim predicts RIU's cost advantage is
  largest at low rates and shrinks/inverts as rate rises. **The shape of
  this curve is itself a test of H1/H2** — a flat advantage across rates
  suggests the advantage is not from sparsity.
- Metrics: query accuracy, event-detection precision/recall (did the model
  register changes), cost per step, wake fraction p over time.
- Floors: persistence predictor accuracy must be reported. At very low
  event rates persistence is near-ceiling on accuracy; the discriminating
  metric there is cost at matched accuracy plus event recall, not raw
  accuracy. Pre-register which metric is primary at each rate.

### T2 — Associative recall over long gaps

MQAR-style: key–value pairs presented, then distractors, then queries.
Vary number of pairs, gap length, distractor similarity.

- **T2b compositional variant:** state is a permutation/composition of
  operations; query asks for the composed result. Exact ground truth,
  tests state fidelity under many updates, replaces "multi-hop" for Gen 000.
- Length generalization: train at length L, test at 2L and 4L with no
  further training. Report separately; do not average into headline score.
- Metrics: exact-match recall accuracy vs gap/pairs; cost per step.

### T3 — Dense sequence prediction (the "can lose" task)

Small character-level text (fixed corpus, fixed split, documented) or a
dense synthetic grammar with high per-step surprise. Character-level bits-
per-character is the metric.

- Purpose: measure p and overhead where sparsity should mostly fail (H5),
  and get an honest quality reference vs GRU/Transformer at small scale.
- This task is **not** a pass gate for quality (RIU may legitimately be
  worse here); it is a gate for bounded overhead and honest reporting.
  Pre-register that distinction now, so a bad T3 result cannot be
  reclassified later as "not part of the claim" if it is catastrophic,
  nor used to kill the architecture if it is merely somewhat worse.

### T4 — Continual learning / forgetting

Fixed sequence of task variants (e.g., T1 with dynamics A → dynamics B →
dynamics A again; or symbol remapping). No task-boundary signal unless
given to all models. Equal replay/memory budget in bytes for all models,
including RIU's persistent state.

- Metrics: accuracy on each variant after each phase; retention ratio;
  relearning speed on return to A (savings). Absolute accuracies always
  reported next to ratios.

### T5 — Learning-rule comparison (H4)

Same RIU architecture, same tasks (T1, T2), two training methods:
local residual rule vs BPTT control. Also GRU+BPTT as external reference.

- Metrics: final quality, examples-to-threshold, wall-clock-to-threshold,
  stability (fraction of seeds diverging — reported, not discarded).

### 3.6 Shift taxonomy (applied to T1–T4)

Pre-registered shift types, each applied mid-stream or as a test split:

1. **Rate shift:** event rate ×5 or ÷5 vs training.
2. **Dynamics shift:** the predictable dynamics change (e.g., decay constant,
   cycle period) — the predictor is now systematically wrong.
3. **Symbol shift:** input symbols remapped/permuted.
4. **Length shift:** sequences 2×/4× training length.
5. **Noise shift:** observation noise increased.

For each: accuracy drop vs unshifted, baseline accuracy drop on same shift,
and **p response** — does wake fraction rise under shift (graceful, H3) or
stay flat while accuracy falls (silent failure, kill signal)? The p-response
is a required plot, not an optional diagnostic.

---

## 4. Baselines and fair-matching rules

### 4.1 Baseline set

| Baseline | Role |
|---|---|
| GRU | Primary recurrent baseline; the H1 comparison. |
| LSTM | Secondary; include if cheap, else GRU suffices. Do not run both badly — one well-tuned recurrent baseline beats two under-tuned ones. |
| Gated linear attention / DeltaNet-style recurrence | Closest modern kin; the novelty-relevant comparison. Implementation must be verified against a reference or clearly labeled "DeltaNet-style, unverified" — an incorrect baseline that loses proves nothing. |
| Diagonal SSM (Mamba-style, simplified) | State-space reference. Same labeling rule: a hand-rolled selective-scan approximation is not Mamba and must not be reported as Mamba. |
| Small Transformer | Quality ceiling reference. Not CPU-fair (parallel training, KV cache at inference); report training and inference cost separately and never headline an RIU-vs-Transformer CPU speedup without those caveats attached. |
| Window MLP | Sanity floor for "does recurrence/state matter at all on this task". |
| Persistence / copy / majority heuristics | Negative controls (Section 2). |
| RIU ablations: no-sparsity, dense-predictor, random-wake@matched-p, oracle-wake | Causal attribution for H2. These are as important as the external baselines. |

### 4.2 Matching regimes — Pareto, not a single point

"Parameter-matched" alone is not fair, and neither is any other single
matching. Report the **quality-vs-cost Pareto frontier** for each model
(several sizes/budgets) and compare frontiers. Additionally report four
named operating points:

1. **Iso-parameter** (trainable parameter count within ±5%, counting
   thresholds, gates, embeddings, readout — everything).
2. **Iso-state** (persistent state bytes within ±10%). RIU's state is part
   of its memory budget; a win bought with 10× state is a memory result,
   not a compute result.
3. **Iso-training-compute** (same training wall-clock budget on same
   hardware/threads).
4. **Iso-quality** (cost to reach a pre-registered quality threshold) —
   this is the H1 endpoint.

### 4.3 Fairness rules (binding)

- **Same data, same order, same splits**, paired by seed across models.
- **Equal hyperparameter search budget**: same number of tuning trials per
  model, tuning on validation split only. RIU's wake threshold(s) count as
  hyperparameters; per-task threshold tuning must be disclosed and counts
  against the architecture claim (charter kill criterion). Preferred:
  threshold set by a fixed rule (e.g., quantile of validation residuals),
  not hand-tuned per task.
- **Everything counted in cost**: predictor, gate, routing/indexing,
  correction, communication, embeddings, readout, Python/framework overhead
  as it actually runs. Excluding "overhead" from RIU's cost while including
  it in baselines' is the most likely accidental fraud in this project.
- **Implementation parity for the primary comparison.** All models in the
  same framework (all PyTorch CPU, or all NumPy) for gate decisions.
  A hand-optimized NumPy RIU vs a naive PyTorch GRU (or vice versa)
  measures engineering, not architecture. Optimized implementations may be
  reported as a secondary, explicitly-labeled engineering result.
  Corollary: if RIU cannot be expressed in the shared framework without
  losing its sparsity, that fact is itself a finding about CPU feasibility
  and must be reported, not worked around silently.
- **Precision parity.** Same dtype (fp32 primary). Quantized/int8 RIU vs
  fp32 baselines is a separate experiment, labeled as such.
- **Streaming primary, batched secondary.** The claim is event-driven
  streaming compute; primary latency is batch=1 per-step. Batched
  throughput (where dense baselines shine and sparsity often dies) is
  reported secondarily. Reporting only the favorable regime is prohibited.
- **Test-time adaptation parity.** If RIU adapts at test time (threshold
  updates, local learning left on), baselines get an equivalent adaptation
  allowance or the comparison is labeled adaptive-vs-static.
- **Training cost and inference cost reported separately, always.**
  A cheap-inference/expensive-training profile (or reverse) is a
  legitimate result but must not be averaged into one number.
- **Early stopping / checkpoint selection** on validation only, same rule
  for all models. Test/sealed sets are touched once per gate decision.

### 4.4 Known unfairness traps (checklist for every results table)

1. FLOP counting that credits sparse ops at dense prices, or ignores
   gather/scatter and indexing. → Wall-clock is primary; FLOPs supporting.
2. Baseline under-tuned because "we know GRUs" while RIU got weeks of
   tuning. → Equal trial budgets, logged.
3. RIU state/thresholds excluded from parameter/memory counts.
4. Warmup, JIT, cache-warm effects counted for one model only.
5. Thread count differences (framework defaults differ). → Pin explicitly.
6. Sequence-parallel training (Transformer) compared against sequential
   training wall-clock without disclosure.
7. Teacher forcing or label leakage in synthetic generators (e.g., query
   reveals the answer channel's recent intervention). → Generator review
   by validator before gate run; shuffled-input control must be at chance.
8. Difficulty calibrated on RIU (choosing event rates where RIU looks
   good). → Calibrate on baselines only; sweep rates regardless.
9. Best-seed / best-checkpoint reporting. → All seeds, pre-registered
   selection rule (Section 6).
10. Comparing against a broken or mislabeled baseline (hand-rolled
    "Mamba"/"DeltaNet"). → Verify or label.

---

## 5. CPU feasibility measurement protocol

### 5.1 Primary metrics (end-to-end, per task, per model)

- **Latency:** per-step wall-clock at batch=1, median and p95 (tails matter
  for event-driven claims: burst steps where many units wake are the worst
  case, and a median-only report hides them).
- **Throughput:** steps/sec at batch=1 and at a fixed larger batch.
- **Training cost:** wall-clock per training step and wall-clock-to-quality-
  threshold.
- **Memory:** parameter bytes, persistent-state bytes, peak RSS during
  inference and training.
- **Wake fraction p:** mean, median, p95, max; per-layer/per-unit-group
  distribution; p as a function of event rate and of shift (the H2/H3
  evidence). Also **wake precision/recall** where ground-truth change is
  known (T1): of the units that woke, how many truly changed; of the units
  that truly changed, how many woke. A gate can achieve low p by sleeping
  through real events — p without wake-recall is meaningless.
- **Overhead breakdown:** predictor / gate+routing / correction /
  communication / readout / framework overhead, as fractions of step time.
  This tests the charter's break-even condition directly:
  `cost(P) + cost(G) + p·cost(C) < cost(full)`, with measured numbers.
- **Scaling:** step time and quality vs state size, sequence length, event
  rate. Fit/report the empirical scaling, especially where curves cross.

### 5.2 Memory traffic

True memory-traffic measurement needs hardware counters (e.g., `perf stat`
cache misses / bytes) which may not be available in CI. Protocol:

- Report analytic bytes touched per step (state read/write, parameter
  read) as a model, clearly labeled analytic.
- Where counters are available (local VM), report cache-miss rates as
  supporting evidence.
- Never present analytic traffic as measured traffic. If counters are
  unavailable, say so; RSS + wall-clock still decide the gate.

### 5.3 Measurement hygiene

- Pin thread counts explicitly (OMP/MKL/framework settings), sweep
  {1, 2, 4} threads, report thread-scaling efficiency. Sparse event-driven
  code often scales poorly across threads; that is a result.
- Warmup runs discarded (fixed count, pre-registered); models interleaved
  in ABBA order within a session to cancel thermal/drift effects; process
  isolation between models; fixed CPU affinity where the OS allows.
- Repeat timing blocks enough times to report a distribution, not a point:
  minimum 30 timed blocks per configuration for gate numbers, report
  median + IQR.
- Record environment manifest with every result: CPU model, cores, RAM, OS,
  framework versions, thread settings, git/commit or file hashes of model
  and generator code, seed list. A number without a manifest is an anecdote.

### 5.4 GitHub Actions as benchmark environment — limits

Actions is approved for: correctness tests (Pytest), reproducibility smoke
tests, regression detection (same-model vs its own history, large margins).

Actions is **not** sufficient alone for gate speedup claims, because:
runner hardware varies between runs, neighbors are shared/noisy, CPU
frequency behavior is uncontrolled and unreported, and timing variance
between identical jobs can rival the effect sizes we hope to measure at
prototype scale.

If Actions timings are used at all in a gate packet:
- All compared models timed **inside the same job**, interleaved ABBA,
  so they share the same noisy machine.
- Repeated across ≥5 separate jobs; report between-job variance explicitly.
- Claims require effect size ≫ between-job noise (Section 8 thresholds
  assume this). A 1.2× "speedup" on Actions is noise; a consistent 2×
  across jobs is evidence.
- Preferred: gate timing on one pinned, documented machine (the project VM
  or equivalent), Actions as CI only. The VM's 4 cores / no GPU is a
  feature here: it is the CPU-native target environment, honestly stated.

### 5.5 Feasibility verdict criteria (Phase 0 gate item)

"CPU feasibility verified" in Phase 0 means the protocol above is agreed
and the measurement harness design can produce these numbers — not that
RIU is fast. Actual feasibility is a Generation 000 result. Phase 0 must
not mark this item complete on the basis of the proposal's theoretical
4.00× estimate; that estimate assumes p=0.10 and 15% overhead, which are
exactly the quantities under test.

---

## 6. Statistical protocol

### 6.1 Seeds and power

- Synthetic gate tasks (T1, T2, T4): **≥10 seeds** per model per
  configuration. Dense task (T3): ≥5 seeds. Fewer seeds = exploratory,
  labeled as such, cannot pass a gate.
- Paired design: same seed → same data stream across models; analyze
  paired differences, which removes data-stream variance.
- Before the gate run, a small pilot (baselines only, public split) to
  estimate variance and confirm seed count gives reasonable power to
  detect the pre-registered effect sizes. Pilot data is never reused as
  gate data.

### 6.2 Reporting

- Every run reported: mean, standard deviation, median, min/max, and
  per-seed table in appendix. **Best-seed reporting is prohibited.**
- Diverged/failed seeds counted and reported with failure mode; exclusion
  only by pre-registered criteria (e.g., NaN loss), applied blind to model
  identity where feasible, and exclusion counts reported per model. A
  model that diverges on 3/10 seeds has a stability result, not 7 seeds.
- Effect sizes with confidence intervals (paired bootstrap, ≥10k resamples;
  hierarchical bootstrap if multiple task variants are pooled — do not pool
  variants naively). P-values alone are not a decision.

### 6.3 Primary endpoint and multiple comparisons

- **One primary endpoint** for the Generation 000 gate, pre-registered:
  recommended — iso-quality end-to-end inference cost ratio (RIU vs GRU)
  on T1 at the pre-registered quality threshold, with quality
  non-inferiority as a co-primary check (Section 8).
- All other comparisons are secondary. Within each family of secondary
  tests, Holm correction (or Benjamini–Hochberg if many). Uncorrected
  "significant" secondary results are hypothesis-generating only.
- Non-inferiority testing for "matched quality": pre-register the margin
  (recommended: accuracy within 2 percentage points, or loss within a
  stated relative margin) and test against it — absence of a significant
  difference is **not** evidence of equivalence.
- Generation-over-generation selection is repeated testing: each RSI
  generation that is compared on the same benchmark inflates false-
  positive risk. Mitigation is procedural (fresh sealed tasks per gate,
  Section 7), plus reporting the number of candidates ever evaluated
  against each benchmark version (the selection denominator).

### 6.4 Learning-efficiency metrics

- Examples-to-threshold and wall-clock-to-threshold, threshold fixed in
  pre-registration from baseline pilot performance.
- Runs that never reach threshold are censored, not dropped: report
  fraction reaching threshold and median time among reachers, or use
  survival-style summaries. Dropping non-reachers manufactures efficiency.

---

## 7. Sealed-benchmark procedure (anti-Goodhart for the RSI loop)

The RSI loop's verifier is worthless if the loop can overfit the verifier.
Procedure, binding from Generation 000:

1. **Three tiers.** Public dev tasks (generators + parameters open to all
   agents) for development. Validation tasks for tuning/checkpoint
   selection. **Sealed tasks** for gate decisions only.
2. **Commitment before candidate.** Before a candidate generation is
   evaluated, the validator publishes a hash commitment of the sealed
   generator configuration space (families, parameter ranges, shift types)
   — not the exact parameters/seeds. This prevents the validator from
   moving the goalposts after seeing the candidate, and prevents builders
   from targeting exact parameters.
3. **Freeze, then generate.** Candidate code + hyperparameters are frozen
   and hashed. Only then are sealed instances generated, with seeds and
   parameter draws unknown to builder/architect agents.
4. **One-shot evaluation.** The frozen candidate is evaluated once on the
   sealed set by validator-run code (separate code path from builder's
   training/eval code; shared only at the documented model interface).
   Results, including failures, go in the record. No re-runs to "fix a
   bug" without declaring the run void, recording why, and generating a
   **fresh** sealed set for the re-run.
5. **Query budget.** Each generation gets a pre-registered number of
   sealed evaluations (recommended: 1 gate evaluation; exploratory sealed
   queries = 0). Every sealed query ever made is logged with candidate
   hash and outcome — the denominator that makes selection effects visible.
6. **Rotation.** Sealed parameter draws rotate every generation; task
   families rotate on a slower schedule, with at least one family per gate
   that was not in the previous gate, so the loop cannot specialize to a
   fixed suite. Retired sealed sets may be released as public dev data
   after retirement.
7. **Complexity penalty.** A generation wins only if it beats the incumbent
   after penalty: pre-registered scoring combining quality, cost, parameter
   count, state bytes, and a code-complexity proxy (e.g., lines of
   architecture-specific code / number of per-task special cases).
   Per-task hand-tuned thresholds or task-specific branches are penalized
   heavily or disqualifying for the architecture claim — they are the
   classic way search loops fake generality.
8. **Contamination checks.** Canary strings/values in sealed generators;
   shuffled-input control must be at chance on sealed tasks; builder
   artifacts audited for sealed-parameter knowledge. Suspected
   contamination voids the gate, regardless of score.
9. **Archive everything.** Failed generations, voided runs, negative
   results kept with manifests. Deleting failures converts the RSI loop
   into a highlight reel and invalidates H6 permanently.
10. **Human gate.** Sealed results inform; the human decides acceptance.
    No auto-merge, no auto-publish (consistent with charter).

Honest limitation: with Muse agents on all sides, determined
self-deception is still possible (e.g., choosing task families that flatter
the mechanism at design time). The commitment + rotation + one-family-novel
rules reduce this; they do not eliminate it. The human review packet
(Section 9) must state which families were chosen by whom.

---

## 8. Pre-registered kill criteria and decision rule

Thresholds below are **validator recommendations**. They become binding
only when the human approves them in Phase 0, before any Generation 000
training. Changing a threshold after seeing results converts the gate into
a narrative; threshold changes require a new gate on fresh sealed data.

### 8.1 Kill criteria (any one → FAIL for the associated claim)

- **K1 (H1):** On T1, upper bound of the 95% CI for iso-quality speedup
  vs GRU is < 1.25× end-to-end wall-clock (batch=1, pinned threads).
  The mechanism does not buy meaningful efficiency where it should win
  most. → Kill or fundamentally redesign; do not scale.
- **K2 (H2):** Median wake fraction p > 0.7 on T1 at low event rates, or
  random-wake at matched p is statistically indistinguishable from learned
  gating, or no-sparsity ablation matches RIU quality-at-cost. → Sparsity
  claim dead, whatever the headline numbers say.
- **K3 (H3):** Under pre-registered shifts, RIU accuracy drop exceeds
  GRU's drop by > 5 percentage points (paired, CI excluding 0), **or**
  p fails to rise under dynamics shift while accuracy falls materially
  (silent failure). → Graceful-degradation claim dead; architecture is
  unsafe to scale without a redesign of the gating signal.
- **K4 (H4):** Local learning final quality > 10 percentage points below
  BPTT control on T1/T2 (or fails to reach threshold on > half of seeds)
  with no ≥2× training-cost advantage. → Drop local-learning claim; H1
  may continue under BPTT only, relabeled honestly.
- **K5 (H5):** On T3 dense task, RIU inference cost > 1.5× GRU at
  iso-parameter, or quality catastrophically below all baselines
  (pre-registered margin) — overhead unbounded. → CPU-native general-
  purpose claim dead; at best a niche sparse-stream mechanism.
- **K6 (process):** Gate numbers obtainable only via implementation
  asymmetry, per-task threshold hand-tuning, excluded overhead, or
  best-seed selection. → Result void, not merely failed. Re-run under
  protocol or abandon the claim.
- **K7 (controls):** RIU does not clearly beat persistence/copy controls
  on T1 event-recall and query accuracy at matched cost. → The model is
  not doing the task; all efficiency numbers are meaningless.

### 8.2 PASS criteria (all required for Generation 000 PASS)

- **P1:** T1 iso-quality speedup vs GRU: point estimate ≥ 2×, lower 95% CI
  bound > 1.5×, end-to-end, batch=1, implementation parity. (The proposal's
  theoretical 4× is not required at Gen 000; 2× measured honestly is a
  real signal. Claiming 4× requires measuring 4×.)
- **P2:** Quality non-inferior to GRU within the pre-registered margin
  (recommended 2 pp accuracy) on T1 and T2, paired analysis.
- **P3:** Median p ≤ 0.3 on T1 low-event-rate conditions with wake-recall
  ≥ 0.8 against ground-truth changes; ablations confirm causality
  (random-wake and no-sparsity both worse on quality-at-cost).
- **P4:** Shift behavior: accuracy drop no worse than GRU + 5 pp on
  pre-registered shifts, and p demonstrably rises under dynamics shift.
- **P5:** T3 overhead bounded: inference cost ≤ 1.25× GRU iso-parameter,
  quality within pre-registered margin of GRU or the gap explicitly
  accepted by human as niche-mechanism tradeoff.
- **P6:** Results hold across ≥10 seeds (synthetic) with no undisclosed
  exclusions, on sealed tasks, under the Section 7 procedure, with full
  manifests.
- H4 (local learning) is scored separately: PASS / FAIL / INCONCLUSIVE
  on its own criteria, and does not block an H1 PASS — but the accepted
  architecture description must then not claim local learning.

### 8.3 INCONCLUSIVE (explicitly a real outcome)

Declare INCONCLUSIVE — not "promising PASS" — when: CIs straddle the
thresholds; timing noise (especially Actions-only timing) is comparable to
the effect; implementation parity could not be achieved; baselines could
not be verified (DeltaNet/SSM); difficulty calibration failed (floor/
ceiling); or seed count fell below protocol. Inconclusive means: fix the
methodology gap and re-run on fresh sealed data, or stop. It never means
scale up and hope.

### 8.4 Decision rule for human review

| Outcome | Condition | Recommended human action |
|---|---|---|
| **PASS** | All P1–P6 met on sealed data, no kill criterion triggered | Approve next phase (larger scale / more tasks) with fresh sealed suite; publishable claim limited to what was measured (sparse-stream efficiency at prototype scale). |
| **FAIL** | Any K1–K7 triggered | Record failure with full data; redesign mechanism or stop. Scaling a failed mechanism is prohibited by this protocol. |
| **INCONCLUSIVE** | Neither PASS nor FAIL cleanly established | Fund only the specific methodology fix named in the packet; re-gate on fresh sealed data. |
| **VOID** | K6 process violation or contamination | Discard result entirely; investigate process before any re-run. |

The human may override the recommendation — that is the human's right —
but an override must be recorded as an override, with the protocol outcome
stated alongside it. Quietly relabeling FAIL as PASS destroys the record
the RSI loop depends on.

---

## 9. Human review packet (what the validator must deliver per gate)

1. Pre-registration document (hypotheses, primary endpoint, thresholds,
   margins, seed counts, task parameters ranges) with hash + date,
   created before training.
2. Environment manifests for every number (Section 5.3).
3. Per-seed results tables, including failures/divergences/exclusions.
4. Pareto frontiers (quality vs cost) per task, not just operating points.
5. Wake-fraction evidence: p distributions, p vs event rate, p response
   to shift, wake precision/recall.
6. Overhead breakdown vs the break-even equation with measured terms.
7. Ablation and control results (random-wake, oracle-wake, no-sparsity,
   dense-predictor, persistence).
8. Statistical analysis: paired CIs, non-inferiority tests, corrections
   applied, selection denominator (candidates × sealed queries).
9. Protocol deviations list — everything that did not go as
   pre-registered, however small. An empty deviations list is itself
   suspicious and should be questioned.
10. Validator recommendation: PASS / FAIL / INCONCLUSIVE / VOID per claim
    (H1–H5 separately), with the single strongest piece of evidence
    against the architecture stated first.

---

## 10. Biggest methodology risks (ranked)

1. **Implementation asymmetry masquerading as architecture.** Sparse
   event-driven code in NumPy vs dense PyTorch (or the reverse) can
   manufacture or erase a 2× difference without the mechanism mattering.
   This is the most likely way this project fools itself. Mitigation:
   implementation parity for gate numbers (4.3), overhead breakdown (5.1).
2. **Task-family selection bias.** T1 is designed where RIU should win;
   if the whole suite is chosen by people who want RIU to win, PASS means
   little. Mitigation: dense task where RIU should lose, shift splits,
   sealed rotation with a novel family per gate, human approval of the
   suite in Phase 0 — now, before results exist.
3. **Timing noise vs effect size.** Prototype-scale CPU timings on shared
   runners can swamp real effects. Mitigation: pinned machine for gate
   timing, ABBA interleaving, distributions not points, PASS bar set at
   2×/CI>1.5× rather than chasing 1.2×.
4. **Adaptive overfitting across generations.** Each generation selected
   on the same benchmark inflates scores without improving the
   architecture (H6 null). Mitigation: sealed one-shot procedure, query
   budget, denominator reporting, complexity penalty.
5. **Threshold tuning as hidden per-task engineering.** Wake thresholds
   tuned per task can simulate generality. Mitigation: fixed threshold
   rule preferred; per-task tuning disclosed, penalized, and counted in
   the hyperparameter budget.
6. **Baseline quality.** An under-tuned or incorrectly implemented
   GRU/DeltaNet/SSM baseline manufactures a win. Mitigation: equal tuning
   budgets, verified-or-labeled implementations, persistence controls.
7. **Silent-failure shift behavior missed by average metrics.** Mean
   accuracy can look fine while the gate sleeps through regime change.
   Mitigation: mandatory p-response-to-shift evidence (K3).
8. **Same-family validator.** Procedural independence only. Mitigation:
   pre-registration, hash commitments, frozen candidates, human gate,
   deviations list. Residual risk remains and should be stated in every
   gate packet.

---

## 11. Phase 0 gate mapping

| Phase 0 gate item | This report's contribution | Still needed |
|---|---|---|
| Prior-art research | — (other agents) | — |
| Mathematical hypotheses defined | H1–H6 stated falsifiably (Section 1) | Mechanism-level hypotheses from Mathematical Inventor, mapped to H1–H5 |
| Existing competitors identified | Baseline set defined (4.1) | Prior-art confirmation of closest competitors |
| Novelty claims independently reviewed | Ablation/control design that tests whether the constraint itself contributes (2, 4.1) | Adversarial review |
| CPU feasibility verified | Measurement protocol defined; explicitly **not** verified by theory (5.5) | Human approval of protocol; actual verification is a Gen 000 result |
| Evaluation methodology approved | This document | **Human approval of thresholds/margins in Section 8 — the decision this report asks for** |
| Human approval received | Decision rule prepared (8.4) | Human |

**Open choices for the human (Phase 0):**
(a) Approve or amend Section 8 thresholds (2× PASS bar, 1.25× kill line,
2 pp non-inferiority margin, p ≤ 0.3, shift tolerance 5 pp).
(b) Gate timing on pinned VM vs GitHub Actions only (validator recommends
pinned machine; Actions = CI).
(c) Implementation-parity framework choice (all-PyTorch-CPU vs all-NumPy)
— affects what "sparsity" can even mean in code.
(d) T3 dense corpus choice.
(e) Whether H4 local learning is a Gen 000 requirement or a separable
track (validator recommends separable).

No training should start until (a)–(c) are decided and the
pre-registration (Section 9, item 1) is written and hashed.
