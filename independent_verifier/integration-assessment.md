# A7-RSI: integration assessment and verifier protocol

Status: research proposal, not an implementation or a claim of a new architecture. This review covers two representative projects, not every project worldwide.

## Comparison

A7-RSI targets a fundamentally new AI architecture under CPU-only, $0 and no-pretrained-model constraints. Its README reports no fundamental architecture discovered, Stage 2 NO-GO, and no training or prototype started. It already specifies independent review, retained failures, shifted-distribution tests and human approval.

Darwin Godel Machine (DGM) has an implemented coding-agent loop: it modifies agent code and validates changes on coding benchmarks, exploring an archive of agents. This is more mature for coding-agent experiments, not evidence that it has invented a new model architecture. Its documented setup asks for OpenAI and Anthropic API keys and Docker, so it is not a drop-in fit for A7's current constraints.

Self-Improving Coding Agent (SICA) evaluates an agent, archives results, modifies its own code and repeats. It provides a concrete baseline-and-iteration workflow, but improves a coding agent rather than proving fundamental architectural novelty. Its documented quickstart uses Docker.

Verdict: DGM and SICA are more developed as runnable coding-agent experiments. A7 is an earlier-stage architecture research program with different goals. There is no common benchmark here to establish which is universally better. Combining ideas can improve the research process; it does not by itself create a novel architecture or prove recursive self-improvement.

## Proposed integration: workflow, not candidate architecture

Borrow DGM's branching archive and SICA's explicit evaluate/archive/iterate cycle as design patterns. Keep A7's independent verifier, prior-art and equivalence gates, sealed shifted-distribution tests, failure retention and human approval. Do not import their full runtimes, API dependencies or pretrained models under the current constraints. No third-party code is copied by this proposal.

Each proposed candidate should have an immutable ID, parent ID, change description, explicit mechanism and resource profile, prior-art references, decision status and falsification conditions. Record all candidates, including failed ones, and never silently overwrite results. Archive selection is a research-management tool, not evidence of novelty.

Before any run, the independent verifier should freeze the task definitions, development and sealed shifted-distribution splits, matching baselines, seeds, resource limits, metrics and acceptance thresholds. Candidate generation must not see sealed examples or feedback detailed enough to reconstruct them. Record revisions to the protocol separately.

Compare an unchanged baseline and each candidate under matched CPU, memory, time and task budgets. Report raw results, seeds, variation, CPU wall time and peak memory, not only aggregate scores or FLOPs. A candidate must pass the separately defined novelty/equivalence review as well as the pre-registered empirical criteria; a benchmark gain alone is insufficient.

Keep the current NO-GO: this note does not approve implementation, training, model use or publication, and it does not mark any gate as passed. A bounded prototype should start only after the defined research gates and human approval. The verifier should preserve the sealed data and independently record PASS, FAIL or UNRESOLVED with reasons.

## Sources and limits

A7-RSI README and generation_000/phase0/13-stage15-validator-formalization.md, as reviewed on 2026-12-20. DGM: https://github.com/jennyzzt/dgm and https://arxiv.org/abs/2505.22954. SICA: https://github.com/MaximeRobeyns/self_improving_coding_agent and https://arxiv.org/abs/2504.15228.

This is a design assessment based on the project documentation and papers, not a reproduced benchmark. No claim is made that this proposal is the best possible system or that these approaches are exhaustive.

## Concrete integration proposal

Goal: improve the research process by combining SICA's evaluate/archive/iterate discipline with DGM's branching archive, while retaining A7's independent verifier and separate novelty gate. This is a proposed experiment, not an implemented system or evidence of RSI.

### Components and boundaries

The proposal generator produces a bounded candidate: an immutable snapshot and manifest containing candidate and parent IDs, diff, hypothesis, mechanism, predicted failure modes, prior-art references, resource budget and seed. It may propose changes to the candidate or search policy, but cannot modify the verifier, frozen evaluation protocol, sealed data or archive history.

The orchestrator runs each candidate in an isolated, disposable environment without credentials or network by default. It records the exact snapshot, environment, resource usage, logs and result. The append-only archive retains failed, timed-out and rejected candidates as well as successes. Parent selection uses development/validation results only; branching explores more than one parent rather than silently overwriting a champion.

The independent verifier owns the tasks, split definitions, baselines, budgets, metrics and decision rules. It validates artifacts and replays evaluations independently. A human reviews the resulting report and any change to the verifier or protocol; a candidate cannot promote itself or gain access to sealed feedback.

### Controlled comparison

Pre-register four arms with the same candidate-generation method, number of evaluations, seeds and total compute budget: A, fixed baseline without self-modification; B, a linear SICA-style evaluate/archive/iterate loop; C, a DGM-style branching archive; D, the combined loop plus A7 verifier. If feasible, include a manual or random-search baseline. Record actual costs and failed runs, not just the best score.

Use development workloads to build candidates, validation across multiple regimes to select a single finalist, and a sealed shifted-distribution test for the independent verifier only. The previously reported Muse single-regime harness and Dot's exact graph-repair baselines are possible starting points, not independently verified results or proof of RSI. Reproduce them first; use persistence/EWMA for the former and full recomputation/exact heap for the latter. Treat the two tasks separately.

Proposed decision rule to freeze before running: across predeclared seeds, the combined arm must improve the primary validation metric by at least 5% over the strongest matched baseline, with an uncertainty interval excluding no improvement, and must not regress by more than 2% on any predeclared shifted-test metric. Define directions, aggregation, sample size and interval method in advance. If these criteria, reproducibility or the novelty/equivalence review fail, record FAIL or UNRESOLVED; do not call the result a new architecture.

### Stages and deliverables

Stage 1: Freeze a versioned protocol in independent_verifier: workload definitions, immutable split hashes, candidate budget, baselines, metrics, thresholds and reviewer. Resolve the current NO-GO gates before any prototype or training under that protocol.

Stage 2: Build a minimal runner and append-only lineage manifest in a review branch; test replay, failure retention, budget enforcement and verifier isolation using dummy candidates before real experiments. Keep raw results and environment records in experiment_results.

Stage 3: Run the four matched arms, select only on validation, then have the independent verifier assess the one frozen finalist on the sealed shift. Publish per-seed outcomes, uncertainty, resource use, failures, ablations and a PASS/FAIL/UNRESOLVED rationale. Human review precedes promotion or merge.

Stage 4: Separately document the candidate's actual mechanism and compare it with prior art and equivalent formulations. A workflow gain alone is not architectural novelty or recursive self-improvement.

Resource tracks: the repository currently states CPU-only, $0 and no pretrained models. Keep a constraint-compliant track for decisions against that specification. A separate GPU or other accelerator exploration is allowed by the user's instruction not to limit this work to CPU, but report its hardware, cost and dependencies separately; it cannot satisfy the existing CPU-only gate unless that specification is explicitly revised. Do not incur paid costs without authorization.

This design borrows concepts rather than copying third-party code. If code is later reused, review the applicable DGM Apache-2.0 and SICA MIT license and attribution obligations first. No performance improvement is claimed until independently reproduced.

## Candidate architecture hypothesis: evidence-gated dual-timescale learner

This is a testable candidate assembled from prior ideas, not a claim of a fundamentally new architecture. DGM and SICA motivate the outer search and archive; Irie et al. study a self-referential weight matrix; Andrychowicz et al. learn an optimizer. None establishes that this proposed combination achieves open-ended RSI.

Core: an encoder and predictor with slow parameters read the current observation and a small writable episodic state. A learned update controller receives permitted task feedback, prediction error and summary of the current state; it proposes a state change and a confidence gate. The gate can reject or bound that change. The state resets at episode boundaries, and the controller and slow parameters remain fixed within an evaluation episode. The predictor never receives sealed labels or verifier internals.

Outer loop: after an episode, an offline search proposes changes to the controller, slow parameters or state-update rule. Each proposal is a separate immutable candidate with a parent and falsifiable hypothesis. A SICA-like evaluate/archive/iterate cycle and a DGM-like branching archive explore several lineages. The independent A7 verifier, not the candidate, applies the frozen protocol. Only development and validation signals guide parent selection; human review and a fresh verifier decision govern any promotion.

Hypothesis: bounded, evidence-gated fast state updates may adapt to changing task regimes while a stable slow core limits forgetting. This could fail through poor calibration, state saturation, overfitting or leakage. A self-modifying rule is not assumed to be safer or better merely because it changes itself. Define the state size, update norm, episode length, reset policy and resource limits before evaluation.

For the orchestration ablation above, all arms use the same independent verifier. Arm C uses a branching archive with a fixed parent-selection rule; D adds an explicit evaluate/archive/iterate cycle with validation-guided branch selection. Freeze the operators and budgets before comparing them so the difference is attributable.

Architecture test: train from scratch on the same multi-regime development tasks and compare the candidate against a non-adaptive predictor, a fixed-rule adaptive-state baseline, a matched learned-optimizer baseline and, where feasible, an SRWM implementation. Match parameter counts as closely as practical, training examples and compute; report discrepancies. Ablate the gate, writable state and outer branching separately. Measure held-out prediction loss, adaptation speed after a regime change, retention on earlier regimes, update stability, wall time and memory across seeds. Freeze one finalist on validation before a sealed, shifted-regime test.

Falsification: reject the architecture hypothesis if the pre-registered performance and no-regression criteria are not met against the strongest relevant baseline, if results cannot be independently replayed, or if the core reduces to an equivalent known method under the prior-art review. A positive task result alone establishes neither architectural novelty nor recursive self-improvement.

Additional primary references: Kazuki Irie, Imanol Schlag, Robert Csordas and Jurgen Schmidhuber, A Modern Self-Referential Weight Matrix That Learns to Modify Itself (2022), https://arxiv.org/abs/2202.05780; Marcin Andrychowicz et al., Learning to learn by gradient descent by gradient descent (2016), https://arxiv.org/abs/1606.04474. Review these and additional relevant prior art in full before any novelty claim or code reuse.
