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
