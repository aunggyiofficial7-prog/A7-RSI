# A7-RSI — New Architecture Research

Private research repository. Goal: invent a genuinely new AI architecture,
not optimize or recombine existing ones. Success is not assumed; research
results decide the architecture.

## Status: Stage 1 complete, Stage 1.5 in progress

- Fundamental architecture discovered: **NO**.
- User standard (2026-12-19): fundamental novelty primary; a candidate
  proven equivalent to an existing mechanism is archived even if faster.
  CPU efficiency is a constraint. Recombination does not count.
- C01 predictive-residual RIU: ARCHIVED (novelty rejected; DiffPC,
  Delta Networks, Titans, Trimpe prior art).
- C02 two-state bounded correction: KILLED by adversarial equivalence
  audit (error-feedback/DPCM, Gilbert & Tan 1991 MOAS, scalar AR(2));
  erratum on sequence-level transmission included in discussion summary.
- Stage 1 gap matrix + adversarial impossibility review complete; no
  property admitted to Stage 2, no concrete survivor property P named.
  P1 dormant recovery HOLD, P2 credit assignment THEORY ONLY,
  P3 rejected as stated, P4 killed as stated, P6 HOLD.
- Stage 2 Inventor: NO-GO. Training/prototype: NOT STARTED.
- CPU-only, $0 budget, no pretrained models. See `generation_000/phase0/`.

## Research Gate (7 items)

- [~] Prior-art research
- [~] Mathematical hypotheses defined
- [x] Existing competitors identified
- [~] Novelty claims independently reviewed (fails as originally written)
- [ ] CPU feasibility verified
- [ ] Evaluation methodology approved
- [ ] Human approval received

## Structure

- `generation_000/` — charter + Phase 0 reports (including negative results)
- `architecture_search/` — candidate mechanisms (Phase 1+)
- `learning_algorithms/` — learning rule research
- `sealed_benchmarks/` — verifier-only; candidates never see these
- `evolutionary_memory/` — successes AND failures, never deleted
- `experiment_results/` — measured results with seeds and variance
- `independent_verifier/` — validation protocol and decision rules

## Rules

- Failed experiments are kept and reported, never deleted or renamed.
- A generation is accepted only after independent verification and human
  approval. Nothing is published without the owner's explicit go-ahead.
- Metrics are measured CPU wall-clock and memory, not FLOPs alone.
- Every claim needs a shifted-distribution split, not only recurring tasks.
