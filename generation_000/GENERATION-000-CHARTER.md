# A7 New Architecture — Generation 000 Charter

Date: 2026-12-19
Status: proposal reviewed, charter prepared. No code run yet, no GitHub repo created,
no agents launched. Building starts only on the user's go-ahead.

Input: user's "architecture အသစ်လိုချင်တယ်" + pasted proposal
(A7 AXIOM Predictive Residual Intelligence / A7 RSI Recursive Self-Improvement).

## 1. Honest verdict first

The goal is clear and legitimate: a genuinely new architecture, not a Transformer
optimization, not a Qwen modification, not a recombination with a new name.

But the proposal as written is not yet an architecture. It is a naming frame
around three old ideas:

1. Predictive residual update — predictive coding (Rao & Ballard 1999, Friston),
   residual learning, DeltaNet / gated delta rule, event-driven / spiking nets.
2. Sparse event-driven compute — Mixture-of-Experts routing, conditional
   computation, spiking neural networks.
3. RSI loop — Neural Architecture Search, AutoML, meta-learning, evolutionary
   computation, Goedel Machine / Darwin Goedel Machine, AlphaEvolve-style loops.

That does not kill it. It means novelty, if any, must come from a specific
constrained mechanism + measured results, not from the equations or the name.

Note: "AXIOM" is already the user's anime series name. Reusing it for the
architecture will confuse records. Recommend a separate codename (user picks).

## 2. The mathematical problem with the proposal

Proposal:

    s_hat(t+1) = P(s_t)
    r_t        = E(x_{t+1}) - s_hat(t+1)
    s_{t+1}    = s_hat(t+1) + G(r_t) * C(r_t)

If P, E, G, C are arbitrary neural networks, this is a reparameterization of
an ordinary gated RNN: any RNN update s' = F(s, x) can be rewritten in this
form by choosing P and C appropriately. A form that can express everything
predicts nothing and cannot be falsified.

Therefore the architecture only becomes a real candidate when we impose
constraints that ordinary RNNs/Transformers do not have, and then test whether
those constraints buy efficiency without losing capability.

## 3. The constrained mechanism worth testing (RIU v0)

Candidate: Sparse Predictive Residual Units.

Hard constraints (these ARE the architecture):

- State is partitioned into many small units. Each unit predicts its own next
  value with a CHEAP local predictor only (diagonal / low-rank / oscillator /
  copy-with-decay dynamics). No unit runs a full neural net every step.
- A unit "wakes" only when its prediction error |r| exceeds its own threshold.
  Sleeping units cost ~zero compute and send nothing.
- Communication between units happens only through residual events from woken
  units (sparse messages), never dense all-to-all every step.
- Correction C is applied only to woken units (top-k or thresholded), so
  correction cost scales with surprise, not with sequence length or state size.
- Learning rule candidate: local update from own prediction error
  (delta-rule style), tested against full backprop-through-time as a control.
  If local learning fails, that is a result, not a tuning problem to hide.
- No attention matrix. Persistent state. CPU-first: measure wall-clock and
  memory traffic, not only FLOPs.

Falsifiable claim:
"On streams where most of the state is predictable most of the time, RIU v0
matches a parameter-matched GRU / gated-linear-attention baseline's accuracy
at materially lower measured CPU cost, and degrades gracefully under
distribution shift (waking more units) instead of failing silently."

If it only wins on a task designed to flatter it and loses everywhere else,
the claim is dead and we record that.

## 4. Compute claim, checked

Proposal's 4.00x / 75% saving assumes: correction on 10% of state +
prediction/routing overhead 15%. That arithmetic is fine; the assumption is
the risk. Break-even condition:

    cost(P) + cost(G) + p * cost(C)  <  cost(full update)

- If predictor P is itself a large network, overhead eats the saving.
  P must be structurally cheap (constraint above), not just "smaller".
- p (fraction woken) is data-dependent. On dense, surprising input
  (e.g. natural language), p can approach 1 and RIU becomes full compute
  PLUS overhead — slower than baseline. Must be measured per task.
- Sparse operations on CPU often lose to dense SIMD even at fewer FLOPs
  (branching, gather/scatter, cache misses). Wall-clock on this VM's CPU
  is the metric; FLOPs are supporting evidence only.

## 5. Relation to our own previous results (do not repeat them)

- Delta Intelligence (2026-12-17): learned latent-delta prediction on frozen
  Qwen failed (rel-MSE 0.97 vs 1.0 cache-preserve); only error-aware selective
  recomputation worked. That tested bolting prediction onto a Transformer.
  RIU v0 differs: prediction is the native dynamics, trained from scratch.
  Related enough to be a warning, different enough to be testable.
- Program-fragment experiment (2026-12-18): learned memory raised recurring
  accuracy 37.5% -> 80.8% but shifted accuracy fell 28.3% -> 22.9%.
  Prediction-based systems win when the world repeats and can lose when it
  shifts. Every RIU test therefore needs a shifted split, not only recurring.

## 6. Generation 000 experiment (small, CPU-only, killable)

Baselines, parameter-matched and compute-matched, same training budget:
  a) GRU (classic gated RNN)
  b) Gated linear attention / DeltaNet-style recurrence (closest modern kin)
  c) Small Transformer (reference ceiling, not CPU-fair)
  d) RIU v0 (above), plus ablations: no-sparsity (all units wake),
     dense predictor (constraint removed) — to prove the constraint matters.

Tasks (chosen so RIU can win AND can lose):
  1. Sparse-event stream: mostly predictable state, rare meaningful changes.
     RIU should win on cost here. If it cannot win here, stop.
  2. Copy / recall over long gaps: tests persistent state + selective wake.
  3. Dense sequence task (small character-level text or equivalent):
     RIU may lose; measure how badly and what p (wake fraction) becomes.
  4. Shifted versions of 1-3: distribution change mid-stream; measure
     accuracy drop and whether wake fraction rises (graceful) or not (blind).

Metrics: accuracy/loss, measured CPU wall-clock per step, peak memory,
wake fraction p over time, energy proxy (time x threads), params.
Multiple seeds; report spread, not best run.

Kill criteria (decided before running):
  - RIU v0 does not beat GRU on task 1 cost at matched accuracy -> kill or
    redesign mechanism, do not scale up.
  - Wake fraction p ~ 1 on all tasks -> sparsity claim dead.
  - Local learning rule far below BPTT control with no cost advantage ->
    drop local-learning claim, keep architecture claim separate.
  - Wins only after per-task threshold tuning -> not an architecture, a hack.

## 7. RSI loop, made honest

The 4-agent loop (Architect / Builder / Optimizer / Judge) is external
AI-assisted research. It becomes evidence toward RSI only when the system
itself, not Muse agents, proposes and validates mechanism changes.
Until then, call it what it is: automated architecture search with a verifier.

Guardrails so the loop cannot fool us:
- Sealed benchmarks: Judge's test tasks are generated/held out AFTER a
  candidate is frozen; Architect/Builder never see them.
- Complexity penalty: a generation must win after penalizing params, code
  size, and per-task special-casing. Bigger is not better by default.
- Shift tests mandatory in every generation (see fragment experiment).
- Failed generations are kept and reported, never deleted or renamed.
- Human gate: no generation is "accepted" and nothing is published or
  pushed to GitHub without the user's explicit go-ahead.
- One variable per generation where possible; otherwise we learn nothing
  about what caused the change.

## 8. Sequencing (instead of 4 agents building in parallel now)

1. Prior-art check on the constrained RIU v0 mechanism specifically
   (predictive coding nets, sparse predictive coding, event-driven RNNs,
   DeltaNet, Titans-style memory) — find the closest existing thing and
   state the difference in one sentence, or admit there is none.
2. Generation 000 prototype + baselines on CPU (this VM: 4 cores, no GPU,
   no PyTorch installed yet — numpy prototype or install decision needed).
3. Only if Gen 000 survives its kill criteria: set up the generation loop,
   repo structure, and agent roles around a mechanism that earned it.

## 9. Open choices for the user

- Codename (not AXIOM — already the anime).
- Start with prior-art check, Gen 000 prototype, or both in parallel.
- GitHub repo: create now or after Gen 000 survives (needs account/access).
- Does this replace the GLM-5.3 fine-tune track, or run beside it?
  (Fine-tune = usable model soon. New architecture = research, uncertain.)
