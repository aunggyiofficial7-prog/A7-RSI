# Gemini discussion summary (2026-12-19)
Chat: "AI Architecture Kill-Test" https://gemini.google.com/app/dad41033c243795a
Summary, not transcript. Gemini's assessment, not proven results.

- Math: M(d) exactness is correct (convex-combination argument for
  k>=3), but it is Gilbert & Tan 1991 maximal output admissible set
  O_inf computed on a 2x2 companion matrix. Not novelty.
- A. Cannot give a one-line difference from prior art. Closest:
  exact O_inf bound + greedy 1-coordinate partial reset event rule.
  Proven: bound exactness, sparsity-optimal choice. Unproven: any
  learning/generalization/CPU advantage over event-triggered/sigma-delta.
- B. Deadliest doubt: #4 CPU routing/branching overhead (performance
  kill; dense SIMD likely beats per-unit branching, 20% target
  "extremely unlikely" in Gemini's judgement). #1+#5 novelty kill
  (polytopic set invariance + second-order sigma-delta). #2 premature
  to design before novelty/speedup settled. #3 beta edges manageable
  via reparameterization beta=sigmoid(theta).
- C. No new mechanism to propose; will not invent one. Pivot advice:
  abandon scalar/float-level event sparsity on CPU; block-structured /
  cache-line-aligned sparsity or integer/bit-level ops (LUT/popcount/
  ternary) are what actually speed up CPU, but BitNet/LUT networks/
  block-sparse RNNs are prior art. Must choose novelty vs practical
  speedup first.
- D. Sequential, not parallel agents: paper/math prior-art check,
  then tiny CPU microbenchmark (N=1024 units, dense vectorized vs
  M(d)+partial branching, 10k steps). If not faster, NO-GO before
  accuracy testing.
- Decision: ChatGPT mechanism NO-GO as main invention, limited
  kill-test only; RIU NO-GO as decided; sequential kill-test first.

## Round 2 (cross-pollinated with ChatGPT Round 3)
- Gemini accepts parity objection: equivalence audit first (single
  adversarial agent), microbenchmark HOLD. If later: parity-locked
  compiled kernels both sides, branchless form, no-op control.
- Novelty + >=20% CPU speedup together: unproven, practically
  near-zero at $0 in its judgement; abandon pure novelty or rescope
  to systems/algorithmic recombination for a CPU regime.
- Candidate search: constraint-first pruning, axis decomposition
  (vary two of unit/update/learning), negative-space candidates.
  Prior-art thickness: unit thickest, update second, learning rule
  thinnest (hardware-in-the-loop / compute-budgeted non-gradient
  credit assignment), but thinnest != proven.
- One user decision: keep "zero-prior-art invention" goal, or switch
  to "CPU-native mechanism hypothesis, prior art OK if empirical
  latency/accuracy trade-off proven".

## Round 3 (after C02 KILL audit)
- Accepts KILL. Caveats: superset/3x claims need line-by-line proof
  in archive note; scope boundary single-unit/first-coordinate readout.
- Step 0: lock learning-rule axis, unit/update minimal fixed;
  forbidden-equivalence kill-list (BP/BPTT/RTRL, STE/surrogate,
  Hebbian/Oja/STDP/PC/local error-feedback, ES/zeroth-order);
  one negative-space spec question.
- Cannot name a missing property; will not invent one.
- Push now as tagged archive/kill-record with caveats labelled,
  not as impossibility proof.

## Round 4 (Stage 1 results)
- No unconditional winner among P1/P3/P4/P2/P6. P1 conditional/at-risk,
  P2 unproven slot, P3/P4/P6 weak/high-risk (dense prior art).
- Stage 2 Inventor HOLD; one narrowed Stage 1 refutation pass on
  open slots (clue-maintenance total-cost separation, non-gradient
  update separation). If all slots reduce, pause/archive novelty track.
- Cannot name concrete P. Push Stage 1 snapshot provisional tag only.
