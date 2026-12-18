# Phase 0 Synthesis + Reading List

Date: 2026-12-19. All 4 Phase 0 agents complete. No training done.
Reddit thread search: in progress via live browser (search engine returned
no direct Reddit threads; do not cite Reddit until threads are actually read).

## Reports
- 01 Chief Scientist (prior art): no defensible novelty claim yet.
  Closest: DiffPC (ICLR 2026), Delta Networks (Neil et al. 2017), Titans.
- 02 Mathematical Inventor: constrained RIU v0 formalized (diagonal/oscillator
  local predictor, fixed sparse random E, global fixed threshold tau,
  sparse graph degree 6, sleeping units discard residual). Key findings:
  deciding to sleep still costs Omega(D) prediction+residual every step;
  naive break-even vs GRU is vacuous (params ~1000x fewer) — the real claim
  is the accuracy-vs-wall-clock Pareto frontier. Competing mechanisms:
  A program-fragment rewriting units, B phase/oscillator units,
  C hyperdimensional binding state.
- 05 Independent Validator: task suite T1-T5 with pre-registered shifts,
  Pareto + iso-param/iso-state/iso-compute/iso-quality matching,
  implementation parity as gate rule, PASS = T1 iso-quality speedup >=2x
  (95% CI lower >1.5x), p<=0.3, wake-recall>=0.8, >=10 seeds sealed data.
  GitHub Actions for CI only; gate timing on pinned machine.
- 06 Adversarial: equation is notation not mechanism without constraints;
  expressivity-sparsity squeeze (p->1, dense correction, or accuracy death);
  4x claim assumes its answer. Probabilities: beat GRU sparse >=30% saving
  20-35%; beat DeltaNet-style 10-20%; dense+shift advantage 5-15%;
  novel-as-written peer claim <2%; constrained RIU publishable incremental
  novelty 10-20%; agent loop is RSI <1%.

## Gate status (7 items)
[x] Existing competitors identified
[~] Prior-art research (substantial, Reddit/community pass pending)
[~] Mathematical hypotheses defined (RIU v0 + A/B/C; thresholds unapproved)
[~] Novelty independently reviewed (Adversarial: fails as written,
    constrained version 10-20% incremental)
[ ] CPU feasibility verified (protocol defined, nothing measured yet)
[ ] Evaluation methodology approved (needs human approval of thresholds,
    timing machine, implementation-parity framework)
[ ] Human approval received

## Papers to read first (retrieved sources)
1. DiffPC — Difference Predictive Coding for Training Spiking Neural
   Networks, ICLR 2026. Sparse ternary spikes, adaptive threshold,
   >100x data-movement reduction vs standard predictive coding,
   MNIST 99.3%, Fashion-MNIST 89.6%, beats backprop baseline on CIFAR-10.
   https://proceedings.iclr.cc/paper_files/paper/2026/file/aa31dc84098add7dd2ffdd20646f2043-Paper-Conference.pdf
2. Delta Networks for Optimized Recurrent Network Computation,
   Neil et al., ICML 2017 (arXiv:1612.05571). Neuron transmits only when
   activation change exceeds threshold; 9x cost reduction TIDIGITS,
   up to 100x on driving RNN portion.
   http://arxiv.org/abs/1612.05571
3. Titans: Learning to Memorize at Test Time, NeurIPS 2025
   (arXiv:2501.00663). Surprise-gated neural long-term memory, momentum
   surprise, forgetting gate; beats Transformer/linear recurrent baselines
   on long-context recall.
   https://arxiv.org/html/2501.00663v1
4. Lian & Burkitt 2025, Relating sparse and predictive coding to divisive
   normalization, PLoS Comput Biol. Sparse/predictive coding is a named,
   published combination.
   https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013059
5. Predictive coding approximates backprop (local losses / equilibrium
   equivalence) — PC is mathematically close to backprop with local losses,
   which caps how "new" a PC-flavoured learning rule can claim to be.
   https://cgoemaere.github.io/2025-07-23-predictive-coding-local-losses/
6. Gated DeltaNet (Yang et al. 2024) reading note: delta rule surgically
   overwrites one key-value association; gating adds bulk forgetting;
   hybrids with sliding-window attention best overall. This is the
   baseline RIU must beat, and it is already in production models.
   https://alexchen.ai/blog/2026/gated-delta-networks/

## Recommendation — what to do next, in order
1. Do NOT start training, do NOT name/claim a new architecture, do NOT
   build the 6-agent RSI loop yet. Phase 0 gate is not passed.
2. Human decisions needed (Validator Section 8): approve PASS/FAIL
   thresholds, choose gate timing machine (this VM pinned vs GitHub
   Actions CI-only), choose implementation parity (all NumPy or all
   PyTorch CPU).
3. Pick ONE candidate to carry into Phase 1 math: constrained RIU v0,
   or competing mechanism A (program-fragment units — matches our own
   fragment experiment, recurring strength / shift weakness), or
   B (phase/oscillator units — analytic evolution over long gaps).
   Running all three dilutes the kill criteria.
4. Connect GitHub and create private A7-RSI repo; commit charter +
   Phase 0 reports as generation_000 record, including the negative
   novelty verdict. Failed/honest records are the asset.
5. Only after 2-4: Phase 1 mathematical mechanism + pre-registration
   hash, then Generation 000 prototype under Validator protocol.

## Reddit pass (read-only, 2026-12-19)
Expert consensus in r/MachineLearning threads: hybrid-first (delta-rule /
linear-attention / SSM state + some full attention + MoE), pure recurrent
compression struggles with exact retrieval/state tracking. Predictive
coding threads support local error-driven learning theory but show an
evidence gap at LLM scale; iterative settling may cost more than it saves.
Event-driven/spiking threads warn sparsity must survive kernels/hardware;
simulated events on dense hardware can be slower despite fewer FLOPs.
Useful leads: Gated DeltaNet explanation thread (Qwen3-Next/Kimi Linear),
Gated Relay Networks dual-lag delta memory (very recent, <=125M params,
self-reported, scale-unvalidated), Mamba empirical study via r/LocalLLaMA.
No thread validated a pure predictive-coding + event-driven sparse
Transformer replacement at scale. Hype threads (r/artificial sparse lookup
1,800x claim) treated as scrutiny prompts, not evidence.
Key threads:
- https://www.reddit.com/r/MachineLearning/comments/1avpf9n/r_can_predictive_coding_lives_up_to_its_promise/
- https://www.reddit.com/r/MachineLearning/comments/1on116n/p_explanation_of_gated_deltanet_qwen3next_and/
- https://www.reddit.com/r/MachineLearning/comments/1yn7b6i/gated_relay_networks_duallag_delta_rules_for/
- https://www.reddit.com/r/MachineLearning/comments/1spj2w4/what_are_the_future_prospects_of_spiking_neural/
- https://www.reddit.com/r/MachineLearning/comments/1ipvau4/d_whats_the_most_promising_successor_to_the/
