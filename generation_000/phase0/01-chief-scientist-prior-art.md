# Agent 01 — Chief Scientist: Prior-Art & Competitor Report (Phase 0)

Date: 2026-12-19. Scope: Phase 0 only. No training, no code, no GitHub actions.
Read first: `GENERATION-000-CHARTER.md`. Other agents' phase0 files not read.

Proposal under review: Predictive Residual Intelligence / RIU —
ŝ(t+1)=P(s_t), r=E(x_{t+1})−ŝ, s'=ŝ+G(r)⊙C(r); event-driven sparse compute;
CPU-native; local residual learning; plus an RSI agent loop.
Charter's constrained version (RIU v0): per-unit cheap local predictor of its
own next value, wake only when |r| exceeds own threshold, residual-only
inter-unit communication, correction only on woken units, local learning vs
BPTT control, CPU wall-clock metric.

## Executive verdict

Every ingredient of the proposal already exists in published work, several of
them combined in single papers. The unconstrained equation is, as the charter
states, a reparameterization of a gated RNN. No defensible novelty claim
exists yet. What remains is at most a specific combination + constraint set +
measurement regime that I did not find in the sources retrieved below — that
is a hypothesis to test, not an invention to claim. Details and sources follow.

## 1. Predictive coding networks

What exists: Rao & Ballard (1999) — feedback connections carry predictions of
lower-level activity, feedforward connections carry residual errors between
prediction and actual activity; hierarchical network learned simple-cell-like
receptive fields from natural images.
Source: https://awspntest.apa.org/record/1999-11333-002

Modern review: predictive coding postulates the core function is minimizing
prediction errors w.r.t. a generative model; errors signal mismatch between
predicted and received input.
Source: https://arxiv.org/html/2107.12979v4

Local learning: Whittington & Bogacz (2017) — a predictive-coding network
performs supervised learning autonomously with only simple local Hebbian
plasticity, and for certain parameters its weight change converges to
backpropagation's.
Source: https://pubmed.ncbi.nlm.nih.gov/28333583/

Deep recurrent version: PredNet (Lotter et al., ICLR 2017) — each layer makes
local predictions and only forwards deviations from those predictions to
subsequent layers; recurrent representation layer generates prediction Â of
next-frame input A, error E=A−Â is passed on.
Source: http://arxiv.org/pdf/1605.08104v1

Closeness to RIU: VERY HIGH on mechanism (predict → residual → correct),
HIGH on local learning. This is the direct ancestor of the proposal equation.
Remaining difference: classic PC predicts another layer's / the input's
activity (hierarchical, spatial), and inference iterates to settle; RIU v0
proposes each unit predicts its OWN next temporal state with structurally
cheap dynamics and wakes on threshold. PredNet already does temporal
next-frame prediction with error forwarding, but with dense ConvLSTM compute
every step — no threshold wake, no sparse-skip compute claim.

## 2. Sparse coding / sparse predictive coding

What exists: Olshausen & Field (1996) — maximize sparseness of representation;
network learning sparse codes of natural scenes develops V1-like receptive
fields. Objective = reconstruction error + activity cost favouring fewest
active coefficients.
Sources: https://pubmed.ncbi.nlm.nih.gov/16754394 ,
http://agl.cs.unm.edu/~williams/cs591/olshausen96.pdf

Sparse/predictive coding unified: Lian & Burkitt (2025) reconcile sparse and
predictive coding into a learning framework with predictive structure and
sparse responses ("sparse/predictive coding"), Hebbian learning + homeostasis.
Source: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013059

2-layer sparse predictive coding (Boutin et al. 2020): SPC layer as building
block, top-down feedback transfers prediction error between layers, lower
prediction error and faster convergence vs hierarchical Lasso.
Source: https://laurentperrinet.github.io/publication/boutin-franciosini-ruffier-perrinet-20-feedback/boutin-franciosini-ruffier-perrinet-20-feedback.pdf

Closeness: HIGH on "sparse + predictive" as a named, published combination —
the phrase itself is prior art. Remaining difference: these are mostly
representation/inference models (vision, two-layer), sparsity is in the code
(few active coefficients), not necessarily in skipped computation over time;
RIU v0's sparsity is temporal/computational (units sleep, compute skipped).
That distinction is real but narrow, and §6 below closes much of it.

## 3. DeltaNet / gated delta rule

What exists: DeltaNet replaces additive memory writes with the delta rule —
writing only the residual between incoming value and what fixed-size memory
already predicts for that key, reducing interference. Gated DeltaNet (Yang,
Kautz, Hatamizadeh, ICLR 2025) adds gating for rapid memory erasure; delta
rule for targeted updates; surpasses Mamba2/DeltaNet on language modelling,
retrieval, long-context benchmarks per authors.
Sources: https://arxiv.org/pdf/2412.06464 ,
https://arxiv.org/html/2607.07953 (residual-write description)

Closeness: HIGH on "update = gated correction of a prediction residual in a
persistent recurrent state, no attention matrix, linear time". This is the
closest modern sequence-model kin and a mandatory baseline.
Remaining difference: DeltaNet's residual is in key-value associative memory
space, computed densely every token with hardware-parallel chunkwise
algorithms (GPU-oriented); no threshold wake / skipped compute, no local
learning rule claim, state is a matrix memory not partitioned self-predicting
units. RIU v0 would need to beat it on CPU wall-clock at matched quality —
a high bar, since DeltaNet-family models are already strong and efficient.

## 4. Mamba / SSM, RWKV (efficient recurrent sequence models)

Mamba (Gu & Dao 2023): selective SSM — parameters are functions of input,
model selectively propagates or forgets along sequence; no attention or MLP
blocks; linear scaling, 5× inference throughput vs Transformers (authors'
claim), constant-time autoregressive step.
Source: https://arxiv.org/abs/2312.00752?context=cs

RWKV (Peng et al. 2023): linear attention, formulable as Transformer for
training or RNN for inference, constant compute/memory per inference step,
scaled to 14B, on par with similar-size Transformers (authors' claim).
Source: https://arxiv.org/abs/2305.13048v1

Closeness: MEDIUM mechanism, HIGH as competitors. They already deliver
"no attention matrix, persistent state, linear/constant per-step cost" at
scale. Remaining difference: dense compute every step, input-dependent gating
rather than prediction-error thresholding, trained by backprop, GPU-first
kernels. Any RIU efficiency claim must be measured against these (or their
small CPU-feasible analogues), not only against Transformers/GRU.

## 5. Titans / TTT — test-time memory and surprise

Titans (Behrouz et al. 2024/NeurIPS 2025): neural long-term memory module
learns to memorize at test time; memory adaptively memorizes tokens that are
more surprising or near surprising tokens; surprise = gradient of associative
loss ‖M(k)−v‖², with momentum and weight-decay forgetting gate; scales beyond
2M context in needle-in-haystack per authors.
Sources: https://arxiv.org/abs/2501.00663?context=cs.AI ,
https://research.google/blog/titans-miras-helping-ai-have-long-term-memory

TTT layers (Sun et al. 2024): hidden state is itself a model; update rule is a
gradient step on self-supervised loss, even at test time; linear complexity.
Source: https://arxiv.org/html/2407.04620v4/

Closeness: HIGH on "surprise/prediction-error drives what gets written to
persistent memory; local gradient update at inference". Titans' surprise
metric is functionally RIU's |r| used as a write gate, already published and
scaled. Remaining difference: Titans/TTT update dense memory weights every
token (gradient step), usually alongside attention; no sleeping units, no
skipped-compute accounting, no CPU-native design. But they remove any claim
that "error-gated memory update" itself is new.

## 6. Event-driven / spiking / delta RNNs — the compute claim

Delta Networks (Neil et al., ICML 2017): each neuron transmits its value only
when change in activation exceeds a threshold; computations skipped where
inputs do not change; 9× cost reduction on TIDIGITS, 5.7× on WSJ speech, 100×
RNN cost reduction on driving dataset, negligible accuracy loss (authors).
Source: https://arxiv.org/pdf/1612.05571

Note the implicit predictor: hold last transmitted value (P(s)=s), residual =
change since last transmission, wake iff |Δ|>Θ. That is RIU v0 with the
cheapest possible predictor, published in 2017 with measured speedups.

DeltaRNN accelerator (2018): updates neuron output only when activation
changes by more than delta threshold; 5.7× speedup vs conventional RNN update
on FPGA via sparsity + zero-skipping.
Source: https://www.research-collection.ethz.ch/items/03574185-10ae-4cbb-ad72-e638e9164963

Temporally sparse BPTT (Chen et al., AAAI 2024): Delta RNN skips hidden-state
updates of neurons whose activation change is below threshold; ~80% matrix
operation reduction in training a Delta LSTM, 2–10× simulated speedup.
Source: https://arxiv.org/abs/2312.09391

Difference Predictive Coding / DiffPC (Karlsson et al., ICLR 2026):
predictive-coding networks as local-learning alternative to backpropagation,
layers communicate residual errors; DiffPC replaces dense messages with
sparse ternary spikes, adaptive threshold schedules for event-driven
operation, >100× reduction in data movement vs standard predictive coding,
competitive MNIST/Fashion-MNIST and above backprop baseline on CIFAR-10
(authors' claims). Spike emitted only if difference exceeds threshold.
Source: https://proceedings.iclr.cc/paper_files/paper/2026/file/aa31dc84098add7dd2ffdd20646f2043-Paper-Conference.pdf

Closeness: VERY HIGH. DiffPC combines predictive coding + residual-only
communication + local learning + threshold event-driven sparse messages in
one published system. Delta Networks combine threshold wake + skipped compute
+ measured speedup in recurrent sequence models.
Remaining difference: DiffPC targets spiking/neuromorphic classification
training, layerwise prediction of activity, ternary spike messages; Delta
Networks use hold-last-value prediction inside conventional GRU/LSTM cells,
not learned per-unit self-prediction, and are an execution optimization of
existing RNNs rather than a new unit dynamics. RIU v0's possible residue:
learned cheap per-unit temporal self-predictor (better than hold-last-value)
as the native dynamics of a persistent-state sequence model, with wake
fraction and CPU wall-clock as first-class metrics. Whether a learned
predictor beats hold-last-value enough to pay for itself is exactly what our
Delta Intelligence failure (rel-MSE 0.97 on frozen Qwen latent deltas) warns
against assuming.

## 7. Conditional computation / MoE

Shazeer et al. (2017): conditional computation — parts of network active per
example; sparsely-gated MoE, trainable gating network selects sparse
combination of experts per example; >1000× capacity improvement claim.
Source: https://arxiv.org/abs/1701.06538?ref=cloudaiapp.dev

Closeness: MEDIUM. "Only part of the network computes" is old; but MoE routing
is input-driven expert selection, dense within chosen experts, GPU-cluster
oriented, no prediction residual. Remaining difference: RIU wake signal is
own prediction error over time, not a learned router over experts. This is a
genuine mechanistic distinction, though conditional computation as a principle
cannot be claimed.

## 8. RSI claim: NAS / AutoML / Darwin Gödel Machine / AlphaEvolve

DARTS (Liu et al. 2019): architecture search formulated differentiably;
discovers convolutional and recurrent architectures by gradient descent,
orders of magnitude faster than evolution/RL NAS (authors).
Source: https://arxiv.org/pdf/1806.09055.pdf?ref=https

Darwin Gödel Machine (Zhang et al. 2025): self-improving system iteratively
modifies its own code, empirically validates each change on coding
benchmarks, maintains archive of generated agents; SWE-bench 20.0%→50.0%,
Polyglot 14.2%→30.7% (authors), with sandboxing/human oversight. Foundation
model frozen; it improves agent code, not its own neural architecture.
Source: https://arxiv.org/abs/2505.22954v1

AlphaEvolve (Novikov et al., DeepMind 2025): evolutionary coding agent,
LLM pipeline improves algorithm code with evaluator feedback; discovered
48-multiplication 4×4 complex matrix algorithm improving on Strassen in that
setting, optimized Google infrastructure components (authors).
Source: https://ar5iv.labs.arxiv.org/html/2506.13131

Closeness: the proposed 4-agent loop (propose → build → benchmark → judge →
archive generations) is squarely inside this published family. DGM already
does self-modification + empirical validation + archive; AlphaEvolve already
does LLM-evolution + automatic evaluator + discovery. Remaining difference:
none at the loop level. A7 RSI would differ only in target domain (neural
architecture mechanism, CPU-only, sealed benchmarks, complexity penalty) —
an application choice, not a new RSI mechanism. And per charter: external
Muse agents doing the proposing is automated architecture search, not the
system improving itself.

## 9. Competitor map (summary)

| Competitor | Already has | RIU residue vs it |
|---|---|---|
| Predictive coding (Rao&Ballard; Whittington&Bogacz; PredNet) | predict/residual/correct, local learning, temporal error forwarding | per-unit self-prediction + threshold sleep |
| Sparse/predictive coding | sparse + predictive named combination | temporal compute sparsity vs code sparsity |
| DeltaNet/Gated DeltaNet | gated residual write to persistent state, no attention | threshold skip, CPU-first, local learning |
| Mamba / RWKV | linear-time recurrent LM at scale | error-driven wake vs dense step |
| Titans / TTT | surprise-gated test-time memory update | sleeping units, skipped compute accounting |
| Delta Networks / DeltaRNN | threshold wake, skipped compute, measured 5.7–100× | learned predictor vs hold-last-value |
| DiffPC (ICLR 2026) | PC + residual-only sparse event messages + local learning + threshold | sequence state units, CPU wall-clock, non-spiking |
| MoE conditional compute | sparse active subnetwork per input | wake by own error, not router |
| NAS/DGM/AlphaEvolve | propose-build-evaluate-archive loop, self-modification | domain choice only |

## 10. Required conclusions

(1) Single closest existing work: Difference Predictive Coding (DiffPC,
Karlsson, Fianda & Kämäräinen, ICLR 2026) — it already unifies predictive
coding, residual-only communication, local learning, adaptive-threshold
event-driven sparse messages, and measured communication reduction in one
system. Runner-up for the compute claim specifically: Delta Networks
(Neil et al. 2017), threshold-wake skipped computation in RNNs with measured
speedups. Between DiffPC and Delta Networks, nearly every RIU v0 ingredient
is covered; Titans covers surprise-gated memory writing at scale.

(2) One-sentence defensible difference: NONE YET for the proposal as written.
The strongest candidate statement, to be treated as a hypothesis and not a
novelty claim, is: "A persistent-state sequence model whose units each run a
structurally cheap learned predictor of their own next state, wake and
communicate only on thresholded prediction error, and are evaluated on CPU
wall-clock at matched quality against DeltaNet/GRU/Delta-RNN baselines
including distribution shift." I did not find that exact combination in the
sources retrieved, but a combination of published ingredients is not a new
mechanism, and absence in my search is not proof of absence in the literature.

(3) Phase 0 gate items (user's 7):
- [~] Prior-art research completed — this report covers the mandated areas
  with retrieved sources; not exhaustive (no patent search, no full-text
  review of every candidate, 2026 literature moving fast e.g. DiffPC/GDN-2).
  Mark as substantially done, not closed.
- [ ] Mathematical hypotheses defined — not mine; awaiting Mathematical
  Inventor. Charter constraints exist, formal hypotheses do not yet.
- [x] Existing competitors identified — yes, §9 map with sources.
- [ ] Novelty claims independently reviewed — no; requires Adversarial
  Researcher / Independent Validator. My verdict (no claim yet) is one view.
- [ ] CPU feasibility verified — no; no code run in Phase 0, and sparse-skip
  CPU wall-clock is precisely the unproven point (Delta Networks' gains were
  largely memory-access/hardware; CPU SIMD may erase them).
- [ ] Evaluation methodology approved — charter proposes tasks/baselines/kill
  criteria; not yet approved by user or validator.
- [ ] Human approval received — no.

Recommendation: do not name or claim a new architecture. Proceed in Phase 0
to formal hypotheses that state exactly how RIU v0 differs from DiffPC +
Delta Networks + Titans, or redesign the mechanism until that sentence is
easy to write. Training remains gated.
