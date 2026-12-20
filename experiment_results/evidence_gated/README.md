# A7-RSI review: bounded evidence-gated dual-timescale learner
**Empirical decision: FAIL against the preregistered comparator.** The offline loop made a better forecaster than its own initialization, but not a better one than simple tuned alternatives. This is an experimental branch, not permission to change repository gates or claim RSI, novelty or Stage 2 success.

## Mechanism and evaluation
A two-weight linear encoder/predictor is fitted once on development-only noisy feedback. The predictor adds a writable scalar offset. After each forecast, the controller gets the permitted noisy residual, quality flag and current offset: update = sigmoid(a) × sigmoid(b·quality − c·error magnitude − d·state magnitude) × clipped residual. Writes and state are bounded and state resets per episode. The independent scorer alone uses each clean target. Across episodes, a seeded mutation-and-selection loop learned four fixed controller weights. B, C, D change the selection rule rather than the learner; L uses the same capacity, inputs, mutators and D search policy, but predicts a gain directly without the two-factor gate. A is the frozen starting point. The best fixed-rule EWMA selection also used the same data (24 grid trials); frozen/simple references did not spend search compute.

Data split: 54 episodes × 96 predictions each for dev and validation separately, 72 × 96 for shifted test. There are step, drift and burst regimes in each split. Shift changes offset range, drift, feedback corruption and flag reliability jointly; it cannot isolate individual shift causes. 'Return' measures reacquisition of a regime, not long-term memory. All streams and caps are defined in PROTOCOL.md and tasks.py. The sealed seed commitment is now disclosed for reproduction; do not reuse these shifted seeds for further tuning.

Independent means a separate verifier process and separately implemented aggregation/replay, **not** external authorship or a security sandbox. Search has no shifted seed argument and didn't materialize any shifted episodes. The verifier checks code/protocol, lineage, archive membership, selection, budgets and the seed commitment, replays all eight validation winners before opening the shifted seed file, then scores only the frozen D finalist, frozen controls and two frozen ablations. Numeric proposals cannot modify the learner or scorer through the proposal API. Exclusive archives and content addressing detect accidental edits and audited byte changes; they are not third-party escrow or WORM storage. No independent human has signed off.

## Results (clean-target MSE, lower is better)
| Arm | Validation | Shifted |
|---|---:|---:|
| A, frozen start | 0.34708 | 0.86521 |
| B, linear selection | 0.22970 | 0.75513 |
| C, fixed branching | 0.23228 | 0.74829 |
| D, validation-guided branching + gate | **0.23142** | **0.73761** |
| L, matched direct learned updater | **0.22100** | **0.67644** |
| Tuned fixed-rule EWMA | 0.22971 | 0.73063 |
| Bounded persistence | 0.32203 | 0.81066 |
| Slow/no-state | 0.91895 | 1.90135 |
| D with gate disabled, no retuning | not selected | 0.80546 |

D's winning branch was seed 43, generation 14, ID starting 455d2297cb52. D improved 33.32% versus its initialization on validation (selection-conditioned paired interval 28.86% to 37.21%), but was **4.71% worse** than L (paired relative *gain* interval −9.74% to −0.52%). On shift, D was **9.04% worse** on pooled MSE, **12.43% worse** on early adaptation and **11.93% worse** on return. All 12 preregistered shift comparisons against L missed the 2% non-regression bound; worst was drift early adaptation (+19.70% loss). Disabling the frozen gate made pooled shifted MSE worse, but its early adaptation and return improved. That ablation does not say the gate beats a tuned direct controller. B beat D on validation, and tuned EWMA beat it on both splits. This limited four-seed study cannot establish that branching generally helps.

All four D searches found candidates that beat the start: seed 41 g16 0.23415; seed 43 g14 0.23142; seed 47 g18 0.25176; seed 53 g16 0.24821. But **42 of 72** D mutations scored worse than the start. Across all 331 snapshots, zero numeric evaluation errors occurred; losing proposals were retained. At shift, D's gate was below 0.1 on 555/6912 steps, with 1130 tentative updates clipped and max |state| 4.0, max |write| 0.75 (floating-point tolerance). This confirms the gate operated, not that it was well calibrated.

## Resources and run history
Existing Linux x86-64 cloud CPU, AMD EPYC 7763, Python 3.12.16, no external credentials, packages, paid calls or accelerator. No GPU device or vendor runtime was exposed on this machine; GPU performance is unmeasured. Dev/validation charged 3,431,808 predictions (331 × 10,368), excluding the shared development-only 5,184-row closed-form fit. Search 15.36 s wall / 15.34 s user+system, 16,896 KiB process RSS high-water as logged per trial. Verifier 4.79 s wall / 4.79 s user+system, 20,048 KiB reported high-water; 41,472 validation replay predictions plus 69,120 shifted forecasts. Timing includes instrumentation and interpreter startup; RSS is process high-water, not individual candidate allocation. No per-candidate latency scalability or real-world deployment measured.

Preregistration commit d3476da48b1895c32a9f3420073d8b0d89c275f9. Before scoring, C rotation was clarified in PROTOCOL.md to match the fixed rule. An initial command failed because GNU time was absent; retry using shell time failed before the first candidate because platform.platform() invoked a subprocess forbidden by the offline guard. Replaced only platform logging with os.uname(); final pre-scoring code commit 6c4cd326862554d3254b7c0836f6b3f740b2015b. No scored run or shifted results existed before that fix. No retraining or tuning after opening the shift.

Eight dummy checks passed. An attempted exclusive overwrite of a copied archive entry was refused, and a deliberately edited copy was rejected by the verifier. Separate novelty/equivalence gate remains untested; in particular, the gated update is a product of sigmoids times a clipped residual, and the direct control uses a single sigmoid-equivalent gain (0.5 + 0.5 tanh). These are ordinary mechanisms; the evidence does not suggest replacing the direct control or overriding any existing NO-GO.

## Reproduce
Requires Python 3.12, a POSIX host with Python resource limits, and an empty results directory. No package install. In the checkout or review archive, from this experiment directory:

    export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C
    python3 test_smoke.py
    run=$(mktemp -d)
    python3 search.py "$run/train"
    python3 verify.py "$run/train" recorded/shift_seeds.json "$run/verified"
    python3 summarize.py "$run" "$run/tables"

Expected: 331 proposals, D winner starts 455d2297cb52, L wins comparison, empirical verdict FAIL. Replay tolerance is 1e-10 within a run; timings, RSS, output file hashes incorporating the resource ledger, and minor floating-point representation can vary by host. See recorded/generations.csv for every candidate per generation and seed; recorded/shift.csv for every gate metric and paired interval. The accompanying full review archive includes all content-addressed manifests, score events, and raw episode metrics under original_run/. Git patch is against upstream integration-assessment commit 60c8bdeb50a56f64793c7dead1eac437d15699ad. Nothing pushed or merged.
