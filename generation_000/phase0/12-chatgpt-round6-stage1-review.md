# ChatGPT Round 6 — Stage 1 review summary
Date: 2026-12-19. Chat: "AI Invention Ideas" https://chatgpt.com/c/6b2553d2-77dc-83ec-b377-7cedd74df5f7
Consultation only. No training, prototype, push, or Stage 2 started.
This is a summary of ChatGPT's assessment, not a user decision. Citations it named were not independently re-verified here except the information calculation below.

## Verdicts
- Stage 2 Inventor: NO-GO. None of the five Stage 1A survivors is admitted yet.
- P1 dormant-memory recovery: HOLD (demoted from its Round 5 priority). Correction to 1B: 2.848 bits is log guessing advantage; minimum Shannon mutual information under the stated uniform/list model is 0.9*log2(0.9/0.125)+0.1*log2(0.1/0.875)=2.25027 bits (Muse verified numerically). Also: "index/router/bandit" as a broad classification does not by itself prove mechanism equivalence.
- P3 continual stability+plasticity: REJECT AS STATED — task distribution/shared structure, memory in bits, forgetting allowance, task-id access unspecified; memory bounds for continual learning cited.
- P4 sparse topology zero dense scan: KILL AS STATED — Deep Rewiring / DEEP R (ICLR 2018) and SET already change topology without scanning all dormant connections (random regrowth); targeted-discovery guarantee would be a new, stronger claim.
- P2 credit assignment: THEORY REVIEW ONLY — most worth further theory, but heavy prior art (DFA, weight-transport-free feedback, local error signals, provably optimal modular learning, Akrout et al. ImageNet-scale). "Train deep net without backprop" is not a novelty claim.
- P6 online associative memory: HOLD — capacity/storage/write/retrieval/noise/interference unspecified; ordinary addressed memory + error-correcting codes must be beaten explicitly.

## Open slots (1B) reassessed
1. Local-objective composition: partially solved in special settings (modular/provably optimal methods); a new theorem must name which assumption it removes.
2. Approximate online credit: room for math optimization (UORO/KF-RTRL/OK-RTRL, optimal Kronecker-sum RTRL approx), hard to count as new architecture; RTRL family is on the kill-list.
3. Clue maintenance under shift: data-structure contribution possible; neural-architecture novelty must be shown separately.
4. Joint activity clustering: broad concept exists (conditional computation 2015, MoEfication); recombination risk high.
5. Non-gradient separation: hardest; SGD universality results mean "simulable by gradient methods" only kills a candidate if simulation cost/precision/memory are comparable.

## Concrete property P
ChatGPT states plainly it cannot yet name a P meeting the survivor discipline. Recommended axis to examine: Representation x Information Constraints (not because prior art is thin — it is not — but because feasibility/impossibility boundaries may be sharper). Example question: under what assumptions can a local module that does not know the downstream task preserve, in a bounded representation, the information later learning needs? Research question only, not an established survivor.

## Recommended next step (awaiting user decision)
Stage 1.5 Theoretical Feasibility Review, last iteration, 2 agents sequential:
1. Independent Validator — formalize mechanism equivalence (exact algebraic / reparameterization / renaming / recombination / cost-preserving reduction = KILL; materially costlier simulation = investigate; same broad purpose or terminology = insufficient to kill), resource accounting (state augmentation, precision, communication, memory traffic, latency), and whether a condition exists where existing P2/composition methods provably fail yet a solution is feasible.
2. Adversarial Researcher — receives only the formal problem statement + constraints (not Validator conclusions); verdict KNOWN / IMPOSSIBLE / UNRESOLVED with evidence. UNRESOLVED alone does not authorize an Inventor.
Stop rule: if Stage 1.5 yields no defined problem class + feasibility argument + meaningful separation, archive the learning-rule axis. Do not loop Stage 1 indefinitely.

## Self-deception warning
The novelty definition itself must be falsifiable: if every memory selection is "routing", every local update "Hebbian", every improvement signal "gradient estimation", no mechanism could ever pass. Equivalence levels must be separated (above) without lowering the user's standard.

## Probabilities / other
No calibrated numerical probability offered; inventor-now most likely rediscovers a known mechanism; fundamental mechanism chance very low; RSI evidence none. GitHub documentation push recommended only after review + explicit user approval, originals unedited with corrections as separate commits, README stating fundamental architecture discovered = NO. Training/prototype/server purchase: NO-GO, $0 kept.
