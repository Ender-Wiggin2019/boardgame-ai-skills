# Cross-Game Engineering Invariants

These ten hard-won invariants apply across almost every board and card game AI project. Treat them as default constraints unless strong empirical evidence in your specific game proves otherwise.

---

## 1. Fidelity Beats Speed—Always
A simulator that is 30× faster with 98% agreement on random states will still fail on expert states, where rare card synergies, continuous rule layers, and endgame edge cases concentrate. Even 5% per-turn rule drift compounds into 15–20+ points of score error, completely drowning out genuine +3–5 point strategy improvements.
- **Rule**: Establish an authoritative oracle first. Verify byte/command parity on random states AND re-verify on strong-policy trajectories once an early agent learns to play well.

## 2. Speed Beats Cleverness (Once Fidelity Is Secured)
After correctness is locked, raw self-play / rollout throughput (games/min or decisions/sec) is almost always the #1 driver of strength—often outperforming a dozen sophisticated RL tweaks combined.
- **Rule**: Put neural inference on batched GPU from Day 1. Profile where wall-clock time goes (`simulation` vs `encoding` vs `IPC/GIL` vs `GPU`). Move hot simulation loops to Rust/C++ as soon as CPU becomes the bottleneck.

## 3. Do Not Mistake Slow Wall-Clock Progress for a True Plateau
Progress plotted per-iteration naturally shows diminishing returns. Slow engines fool teams into concluding "the method has plateaued" and chasing complex league/shaping hacks when the same simple recipe simply needed 5×–10× more iterations.
- **Rule**: Accelerate throughput first; diagnose representation bottlenecks second; add algorithmic complexity last.

## 4. Lossless Atomic Entity Tables + Raw Skip First—Zero Handcrafted Strategic Features
In multi-entity board and Eurogames, a **lossless Atomic Entity Table** (1 row per individual slot, edge/link, market cell, card, player, objective, and clock row) + **1–2 layers of compact global Self-Attention (`d=64–128`)** fused with a **direct `asinh(x)` raw linear skip** (`~1.5M–3M` params) reliably outperforms compressed city-level GNNs + 800-dim hand-engineered dense vectors and bloated 8M+ monolithic trunks—often with **1/3 the parameters and ~20×–25× higher sample efficiency**.
- **Rule**: Keep inputs lossless at atomic entity granularity and resist stacking derived strategic ratios, redundant era/round indicators, or static graph adjacency biases (which bloat bug surface for ~0 empirical gain). Run a **100-game overfit capacity test** (`<0.5%` error) before ever widening or deepening a network.

## 5. Do Not Over-Build What Fast Throughput Already Solves
Many famous multi-component add-ons were survival tactics for slow pipelines or specific genres and waste weeks when applied by default:
- **Skip small-replay SL + KL anchors (`<5,000` human games)**: keep small human replay sets as an untouched OOD benchmark and start clean with zero self-play.
- **Skip CTDE `PrivCritic` & multi-head auxiliary soups on standard 40–150-step numeric-VP Euros**: exact rules-settled points + 4-seat terminal scores + 512–1,024-table batched PPO already train cleanly with a single viewer-safe value head. (Reserve `PrivCritic` for extreme 400–1,000-step `T4B`/Mahjong runs; aux heads for binary-outcome Go / sparse AZ.)
- **Skip zero-init "network surgery" unless running multi-week `T4B` live-patch games**: when modern CPU NNUE or GPU search-free PPO trains cleanly in 3–7 days, retraining from scratch on a clean lossless schema is faster and bug-free.

## 6. Reward Shaping, Cause-vs-Effect & Non-Saturating Payoffs
Hand-crafted intermediate rewards, archetype plan-pushing priors, and bounded saturating utilities quietly cap or degrade strong play:
- **Never Push Winning Archetype Plans ("Cause-vs-Effect Fallacy")**: Identifying the strategic line most common in high-scoring games and adding plan-routing priors or nudges to push that line consistently **loses strength**—a winning plan is the *result* of favorable cards and openings, not its cause!
- **Prefer Expected Mean & Non-Saturating / Mildly Convex Payoffs**: Never replace expected mean with CVaR / worst-quartile rollout selection (caution fails to rescue bad deals and destroys upside), and never squash high-ceiling VP rewards through bounded saturating curves (`tanh`/`arctan`) that kill gradients at elite scores.
- **Multi-player utility**: Prefer pure terminal utility (win / placement / composite lead = `0.5 * min_gap_to_best_rival + 0.5 * mean_gap` + non-saturating or mildly convex score upside). If temporary shaping is used for cold start, anneal it cleanly to zero before convergence.

## 7. Prevent Value Poisoning, Multi-Word PPO Distortion & Redundant Rollout Burn
- **In Delayed-Scoring Euros (Zero Self-Grading + Whole-Command Clip + Offline Caching)**:
  - Never blend TD/search self-estimates into long-horizon value targets—use GAE strictly for advantages while fitting value heads **100% to real terminal outcomes** on top of rules-settled board points (`final = settled + scale * residual`).
  - For compound multi-word commands, sum log-probs over all **non-forced** words and **clip the PPO importance ratio ONCE per complete command** (never per word!).
  - Decouple Stage-2 RL into massive search-free batched On-Policy PPO (`50k–250k+ games/hr`, 2–3 passes then discard) + 50/50 mirror / frozen multi-objective league + behavioral telemetry.
  - For multi-pass counterfactual policy-gradient or afterstate-judge training (`3–10` epochs), **generate and cache the rollout corpus once**—regenerating deep rollouts online per minibatch wastes **10×–40×** compute!
- **In MCTS / AlphaZero**: Value memorization (`train_MSE << fresh_MSE`, sometimes worse than a trivial linear score-difference baseline) stems from **excessive sample reuse**—training too many gradient steps per generated game. Keep lifetime sample reuse around **2×–4×** (`eval_power.py reuse-ratio`; symmetry permutation alone does *not* fix 15×–20× reuse!), add **Playout Cap Randomization** (record fast-search turns as **value-only** samples—4× more diverse value targets at minimal compute cost), and attach **training-only auxiliary heads** (final score margin + final board occupancy, stripped on export).
- **In Async Long-Horizon PPO**: If actors wait until a 500–800 step episode finishes before sending data, staleness filters silently drop the beginning of every long run (early game never trains!). **Fix**: Use **segmented submission** (cut every ~64 steps with value bootstrapping) + bounded backpressure queues, and inspect **per-phase intake rates**, not just aggregate drop rates.

## 8. Enforce a Complexity Budget—Break the "Symptom-Patch Spiral" & Delete Failed Experiments
Teams routinely slide into a **Symptom-Patch Spiral**: seeing a lost game -> adding a derived feature, a plan router, a CVaR term, a shock-world patch, or a custom tie-breaker -> ballooning from 5k LOC to 70k+ LOC of conflicting objectives and silent bugs while strength stays flat.
- **Rule**: Keep core training + rules + search code brutally lean (target `<5k–10k LOC`); prefer **orthogonal single-purpose modules** (policy, counterfactual refinement, root-only afterstate judge, incremental rollout net) over one monolithic 8M multi-head network. Test one change at a time on powered paired deals (`256+` tables); if it fails to clear the 95% CI, **delete its code from the main loop** immediately rather than leaving dead flags behind.

## 9. Offline Loss Does Not Equal Playing Strength (Nor Does Equal-Node Equal Equal-Time)
Two architectures with near-identical offline validation cross-entropy and value MSE can differ by +10 pp win-rate in head-to-head play, and a wider search-leaf network (e.g., `128×32` vs `64×32` NNUE) can achieve lower offline `val_loss` yet **lose Elo under equal wall-clock time** because its 20%–45% speed tax forfeits ~1 ply of search depth.
- **Rule**: Use offline metrics strictly for fast negative filtering (minutes); **all promotion decisions must come from equal-wall-clock paired head-to-head gameplay benchmarks** with Wilson Score 95% CIs (plus external holdout checks against real human/bot play).

## 10. Audit Training Logs & Perspective Symmetry Before Blaming Capacity
Two silent bugs masquerade as "model capacity ceilings" and waste weeks of architecture churn:
1. **Side-to-Move Leaf Perspective Bug**: Training encodes `[STM, OPP]` while search `evaluate_leaf()` mistakenly encodes `[ROOT, OPP]`, creating alternating-turn sawtooth win-rate swings (`50% -> 95% -> 50%`). Gate M0 with `|V(A, B) + V(B, A)| < 1e-4` and inspect a move-by-move win-rate trace GUI.
2. **Stale Hyperparameters After Data Scale-Up**: When accumulated self-play data grows 5×–10× (`samples/param > 50–100`), a short cosine schedule cuts off training while `val_loss` is still falling (`best_epoch >= 88% of max_epochs`) and legacy small-data `weight_decay` (`1e-4`) strangles compact models. Run `scripts/eval_power.py log-audit` before widening any network—and always retain diverse historical replay shards rather than pruning down to a pure-elite-only dataset.

## 11. Align Inference-Time Compute to Variance, Horizon & State-Diff Physics
On CPU/WASM deployment, running one monolithic 8M network on every leaf of a 4-world shallow MCTS tree wastes 2–3× more CPU time while leaving hidden-deal sampling noise larger than the true top-1/top-2 gap and falling prey to 1-step horizon illusion.
- **Rule**: Decouple **Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Correction** (never called inside deep OOD rollouts!) from an **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated first-layer accumulators + sister-branch cloning + tiny channel mixer hosting 4–5 rival styles in one trunk, `<100 µs/eval`) and **Mid-Horizon Main-Net Value Checkpoints** (own actions #4–8). Allocate deals adaptively via **Successive Halving / Progressive Racing** (`deals 1->32`, expected **mean** selection—never CVaR!), pair multi-action turns (`actions_remaining >= 2`) jointly at root, and pass fixed `~1–2 KB` binary state structs instead of JSON.

## 12. Canonical State Quotienting & The Sunk-Cost Paradigm-Reboot Rule
Two high-leverage strategic multipliers separate 1-week breakthroughs from multi-month stalls:
1. **Canonical State Sorting (`k!` Quotienting)**: Sort unordered interchangeable containers (e.g., identical market displays/factories/supply piles) deterministically inside the engine, transposition hash, and observation encoder—collapsing $k!$ equivalent states (e.g., $5! = 120\times$) into one canonical representation while offloading exact deterministic arithmetic and public pool counts to the engine.
2. **Speed = Falsification Velocity (Cut Sunk Cost Early)**: Fast execution lets you test hypotheses, catch bad ideas, and retrain in hours instead of weeks. If a heavyweight paradigm (e.g., KataGo MCTS on a compact 2P game, or slow search-locked ExIt on a heavy Euro) stalls across consecutive iterations despite clean bug-free execution, **do not defend months of sunk cost with endless patches**—audit your Engine Speed, Throughput, Target Purity, and Architecture Fit (`selection-matrix.md §1B`), and execute a clean paradigm reboot.
