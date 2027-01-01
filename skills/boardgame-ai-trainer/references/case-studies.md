# Canonical Training & Diagnostic Casebook (7 Worked Cases)

This companion casebook walks through **M0 -> M4 execution, real-world failure modes, diagnostic commands, and proven breakthroughs** for each of the **5 Canonical Routes**. Every heading matches `ai-blueprint.json`'s `worked_case_reference` verbatim—jump directly to your blueprint's case to anticipate pitfalls before they waste days of compute.

---

## Case 1: 2P Deterministic-Within-Round Tactical Euro (Route 1 — Search + Tiny NNUE)

- **Applies to**: `T0-AB-BITBOARD`, `T1-NNUE-AB`, `T2A-NNUE-AB`
- **Core Thesis**: On 2P tactical games (`<=80` branching, deterministic within rounds), **search depth × microsecond CPU evaluation** beats heavy GPU MCTS by orders of magnitude in wall-clock ROI.

### M0 -> M2 Baseline Execution (`P0` Only)
1. **Engine & Features (M0)**: Implement zero-allocation Rust/C++ rules with **canonical symmetry sorting** of unordered displays/containers (e.g., sorting 5 identical displays eliminates $5!=120\times$ duplicate positions across both TT and training!), remaining pool counts, and precomputed deterministic round-end scoring features (~150–250 inputs). Run mandatory symmetry test: `|V(encode_stm(s)) + V(encode_stm(swap_seats(s)))| < 1e-4`.
2. **Search + L3-Fit TT (M1–M2)**: Iterative-deepening Negamax Alpha-Beta stopping at the pre-deal round boundary. Sweep TT sizes (`2, 4, 8, 16, 32 MB`) on target CPU; pick the largest size that fits comfortably inside L3 cache (~**4 MB** on typical laptops).
3. **Tiny Quantized NNUE (M2)**: Train a 3-layer `int16` network (`~192 -> 64 -> 32 -> 1`, ~15K params, `<30 KB` L1/L2-resident) from heuristic Alpha-Beta self-play (random 2–4 opening plies + searched play) using **50% search eval + 50% true terminal outcome**. Target **10M+ nodes/sec** on multi-core laptop CPU.

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Sawtooth win-rate curve** (`50% -> 95% -> 50% -> 95%` on alternating turns) | Plot move-by-move win-rate trace in a simple GUI; check `evaluate_leaf()` perspective | Training encoded `[STM, OPP]` while search encoded `[ROOT, OPP]`. Always call `encode_stm(state, state.side_to_move())` and negate if `stm != root`. **+70 to +80 Elo with zero retraining!** |
| **TT adds `1.00×` or negative speedup** | Benchmark NPS across `2, 4, 8, 16, 32 MB` | 32 MB TT spilled out of CPU L3 cache into DRAM (~10× latency). Shrinking to **~4 MB L3-resident** unlocks full TT acceleration. |
| **Shallow equal-time tactical depth (~5.5 plies)** | Profile nodes/move and branching factor | Add **LMR** (reduce late quiet moves by 2 plies, **exempting forcing/scoring moves**), **RFP** (`eval >= beta + margin * d` at `d=1..2`), and **FP** one-by-one via equal-time SPRT. Lifts depth to ~6.3+ plies (**+300 to +365 Elo**). |
| **Distillation stalls early** | Targets were ~94% teacher search eval / 6% terminal outcome | Switch to **50% search eval + 50% true terminal outcome** to break the self-echo ceiling. |
| **New model loses 0:3 after "cleaning" dataset** | Deleted older generations to train purely on latest elite self-play ("Pure Elite Data Trap") | Restore **diverse accumulated multi-generation pool** so the NNUE remembers how to punish off-beat openings and blunders. |
| **Scaling pool `200K -> 2.6M` gives `-14 Elo` regression!** | Run `eval_power.py log-audit --dataset-size 2600000 --model-params 15000 --max-epochs 24 --best-epoch 23 --final-val-slope -0.002 --weight-decay 1e-4` | Flags BOTH `PREMATURE_COSINE_CUTOFF` and `LEGACY_OVER_REGULARIZATION`. Doubling `max_epochs` (`24 -> 48`) and relaxing `weight_decay` (`1e-4 -> 1e-5`) turns the regression into **+440 to +520 Elo**! |
| **Wider NNUE (`128×32`) has lower `val_loss` yet loses matches** | Run paired **equal-wall-clock** matches (600+ games, Wilson 95% CI) | 22%–44% NPS drop loses ~1 ply of search depth (`-2 to -6+ Elo`). **Reject wider net; keep `<30 KB` small-fast-deep winner.** |

### M4 Ship & Verification
- Optional inference-only **Conservative Exact Endgame Proof** (`BELOW_LOSS`/`ABOVE_WIN`) and SIMD zero-input skipping; verify every release with equal-time paired matches (`eval_power.py analyze` with Wilson Score 95% CI).

---

## Case 2: 2-4P Compact Round-Based Euro on CPU/WASM (Route 2A — Compact AlphaZero)

- **Applies to**: `T2A-CPU-AZ`, `T2A-GPU-AZ`
- **Core Thesis**: Compact states (`<=300` floats, `<=250` actions) on 3–4P or wider-branching Euros can train a domain-free neural MCTS player even on a **CPU-only laptop**—if you compile the forward pass into Rust/C++ and eliminate memorization + redundant evaluations.

### M0 -> M2 Baseline Execution (`P0` Only)
1. **Split Runtime (M0–M2)**: Rust/C++ rules + PUCT MCTS + compiled forward pass (`4 × 256` **normalization-free residual MLP**, ~500K–700K params—zero BatchNorm train/eval drift); Python/PyTorch strictly for batched SGD updates + mandatory `.parity` sidecar check on every load.
2. **Pre-Deal Round-Boundary Stopping (M2)**: Stop MCTS expansion at round end; evaluate `pre_deal_view()` (public remaining-pool counts only—zero hidden-draw leakage) with higher value-loss weight (`boundary_weight > 1.0`, policy loss masked on boundaries).
3. **Anti-Memorization & Honest Scoreboard (M2)**: Run `eval_power.py reuse-ratio` to hold lifetime sample reuse at **2×–4×**; verify fresh value MSE beats a trivial 1-feature linear score-difference baseline; rate checkpoints strictly against **3–4 Fixed Calibrated Anchors** (never a rolling champions' pool).

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Training value MSE = 0.33, fresh-game MSE = 0.90 (worse than linear score diff!)** | `eval_power.py reuse-ratio` reports `18x` (`HIGH_MEMORIZATION_RISK`) | Increase games/generation (or cut steps/gen) until reuse drops to **2×–4×** and add Playout Cap value-only samples. (Symmetry augmentation alone will *not* fix 18× reuse!) |
| **Rolling pool claims `+240 Elo`, direct head-to-head is `+105 Elo`** | Audit Elo against fixed round-robin anchors | Selection bias in rolling champions' pools inflates Elo 2×–3×. Replace permanently with **Fixed Calibrated Anchors** on fresh seeds. |
| **Self-play CPU-bound on tiny MLP matmuls** | Profile Rust search loop | Add **Per-Game Exact Dictionary-Coded Eval Memo** (55%–60% call elimination, bit-identical) + **Column-Major Zero-Input Skipping GEMV** (+35%–49% bit-identical speed). |
| **Strength plateaus early on SGD (`lr=0.02`)** | Loss noise floor flat across generations | Run **Staged LR Step-Down** (`0.02 -> 0.002 -> 0.0002 -> 0.00005`) inheriting weights, buffer, and momentum buffers (**+150 to +350 Elo**), and add **training-only auxiliary heads** (final score margin + final board occupancy, stripped on export). |
| **10× more MCTS sims pay almost zero Elo late in the game** | Run `eval_power.py value-panel` over `R>=16` reshuffled replays split by round | Error collapsed to ~0.01 on early rounds but stayed >0.15 on the **penultimate round boundary**. Add M4 **Two-Pass Past-Boundary Refinement** (shared `D=8–32` CRN deals + fast greedy rollouts, **+30+ Elo** at time parity) + **Conservative Exact Endgame Proof** (**+35–50 Elo** at <4% overhead). |

### M4 Ship & Verification
- Stateless MCTS tree layout (~50 MB RAM for 100K+ sims) inside a lazy Browser Web Worker WASM binary; choose `play_simulations` using **Theil-Sen robust regression + bisection** on an idle machine (never linear steps tripped by OS `p99.9` spikes).

---

## Case 3: 2P Large Spatial Territory Board (Route 2B — Direct KataGo Paradigm)

- **Applies to**: `T1-KATAGO`
- **Core Thesis**: Large spatial territory grids break Alpha-Beta (`>150` branching) and starve binary win/loss AlphaZero; **KataGo's dense supervision + Playout Cap** yields 5×–20× faster convergence on identical GPUs.

### M0 -> M2 Baseline Execution (`P0` Only)
1. **Engine + GPU Batch Server (M0–M2)**: Compiled Rust/C++ grid engine with cycle/superko check, side-to-move symmetry test, and batched GPU evaluator (`b6c96` ResNet + **Global Pooling** on T2; `b18c384+` on T3–T4).
2. **Dense Multi-Head Targets + PCR (M2)**: Train **Policy + WDL Value + Per-Cell Ownership + Score-Margin** simultaneously; run **Playout Cap Randomization** (25% full sims policy+value / 75% fast sims value-only); keep `reuse-ratio` in `2×–4×`; disable promotion gating (always train latest).

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **GPU idle at 30% utilization** | `throughput_budget.py --gpu-util-pct 30` | Increase concurrent games per worker & batch size, use CUDA Graphs/TensorRT, and optimize Rust encoding before touching architecture. |
| **Gumbel search loses to PUCT in eval** | Check simulation budget and root candidate count `m` | At `>=1,000` sims, **PUCT beats Gumbel by ~50+ Elo**; at `16–64` sims, Gumbel wins ONLY when `m` is kept small (`m=4–8` at 16 sims, `m=16` at 64 sims). |
| **Losing side throws points erratically** | Inspect endgame games when win probability drops `<5%` | Ensure the continuous **score-margin utility term** is active alongside WDL so trailing positions still contest every point cleanly. |
| **Initial LR plateaus on large ResNet** | Value/policy curves flatten while `value-panel` still shows headroom | Apply **Forced Playouts + Policy Target Pruning** (`P1`), staged LR step-down, and widen ResNet only after frozen-backbone head-only retraining confirms backbone saturation. |

### M4 Ship & Verification
- Same-architecture ensemble distillation to smooth late-stage policy churn; verify monotonic rank agreement between low-sim training proxy eval and shipped high-sim playouts.

---

## Case 4: 4P Heavy Economic Euro — Zero Replays vs Verified Replays (Route 2 / Route 3)

- **Applies to**: `T4A-ENTITY-DECOUPLED-RL`, `T4A-PROPOSER-CRN-PPO`, `T4A-GRAPH-HYBRID-RL`
- **Core Thesis**: In 4-player heavy economic Eurogames, **lossless atomic entity-table representation**, **decoupled high-throughput search-free RL**, **pure-terminal value discrimination**, and **two-speed progressive multi-world inference racing** beat compressed city-level GNNs + search-locked ExIt + heavy-leaf 4-world CPU MCTS on *both* playing strength and CPU latency.

### M0 -> M2 Baseline Execution (`P0` Only)
- **Engine & Binary ABI (M0)**: Authoritative script oracle -> **byte-identical zero-allocation Rust/C++ engine** (`~1–2 KB` fixed struct, >100k–400k steps/s, zero JSON parsing in hot path).
- **Lossless Atomic Entity Table + Raw Skip (M2)**: Feed raw integer facts via `asinh(x)` (**zero handcrafted strategic features**), 1 row per atomic slot/edge/market/card/player + **objective** and **remaining-actions** rows (`d=64–128`, **1–2L Self-Attention** + direct raw linear skip, ~1.5–3M params) + **One-Shot Factored Command Head** (dynamic re-masking after payments, **whole-command single PPO clip**).
- **Stage-1 Bootstrap**:
  - *Zero-Replay Branch (`T4A-ENTITY-DECOUPLED-RL`)*: Zero-start MCTS bootstrap with **100% pure terminal residual targets** (rules settle current board, network predicts uncertain residual; zero TD self-grading!) + **non-saturating/mildly convex payoff utility**.
  - *Verified-Replay Branch (`T4A-GRAPH-HYBRID-RL` / `T4A-PROPOSER-CRN-PPO`)*: Undo-filtered, whole-game/seed-group-split SL (or 2-Level Hierarchical Proposer) cold start -> Same-Seed CRN-GRPO / Search-Free PPO with decaying KL anchor (annealed once RL surpasses human play).

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Coarse grid / compressed city-GNN + 800-dim flat features learns sluggishly & accumulates silent bugs** | Compare 100-game overfit check (`<0.5%` error proves capacity isn't the issue!) and ablate raw table vs derived features | Switch to **lossless 1-row-per-entity Atomic Table + raw `asinh` skip** (zero handcrafted strategic features, **~25× sample efficiency**); widening/deepening or wiring static graph edges adds ~0 gain. |
| **Sequential token-by-token command / split discard head or per-word PPO clipping distorts play** | Separate `DiscardHead` stalls; complex multi-word actions get over-rewarded | Emit the **complete factored command in one trunk pass** (dynamic re-masking after payments -> **~4× higher decision throughput**) and **clip the PPO ratio ONCE per complete command** (forced words add `0`). |
| **Global absolute VP MAE drops 25%–30% yet live playing strength barely moves** | Check **Within-Decision Relative Ordering** vs global MAE | Choosing moves needs **relative candidate order**, not global score level! Train a dedicated **Root-Only Afterstate Judge** on **within-decision centered MSE**, freeze it, and add a **Legal-Follow-Up Action-Table Cross-Attention Correction Head** with pairwise Smooth-L1. **Never** call this root judge inside deep steps 4–8 rollouts (severe OOD drift loses points!). |
| **Supervised distillation of rollout/search `argmax` into before-state policy repeatedly loses points!** | Measure explainable candidate variance from before-state (`~1–2%`) vs afterstate (`~7–9%`) | Before-state argmax copying amplifies rollout noise! Switch to **Common-Deal Counterfactual Policy Gradient**: roll out `K<=8` top actions on the **same reshuffled deal**, maximize `sum(p_new * (y - E_old[y])) - β * KL`, and **cache the rollout corpus offline** across epochs (avoids **10×–40×** redundant rollouts!). |
| **Pushing winning archetype plans or using CVaR/worst-quartile rollout selection hurts strength** | Run powered paired A/B (`256+` tables) removing plan-routing priors & CVaR | **Cause-vs-Effect Fallacy**: winning plans are the *result* of favorable cards/openings, not the cause—pushing them loses strength! Likewise, **expected mean** beats CVaR/worst-quartile across sampled worlds, and non-saturating/mildly convex utility beats bounded `arctan`. Delete every negative-ROI patch! |
| **Search-in-the-loop ExIt stalls at ~400 games/hr & gets trapped near human ceiling** | Profile wall-clock: >90% spent in MCTS; RL drifts unless >50% human SL anchor holds it back | **Decouple Stage-2 RL from search**: drop tree search in training and run **512–1,024-table search-free On-Policy PPO** (`GAE λ=0.95` for advantage only, pure terminal value targets, KL-adaptive LR, 2–3 passes then discard -> **50k–250k+ games/hr**, 100×–500× throughput jump!). |
| **Pure 4-mirror PPO beats older self yet gains 0 vs external benchmark!** | Log **per-generation behavioral telemetry** (strategy/action frequencies collapse) | **Silent mirror equilibrium collapse!** Run **50% mirror + 50% 2v2 frozen multi-objective historical pool** + random per-seat preference nudges, and optimize **composite lead (`0.5 * min_gap + 0.5 * mean_gap`) + non-saturating score upside**. |
| **Monolithic 8M full-network 4-world CPU MCTS takes ~800 ms/move yet loses to 32-world rollouts** | Measure single-deal move variance vs true top-1/top-2 gap & **Horizon-Illusion Check** | Switch inference to **Orthogonal 4-Role Two-Speed Racing**: distill an **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated input/part accumulators, sister cloning, channel mixer, 4–5 rival styles in 1 trunk, `<100 µs/eval`), call Afterstate Judge ONLY at root/pairs, call main-net value ONLY at mid-horizon steps 4–8, and race across `deals 1->32` using **expected mean** (**2–3× faster on single-thread CPU WASM + dramatically stronger**!). |
| **Ablations flip-flop randomly between `+3%` and `-3%`** | Ran only 64–200 games in 4P; run `eval_power.py sample-size --players 4 --delta 0.03 --paired` | 4P requires powered paired seat-rotated matches (hundreds to ~1,700 paired games/direction depending on effect size). Enforce strict `BETTER` / `WORSE` / `INCONCLUSIVE` verdicts and prune every feature that fails CI. |

### M4 Ship & Verification
- Package single-thread CPU **WASM SIMD (`i32x4.dot_i16x8`)** kernel (`<250 KB` binary, **fixed ~1 KB binary state ABI**, zero JSON) + **streamed `fp16` multi-network weights** (`~15–25 MB`, ~55 MB WASM RAM) with deterministic wall-clock-free daily/ranked mode (`seconds=0`, fixed rollout cap), legal-command assertion, and external holdout checks.

---

## Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)

- **Applies to**: `T2B-MASKABLE-PPO`, `T3B-DMC`, `T3B-SL-ORACLE-PPO`, `T4B-SEG-PPO-CTDE`, `T4B-CALIBRATED-META-PPO`
- **Core Thesis**: Massive card pools, 400–1,000 step runs, and `<100 ms` 8P turn clocks demand **Entity-Set Dynamic Candidate Scoring + High-Throughput Direct RL** with ruthless control over long-horizon staleness and draw-luck variance.

### M0 -> M2 Baseline Execution (`P0` Only)
1. **Engine Parity Gate (M0)**: Presentation-stripped official binary host OR **Declarative Orthogonal Card IR + fixed-order continuous rules layers + pure-data `continuations` stack**. Verify 100% parity on late-game expert combo trajectories (re-verify after M2 learns strong synergies!).
2. **Entity-Set Architecture (M2)**: 4-part card tokens (`CardID + StaticAttrs + DynamicContext/Precomputed Public Consequences [+ RuleText_Emb]`) + Dynamic Legal Candidate Scorer + **training-only CTDE Privileged Critic** (verified by automated zero-privileged-input policy probe!).
3. **Training Loop (M2)**:
   - Long-horizon 1P/2P: **Async Segmented PPO** (~64-step segments with value bootstrapping + bounded backpressure queue) + **Dual-Chain GAE** (separate tactical vs macro chains; higher macro entropy `~0.05` vs tactical `~0.01`).
   - 8P live-meta real-time: **Staged Curriculum PPO against Reality-Calibrated Opponent Libraries** (exam libraries strictly held out).
   - Zero-data combinatorial card play: **Deep Monte-Carlo (DMC)** scoring `Q(state, candidate_action)` directly.

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Early-game / Act 1 play degrades while aggregate drop rate looks fine** | Log **per-phase sample intake rate** in async PPO | Full-episode submission caused staleness filters to silently drop early turns of 800-step runs! Switch to **64-step segmented submission** + bounded backpressure queue. |
| **Agent plays combat well but drafts terrible cards / routes** | Single GAE chain spans 40 tactical steps between macro choices | Decouple into **Dual-Chain GAE** (fold intermediate combat rewards into the macro chain directly) and set higher macro entropy (`0.05`). |
| **8P bot dominates self-play yet loses on real live ladder** | Evaluate against held-out **Reality-Calibrated Opponent Libraries** | Insular self-play drifted off-meta. Calibrate opponent seats turn-by-turn from real lobby stats and use **stage KL anchoring (~100 iters)** across patch updates. |
| **Late-stage PPO enters noisy coin-flip churn plateau** | High policy flip-rate across adjacent checkpoints; LR decay stalls | Apply **Same-Architecture Ensemble Distillation** (average 4–8 late checkpoints on student rollouts -> **+2 to +4+ pp**, vastly more reliable than distilling noisy sparse search re-picks). |
| **Greedy policy makes avoidable endgame/boss ordering blunders** | Inspect critical-turn losses | Keep pure greedy forward (`<50 ms`) on routine turns; gate **Selective PIMC / IS-MCTS Search** strictly onto critical high-leverage turns (**+3 to +6 pp**, zero RNG peeking). |

### M4 Ship & Verification
- Strip `PrivCritic`, lock `bf16` learner / `fp32` actor parity, embed rules+catalog+feature SHA-256 manifest, and monitor live illegal-move/timeout counters under `<50 ms` turn-timer SLAs.

---

## Case 6: Bluffing-Critical & Cooperative Hidden-Info Games (Route 4 — Equilibrium & Belief)

- **Applies to**: `T3A-CFR-EQUILIBRIUM`, `T3A-COOP-OBL`
- **Core Thesis**: Standard win-rate self-play optimizes the **wrong objective** in both bluffing games (exploitable pure/fused play) and cooperative hidden-info games (arbitrary secret conventions).

### M0 -> M2 Baseline Execution (`P0` Only)
- **Bluffing-Critical (`T3A-CFR-EQUILIBRIUM`)**: Explicit infoset-keyed C++/Rust/OpenSpiel engine with exact chance probabilities -> **External-Sampling MCCFR / Discounted CFR** (small/medium trees) or **DeepCFR** (large unabstracted infosets). Grade strictly by **Exploitability / Local Best-Response**, never self-play win-rate alone!
- **Cooperative Hidden-Info (`T3A-COOP-OBL`)**: Define exact domain symmetry groups (e.g., color/suit permutations) -> **Other-Play** or **Off-Belief Learning (OBL level-1)** PPO. Grade BOTH **self-play score** and **zero-shot cross-play / human-proxy score**.

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Determinized MCTS beats heuristics yet gets crushed by an RL exploiter** | Compute Local Best-Response / Exploitability gap | **Strategy Fusion & Non-Locality** (unfixable in naive PIMC). Stay locked on CFR / DeepCFR / NFSP / PSRO. |
| **Cooperative bot scores 24/25 in self-play, <10/25 with humans** | Evaluate zero-shot cross-play across independently trained seeds | Arbitrary secret conventions formed under naive self-play. Enforce **Other-Play symmetry breaking** and iterate **OBL belief levels (`k=1 -> k=2+`)**. |
| **Blueprint policy loses fine-grained endgame spots** | Subgame exploitability or late-game partner ambiguity remains | Add M4 inference finishers: **ReBeL** depth-limited Public Belief State subgame resolving (bluffing) or bounded 1-ply **SPARTA** public-belief search (cooperative). |

### M4 Ship & Verification
- Verify zero hidden-state leakage into infoset encoders; report final **Exploitability** (bluffing) or **Cross-Play + Human-Proxy** score (cooperative) alongside latency bounds.

---

## Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)

- **Applies to**: `T1-GRID-MCTS-CMAES`, `T2A-SEARCH-CMAES`, `T2B-CPU-LOOKAHEAD-GBDT`, `T4A-CPU-LOOKAHEAD-GBDT`, `T4B-SCOPED-LOOKAHEAD`
- **Core Thesis**: Pragmatic search + compact supervised/evolutionary micro-models ship **zero-server browser/CPU bots in hours to days** with predictable latency and zero GPU burn.

### M0 -> M2 Baseline Execution (`P0` Only)
- **Fast Club / Hours Budget (`T2A-SEARCH-CMAES`)**: Fast compiled Rust/C++ engine (>10K games/sec) + 10–30 interpretable scoring/tempo/penalty features + within-round Alpha-Beta/Expectimax + paired duplicate-deal **CMA-ES** optimization (2–8 hours).
- **Heavy Browser Euro on CPU-Only (`T4A-CPU-LOOKAHEAD-GBDT`)**: Zero-allocation Rust engine with strict `public_view` & deterministic `SplitMix64` world sampling -> bounded **2-turn + continuation lookahead** -> offline **GBDT Residual Value Forest** (`HistGradientBoostingRegressor`, `<=500` trees, depth 4, L2 regularized, target = `anchor_score - tempo_rate * remaining_turns - current_score`, whole-game split `seed % 10 == 0`).

### Real Failure Modes, Diagnostics & Breakthroughs (`M3` -> `M4` Pivots)
| Observed Failure / Plateau | Diagnostic Signal | Verified Fix & Typical Gain |
|---|---|---|
| **Offline GBDT RMSE drops 10%, yet native bot gets weaker!** | Run paired native head-to-head match (never trust offline RMSE alone!) | Feature leakage (e.g., raw game IDs / private deck order) or target shift between raw endgame score and mid-game search leaves. Switch to **remaining-turns-adjusted residual targets**, verify strict `seed % 10 == 0` splits, and **promote strictly on native head-to-head benchmarks**. |
| **Bot misses obvious contested drafts / opponent blocks** | Inspect losses where rival snipes shared resources | Add `P1` **1-ply nested opponent forecast** inside sampled worlds + tiny **48–64 unit NumPy MLP counterfactual action ranker** (same-world listwise cross-entropy). |
| **WASM JSON model silently diverges from Python training** | Load-time verification fails or move traces differ | Embed a **3-sample `verification` input/output block inside every exported JSON model** and assert match (`<1e-6`) on every WASM worker startup. |
| **User later upgrades target to superhuman + rents GPU** | Clear strength ceiling reached against top humans | Reuse the verified M0 Rust engine directly as the foundation to graduate cleanly to **Route 1 (Tiny NNUE)**, **Route 2 (Compact AZ / IS-MCTS)**, or **Route 3 (Proposer + CRN-PPO)** with zero wasted M0 work! |

### M4 Ship & Verification
- Bundle Rust rules + lookahead + JSON GBDT/Tiny-MLP into a zero-server Browser Web Worker WASM binary (10–300 ms/move, zero server cost, 100% deterministic replay parity).
