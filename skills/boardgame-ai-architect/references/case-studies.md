# Canonical Board Game AI Selection Casebook (7 Worked Cases)

Use these **7 abstracted, end-to-end worked cases** both as a **learning curriculum** for engineers and as **few-shot calibration** for architecture selection. Every case traces the exact same reusable **5-Route Doctrine (`Q1 -> Q5`)**, shows what tempting bad approach to **push back against**, gives the exact reproducible CLI command, and locks Day-1 `P0` scope.

> **How to study this casebook**: Read the scenario, pause and trace `Q1 -> Q5` yourself, then compare your call against the committed route and pushback rule below. Pair each case with its matching execution & failure-recovery walk-through in `boardgame-ai-trainer/references/case-studies.md`.

---

## Case 1: 2P Deterministic-Within-Round Tactical Euro (Route 1 — Search + Tiny NNUE)

- **Archetype Profile**: 2-player zero-sum tile/token-drafting Eurogame; public board with randomness confined **strictly to round refill boundaries** (`round_boundary_chance=true`); ~20–60 legal moves per turn (`small`); ~30–40 plies/game (`short`); zero unique card text (`none`); consumer multi-core laptop CPU (`T1_CPU_ONLY`); zero human replays; target = **`superhuman`** in `days` (1 week).
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"AlphaZero / KataGo is the gold standard for board games—let's build a ResNet + MCTS + RL self-play pipeline!"*
  - **Architect's Pushback**: **NO — that is the "Go Hammer" trap.** Heavy neural MCTS runs ~500–2,000 sims/sec on consumer hardware and routinely stalls for months on compact tactical games. Because each round is deterministic with `<=60` moves, an L1/L2-cache-resident `int16` NNUE inside selective Alpha-Beta runs at **10M+ nodes/sec on CPU (zero GPU)** and crushes heavyweight MCTS in ~1 week.
- **Q1 -> Q5 Decision Trace**:
  - `Q1` (Headless engine?): Rules spec only -> build crisp Rust/C++ engine (<1,500 LOC) + conformance vectors in M0.
  - `Q2` (Bluffing / coop?): No.
  - `Q3` (Hours budget / casual / heavy CPU-only?): No (compact T2A, `days` budget, `superhuman` target).
  - `Q4` (**2P + deterministic within round + branching `<=80` + non-spatial-grid?**): **YES -> LOCK `ROUTE_1_SEARCH_NNUE` (`T2A-NNUE-AB`).**
- **Reproducible CLI Command**:
  ```bash
  python3 ./scripts/recommend_stack.py \
    --name "2P Drafting Tactical Euro" --players 2 --info mild_hidden --stochasticity low \
    --round-boundary-chance --branching small --horizon short --content none --topology grid \
    --target-strength superhuman --time-budget days --compute-tier T1_CPU_ONLY --replays none
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  1. Compact Rust/C++ engine with precomputed deterministic round-end scoring features + mandatory **side-to-move symmetry test** (`|V(A,B) + V(B,A)| < 1e-4`).
  2. Iterative-deepening Negamax Alpha-Beta stopping at the pre-deal round boundary + **CPU L3-fit Transposition Table (~4 MB**, benchmarked against 32 MB).
  3. Tiny 3-layer quantized `int16` NNUE (`~192 -> 64 -> 32 -> 1`, ~15K params, `<30 KB`) trained on **50% search eval + 50% true terminal outcome**, retaining older diverse self-play shards in the replay pool.
  4. Paired mirrored evaluation (600+ games) with **Wilson Score 95% CI** under **equal wall-clock time**.
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: LMR (exempting forcing scoring moves) + RFP + FP added one by one via equal-time SPRT; `eval_power.py log-audit` when data scales 5×–10×; move-by-move win-rate trace GUI.
  - `P2 (M4)`: Conservative Exact Endgame Proof overlay + Two-Pass Past-Boundary Refinement + WASM SIMD.
- **When to Switch to Alternative #2 (`T2A-CPU-AZ`)**: Only if player count expands to 3–4P, branching exceeds ~100, or Alpha-Beta move ordering breaks down.

---

## Case 2: 2-4P Compact Round-Based Euro on CPU/WASM (Route 2A — Compact AlphaZero)

- **Archetype Profile**: 3- or 4-player (or medium-branching 60–250 action) public-board modern Eurogame with round-boundary market/bag refills (`mild_hidden`, `low` stochasticity); compact state (`<=300` floats); target = `expert_competitive` running zero-server inside a Browser WebAssembly Worker (`browser_wasm`); training on a 4–8 core CPU laptop (`T1_CPU_ONLY`) or single consumer GPU (`T2`), `days` budget, zero human replays.
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Let's run Python/PyTorch MCTS rollouts on CPU, or start with a 10M-parameter Transformer and track strength with a rolling champions' pool!"*
  - **Architect's Pushback**: **NO.** For `<1M`-param nets on CPU, calling PyTorch per MCTS leaf wastes >90% of time on dispatch overhead; rolling champions' pools silently inflate Elo 2×–3× via selection bias; and a 10M Transformer destroys both self-play throughput and browser WASM latency.
- **Q1 -> Q5 Decision Trace**:
  - `Q1`–`Q3`: No (compact T2A, `days` budget, `expert_competitive`).
  - `Q4` (2P + `<=80` branching?): **NO** (3–4 players or 60–250 branching breaks 2P Alpha-Beta!).
  - `Q5` (Massive cards / >200 steps / real-time / heavy dice?): **NO** -> **LOCK `ROUTE_2_NEURAL_MCTS` (`T2A-CPU-AZ` on CPU, or `T2A-GPU-AZ` on GPU).**
- **Reproducible CLI Command**:
  ```bash
  python3 ./scripts/recommend_stack.py \
    --name "3P Compact Euro WASM" --players 3 --info mild_hidden --stochasticity low \
    --branching medium --horizon short --content none --topology grid \
    --target-strength expert_competitive --time-budget days --compute-tier T1_CPU_ONLY \
    --deployment browser_wasm --replays none
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  1. Split-runtime engine: Rust/C++ rules + PUCT MCTS + **compiled forward pass** (for CPU-only) with `pre_deal_view()` boundary stopping; Python/PyTorch strictly for batched SGD updates + mandatory `.parity` sidecar check.
  2. **Normalization-free residual MLP** (`4 × 256`, ~500K–700K params—zero train/eval BatchNorm drift across Rust/WASM).
  3. Strict anti-memorization discipline: lifetime `reuse-ratio` capped at **2×–4×** (`eval_power.py reuse-ratio`), fresh value MSE checked against a trivial 1-feature linear score baseline, and **Fixed Calibrated Anchors** (zero admission/replacement).
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: Per-game exact dictionary-coded eval memo (55–60% call elimination), column-major zero-input-skipping GEMV (+35–49% bit-identical speed), training-only auxiliary heads (stripped on export), Playout Cap, and staged SGD LR step-downs (`lr/10 -> lr/100 -> lr/200`).
  - `P2 (M4)`: Conservative Exact Endgame Proof (`BELOW_LOSS`/`ABOVE_WIN`), Two-Pass Past-Boundary Refinement (triggered by `eval_power.py value-panel`), and Theil-Sen latency budgeting in a lazy Web Worker.

---

## Case 3: 2P Large Spatial Territory Board (Route 2B — Direct KataGo Paradigm)

- **Archetype Profile**: 2-player zero-sum perfect-information deterministic spatial board game (e.g., 13×13–19×19 grid, territory/connectivity scoring, `large` branching 150–360, `long` horizon 150–300, `topology=grid`); 1 consumer/workstation GPU (`T2`–`T3`), `weeks` budget, `superhuman` target.
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Let's implement textbook vanilla AlphaZero (binary +1/-1 win/loss only, fixed 800 sims every turn, promotion gate) — or try PPO!"*
  - **Architect's Pushback**: **NO.** Vanilla binary-outcome AlphaZero wastes **5×–20×** more GPU compute than KataGo on identical hardware, and promotion gating burns another 30–40% of wall-clock time. Pure model-free PPO collapses on spatial ladders and reading depth.
- **Q1 -> Q5 Decision Trace**:
  - `Q1`–`Q3`: No.
  - `Q4` (Branching `<=80` non-spatial?): **NO** (large spatial territory grid -> Alpha-Beta branching explodes).
  - `Q5` (Tree search broken by massive cards/dice/real-time?): **NO** -> **LOCK `ROUTE_2_NEURAL_MCTS` (`T1-KATAGO`).**
- **Reproducible CLI Command**:
  ```bash
  python3 ./scripts/recommend_stack.py \
    --name "Large Spatial Territory Grid" --players 2 --info perfect --stochasticity deterministic \
    --branching large --horizon long --content none --topology grid \
    --target-strength superhuman --time-budget weeks --compute-tier T2_CONSUMER_GPU_OR_MPS
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  1. Compiled Rust/C++ engine with superko/cycle check + batched GPU inference server + side-to-move symmetry unit test.
  2. Spatial **ResNet + Global Pooling** (`b6c96` on T2, ~1–2.5M params) with **Policy + WDL Value + Per-Cell Ownership + Score-Margin** heads.
  3. **Playout Cap Randomization** (25% full search policy+value / 75% fast value-only), sample reuse `2×–4×`, **no promotion gate**, and Fixed Calibrated Anchors.
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: Forced Playouts & Policy Target Pruning; staged LR step-down; scaling to `b18c384` only after Value-Headroom Diagnostic confirms saturation.
  - `P2 (M4)`: Same-architecture ensemble distillation; Gumbel Sequential Halving **only** if a low-sim mode (`<=200` sims, small `m = 4–16`) is required—never at `>=1,000` sims.

---

## Case 4: 4P Heavy Economic Euro — Unified Zero-Data & Replay Blueprint (Route 3)

- **Archetype Profile**: 4-player heavy modern strategy Eurogame (`T4A`): shared economic map/network (`graph`) or multi-step prompt engine (`hybrid`), 50–250 unique cards/buildings (`medium`), private hands (`heavy_hidden`), `large` branching (10k–100k+ raw command combinations), `long` delayed-scoring horizon (~120–250 decisions), single consumer GPU or unified-memory MPS (`T2`), `days–weeks` budget, deployed on CPU/WASM server workers.
- **Core Architectural Insight (One Unified Stack — Zero Legacy Forking)**:
  - Whether you have **0 replays** or **hundreds of noisy human replays**, commit to the **exact same clean stack (`T4A-ENTITY-DECOUPLED-RL`)**! Do **not** waste weeks building a small-replay SL scraper + 2-level BC proposer + 35/65 CRN-GRPO hybrid + KL anchor + CTDE `PrivCritic` + 6 auxiliary heads—keep `<5,000` human games strictly as an **untouched external OOD benchmark** (only if `>=5,000+` verified expert games already exist, run a brief optional Stage-0 SL warm-start and drop the KL anchor immediately once RL passes SL).
  - Represent the game as a **lossless Atomic Entity Table + raw `asinh` linear skip** (1 row per slot, edge, market cell, player, card, objective, and clock; **zero handcrafted strategic features**) + **`1–2` layers of global Self-Attention (`d=64–128`, ~1.5–3M params)** + **One-Shot Factored Commands (whole-command single PPO clip)**.
  - Split responsibilities cleanly across **4 orthogonal single-purpose roles** instead of one 8M monolith:
    1. **Intuition Policy + Residual Terminal Value Net** scaled via **massive search-free batched On-Policy PPO** (`50k–250k+ games/hr`, 100% pure terminal residuals over rules-settled points, non-saturating/mildly convex payoff utility, 50/50 mirror + frozen multi-objective league);
    2. **Offline-Cached Common-Deal Counterfactual Policy-Gradient Refinement** (refines root priors from same-deal rollout advantages—never supervised copying of noisy rollout `argmax`!);
    3. **Root-Only Within-Decision Afterstate Relative Judge + Legal-Follow-Up Correction** (within-decision centered MSE + pairwise Smooth-L1 over engine-enumerated legal next actions, offline-cached across epochs, **never** invoked inside deep OOD rollouts);
    4. **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated input/part accumulators + sister-branch cloning + tiny channel mixer hosting 4–5 rival styles in one trunk) powering **Two-Speed Progressive Multi-World Racing** (`deals 1->32`, expected **mean**, mid-horizon steps 4–8, within-turn action pairing).
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Let's scrape 400 human games, build a 2-level BC proposer + CRN-GRPO + CTDE PrivCritic + 6 aux heads + city GNN + archetype plan priors + CVaR rollout selection, and run an 8M monolith on 4-world CPU MCTS!"*
  - **Architect's Pushback**: **NO.** Small-replay SL + KL anchors, 2-level proposers, CRN-GRPO blends, `PrivCritic`, and aux-head soups are unnecessary complexity traps on 40–150-step numeric-VP Euros; pushing winning archetype plans confuses *effect* with *cause* and loses points; CVaR underperforms expected mean; TD self-grading stalls ranking; slow MCTS starves RL by 100×–500×; and an 8M monolith on 4-world CPU leaves is simultaneously **2–3× slower AND weaker** than an incremental running-sum racer over 32 deals.
- **Reproducible CLI Command**:
  ```bash
  python3 ./scripts/recommend_stack.py \
    --name "4P Economic Network Euro" --players 4 --info heavy_hidden --stochasticity moderate \
    --branching large --horizon long --content medium --topology graph \
    --target-strength expert_competitive --time-budget weeks --compute-tier T2_CONSUMER_GPU_OR_MPS \
    --replays none --engine headless_script
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  1. Authoritative script oracle -> **byte-identical zero-allocation Rust/C++ engine** (`~1–2 KB` fixed struct, >100k–400k steps/s, zero JSON).
  2. **Lossless Atomic Entity-Table + raw `asinh` skip** (zero handcrafted strategic features, `d=64–128`, `1–2L` Self-Attention, ~1.5–3M params) + **One-Shot Factored Command Head** (dynamic re-masking after payments, **whole-command single PPO clip**).
  3. **Stage 1 Bootstrap**: Zero-start MCTS bootstrap (or brief SL warm-start ONLY if `>=5,000+` clean verified games already exist) with **100% pure terminal residual targets** (rules settle current board; zero TD self-grading!) + non-saturating/mildly convex payoff + `100`-game overfit check.
- **Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: Drop tree search in RL -> run **512–1,024-table search-free On-Policy PPO** (`GAE λ=0.95` for advantage only, KL-adaptive LR, 50/50 mirror + frozen multi-objective league + behavioral telemetry); generate **one offline-cached counterfactual rollout corpus** to train **Common-Deal Counterfactual Policy Gradient** and **Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Correction**.
  - `P2 (M4)`: Distill **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated accumulators, sister-branch cloning, channel mixer, 4–5 rival styles in one trunk) and deploy **Two-Speed Progressive Multi-World Racing** (`deals 1->32`, expected mean, mid-horizon main-net checkpoints at steps 4–8, within-turn action pairing, streamed `fp16` WASM).

---

## Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)

- **Archetype Profile**: Covers the high-throughput direct-RL regime where tree search breaks down:
  - **5A (1P 800-Step Deck-Builder / 2P 1,000-Card TCG)**: `content=massive` (250–10,000+ cards), `horizon=multi_phase_long` (tactical turns + macro drafting/routing), `T3` workstation GPU.
  - **5B (8P Real-Time Auto-Battler)**: `players=8`, `content=massive`, `<100 ms` turn timer, real live-lobby opponent statistics (`--has-live-stats`), `T4` multi-GPU cluster.
  - *(Also covers 3–4P dice-heavy `T2B` Euros via `T2B-MASKABLE-PPO` and combinatorial card-play `T3B` via `T3B-DMC` / `T3B-SL-ORACLE-PPO`.)*
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Let's hardcode card effects in Python, run MCTS on every turn, and train naive full-episode async PPO (or pure self-play for our 8P live lobby)!"*
  - **Architect's Pushback**: **NO on all three counts.** Imperative per-card Python code breaks parity on late-game combos; per-step MCTS collapses throughput on 800-step runs and violates `<100 ms` turn clocks; full-episode async PPO silently drops Act 1 via staleness; and insular 8P self-play creates an off-meta equilibrium that loses to live human ladders.
- **Q1 -> Q5 Decision Trace**:
  - `Q1`: Lock authoritative engine first (presentation-stripped official binary host OR Declarative Orthogonal Card IR + Rust kernel + scenario parity gate).
  - `Q2`–`Q4`: No.
  - `Q5` (**Massive card pool / >200 steps / real-time `<100 ms` / high 8P variance?**): **YES -> LOCK `ROUTE_3_ENTITY_PPO_RL` (`T4B-SEG-PPO-CTDE` or `T4B-CALIBRATED-META-PPO`).**
- **Reproducible CLI Commands**:
  ```bash
  # 5A: 1P Long-Horizon Deck-Builder
  python3 ./scripts/recommend_stack.py \
    --name "1P Massive Deck-Builder" --players 1 --info heavy_hidden --stochasticity high \
    --branching medium --horizon multi_phase_long --content massive --topology entity_set \
    --compute-tier T3_WORKSTATION_GPU --engine compiled_game_binary

  # 5B: 8P Real-Time Live-Meta Auto-Battler
  python3 ./scripts/recommend_stack.py \
    --name "8P Real-Time Auto-Battler" --players 8 --info heavy_hidden --stochasticity high \
    --branching large --horizon long --content massive --topology entity_set \
    --compute-tier T4_MULTI_GPU_CLUSTER --has-live-stats --engine headless_compiled
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  1. **4-part Card Tokenization** (`CardID + StaticAttrs + DynamicContext/Precomputed Public Consequences [+ RuleText_Emb]`) + **Dynamic Legal Candidate Scoring** (never a fixed flat output head over cards!).
  2. Strict **CTDE Privileged Critic** (hidden draw pile / enemy boards feed critic only, verified by per-batch zero-privileged-input probe).
  3. **5A**: **Async Segmented PPO** (~64-step segments + backpressure queue) + **Dual-Chain GAE** (separate tactical vs macro chains, higher macro entropy).
     **5B**: **Staged Curriculum PPO against Reality-Calibrated Opponent Libraries** (with held-out exam libraries) + pure `<50 ms` greedy forward pass.
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: Real-run snapshot curriculum (shared net + mode embedding), output-preserving zero-init vocab surgery, stage-to-stage KL anchoring across balance patches.
  - `P2 (M4)`: **Same-Architecture Ensemble Distillation** (4–8 late checkpoints on student rollouts—reliably beats distilling noisy search re-picks) + **Selective Decision-Time Search** strictly on critical encounters/turns.

---

## Case 6: Bluffing-Critical & Cooperative Hidden-Info Games (Route 4 — Equilibrium & Belief)

- **Archetype Profile**:
  - **6A (Bluffing-Critical)**: 2P imperfect-information betting/bidding/deception game (`bluffing_critical`, e.g., Poker variants, Liar's Dice, Coup).
  - **6B (Cooperative Theory-of-Mind)**: 2–5P pure cooperative hidden-info game (`cooperative_hidden`, e.g., Hanabi).
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Let's run Determinized IS-MCTS (PIMC) for our bluffing game, and standard self-play PPO for our cooperative card game!"*
  - **Architect's Pushback**: **HARD VETO.** PIMC suffers fatal **Strategy Fusion** and **Non-Locality** in bluffing games—even with 100,000 simulations, it leaks information and gets crushed by a simple exploiter. Naive self-play in cooperative games invents brittle arbitrary secret codes that score high in self-play and crash to near-zero with real human partners.
- **Q1 -> Q5 Decision Trace**:
  - `Q1`: Build exact infoset-keyed headless engine (C++/Rust or OpenSpiel).
  - `Q2` (**Bluffing-critical OR cooperative hidden-info?**): **YES -> HARD OVERRIDE TO `ROUTE_4_EQUILIBRIUM_BELIEF` (`T3A-CFR-EQUILIBRIUM` / `T3A-COOP-OBL`).**
- **Reproducible CLI Commands**:
  ```bash
  # 6A: Bluffing-Critical
  python3 ./scripts/recommend_stack.py \
    --name "2P Bluffing Game" --players 2 --info bluffing_critical --stochasticity high \
    --branching medium --horizon short --content none --topology tabular_resource

  # 6B: Cooperative Hidden-Info
  python3 ./scripts/recommend_stack.py \
    --name "4P Cooperative Card Game" --players 4 --info cooperative_hidden --stochasticity moderate \
    --branching small --horizon medium --content none --topology entity_set
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  - **6A**: Explicit infoset tree -> **MCCFR / Discounted CFR** (small) or **DeepCFR** (large); evaluate strictly via **Exploitability / Local Best-Response** (not self-play win-rate alone!).
  - **6B**: Domain symmetry group definitions -> **Other-Play / Off-Belief Learning (OBL level-1)**; evaluate BOTH **self-play** AND **zero-shot cross-play / human-proxy score**.
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)`: Scale neural regret/strategy capacity (or NFSP/PSRO for 3+P bluffing); iterate OBL levels `k=1 -> 2+` with calibrated belief models.
  - `P2 (M4)`: Depth-limited Public Belief State subgame resolving (**ReBeL**) for 6A; bounded 1-ply **SPARTA** test-time belief search for 6B.

---

## Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)

- **Archetype Profile**: Covers pragmatic real-world constraints where deep RL is strictly wrong:
  - **7A (Heavy 2P Card-Engine Euro on CPU-Only / Zero-Server Browser)**: `T4A` (100–250 unique cards, private hands, `large` branching, `long` horizon), **no GPU (`T1_CPU_ONLY`)**, must run zero-server inside a browser Web Worker (`browser_wasm`).
  - **7B (Fast Club Bot in Hours)**: `T2A` drafting/engine Euro with `--time-budget hours` or `--target-strength strong_club`.
- **Tempting Wrong Ask (Push Back Explicitly!)**:
  > *"Can we train an AlphaZero or PPO neural network overnight on my CPU laptop for this 200-card Eurogame, or spin up a PyTorch pipeline for a 4-hour casual bot?"*
  - **Architect's Pushback**: **HARD VETO.** CPU-only deep RL on a 200-card Eurogame will burn weeks and still lose to a clean heuristic, while spinning up GPU RL for a same-day club bot wastes 90% of engineering time on plumbing. **Route 5 ships a genuinely strong, zero-server WASM bot in hours to a few days.**
- **Q1 -> Q5 Decision Trace**:
  - `Q1`–`Q2`: No.
  - `Q3` (**Hours budget OR casual/club target OR heavy game on CPU-only?**): **YES -> LOCK `ROUTE_5_PRAGMATIC_FAST_TRACK` (`T4A-CPU-LOOKAHEAD-GBDT` or `T2A-SEARCH-CMAES`).**
- **Reproducible CLI Commands**:
  ```bash
  # 7A: Heavy 2P Euro on CPU-Only Browser WASM
  python3 ./scripts/recommend_stack.py \
    --name "2P Heavy Card Euro WASM" --players 2 --info heavy_hidden --stochasticity moderate \
    --branching large --horizon long --content medium --topology hybrid \
    --compute-tier T1_CPU_ONLY --deployment browser_wasm

  # 7B: Same-Day Strong Club Bot
  python3 ./scripts/recommend_stack.py \
    --name "Light Euro Club Bot" --players 2 --info mild_hidden --stochasticity low \
    --branching small --horizon short --content none --topology grid \
    --compute-tier T1_CPU_ONLY --time-budget hours --target-strength strong_club
  ```
- **Committed Day-1 (`P0`) Blueprint**:
  - **7A (`T4A-CPU-LOOKAHEAD-GBDT`)**: Zero-allocation Rust engine with strict `public_view` & deterministic `SplitMix64` world sampling -> bounded **2-turn + continuation lookahead** -> offline **GBDT Residual Value Forest** (`HistGradientBoosting`, `<=500` trees, depth 4, remaining-turns-adjusted residual target, whole-game split `seed % 10 == 0`, embedded 3-sample JSON verification checks).
  - **7B (`T2A-SEARCH-CMAES`)**: Fast compiled engine (>10k games/sec) + 10–30 clean domain features + within-round Alpha-Beta/Expectimax + paired duplicate-deal **CMA-ES** tuning (2–8 hours total).
- **Explicitly Deferred (`P1` / `P2`)**:
  - `P1 (M3)` for 7A: Add tiny 1-hidden-layer **48–64 unit NumPy MLP counterfactual action ranker** (same-world listwise cross-entropy) + **1-ply nested opponent forecast** inside sampled worlds; promote strictly on native head-to-head gameplay benchmarks (never offline RMSE alone!).
  - `P2 (M4)`: Compile Rust engine + JSON micro-models into a standalone zero-server Browser Web Worker WASM bundle (or upgrade to Route 1/2/3 only if a GPU and multi-week budget are later provisioned).
