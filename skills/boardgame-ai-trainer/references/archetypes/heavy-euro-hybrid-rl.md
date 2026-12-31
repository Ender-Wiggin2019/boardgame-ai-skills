# Archetype: Heavy Multi-Player Modern Eurogames (T4A)

**Applies to**: 1–4 player heavy strategy Eurogames featuring economic networks, shared resource markets, delayed multi-era scoring, 50–300 unique cards/buildings/technologies, multi-step nested prompts, and non-zero-sum multiplayer interaction (kingmaking, blocking, shared-infrastructure feeding).

Choose your exact recipe based on **Hardware Tier × Human Data Availability** (use the committed `selected_recipe_id` from `ai-blueprint.json`).

---

## 0. Four First-Principles Laws for Heavy Multi-Entity Eurogames

Before picking a loop, lock in these four structural laws—violating them is the #1 reason heavy-Euro AIs plateau early or burn 3× more CPU at inference for worse play:

1. **Atomic Entity Table (`N × d`) Beats Compressed Graphs + Flat Dense Vectors**:
   - In modern Eurogames, dependencies are **globally cross-category**, not local 2-hop graph neighborhoods: a single build slot depends simultaneously on a distant link, a global resource market box, a merchant bonus, a player's cash, and the turn clock.
   - Give **every atomic game object its own row** (every individual board slot, every link/edge, every market cell, every card/merchant/field, every player, plus explicit **objective** and **remaining-actions** rows), project each row to a compact `d = 64–128`, and apply **1–2 layers of global Self-Attention** (`~1.5M–3M` total params).
   - *Empirical payoff*: Lossless 1-row-per-entity tables regularly achieve **~20×–25× higher sample efficiency** than coarse cell grids or city-compressed GNNs + 700–800-dim hand-engineered flat vectors. Once the table is lossless, **widening/deepening the trunk or hand-wiring static graph adjacency biases typically yields ~0 gain**—verify capacity with a **100-game overfit check** (`<0.5%` error proves capacity is NOT the bottleneck!).
2. **One-Shot Factored Command Head + Afterstate Scoring**:
   - Instead of heuristically pre-truncating 10k–100k+ raw action combinations down to a tiny fixed list (or splitting main actions from discard/payment sub-prompts), factor each complete turn command into a fixed tuple of ~4–6 semantic words (`[action+location, card, resource_source_1, resource_source_2, payment, END]`) emitted **jointly in one forward pass** under exact legal rule masking.
   - Let the fast rules engine **execute candidate moves first** and let the network score the resulting **Afterstate** entity table—offloading deterministic rule arithmetic (flips, market price shifts, income, connectivity) to exact code rather than asking the network to hallucinate transitions from the before-state.
3. **Zero Self-Grading Value Targets + Margin Objective Conditioning**:
   - **Never mix 50% TD / search self-estimates into long-horizon delayed-scoring Euro value targets.** Self-bootstrapping ("grading your own homework") can freeze local move-ranking discrimination for dozens of generations. Train value heads on **100% pure terminal ground-truth outcomes**, and let the rules engine compute every exact deterministic score component directly so the network predicts only the true uncertain residual.
   - **Same-state pairwise counterfactual ranking** (roll out multiple legal candidates from the *exact same* state to terminal end and train relative preference) dramatically sharpens local move selection—**caveat**: if trained solely on root-depth states, verify calibration at rollout depths 4–8 (mix multi-depth rollout states into the pairwise corpus before plugging into deep rollouts!).
   - Inject an explicit **objective context row** (`maximize_score` vs `maximize_lead/margin`). In 3–4P VP games, optimizing **relative lead / margin over rivals** decisively outperforms pure absolute-VP chasing, and multi-objective checkpoints double as diverse league opponents.
4. **Decouple RL Scaling from Tree Search, and Match Test-Time Search to Variance & Horizon Physics**:
   - **Training**: Staying inside slow search-in-the-loop MCTS (`300–600 games/hr`) starves RL throughput by 100×–400× and forces heavy dependence on human anchors. Use MCTS (or verified SL) strictly as **Stage-1 bootstrap**, distill a 4–5× faster policy, then switch to **massive search-free batched On-Policy PPO** (`512–1,024` concurrent tables, `50k–200k+ games/hr`).
   - **Inference ("Time Strategy")**: In imperfect-information delayed-reward Euros, hidden-deal noise between two moves (e.g., `±12 VP`) dwarfs the true top-1 vs top-2 gap (`~3.5 VP`), and 1-step lookahead suffers severe **horizon illusion** (predicting large phantom gains that turn negative by game end). Running a heavy 8M full network on every leaf of a 4-world CPU MCTS tree wastes 2–3× more CPU time while leaving sampling error above the true gap! Prefer **Two-Speed Progressive Multi-World Racing** (tiny `int16`/`int8` SIMD rollout policy + selective big evaluator at mid-horizon checkpoints, staged deals `1→32`, within-turn action pairing, diverse neural rivals).

### Execution Priority Staging

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Byte-identical zero-allocation Rust/C++ engine (>100k micro-steps/s) + **fixed binary state ABI** (`~1 KB`, zero JSON in hot loop) + unified legal/command masking + zero-leakage test; ONE committed recipe (`Recipe A` CPU Lookahead+GBDT, `Recipe B1/B2` Verified-SL Cold Start -> Decoupled PPO, or `Recipe C` Atomic Entity Table + MCTS Bootstrap -> Search-Free PPO); **100% pure terminal targets** + rules-exact score offload; powered paired seat-rotated harness (`eval_power.py`). | Lossless atomic representation, pure terminal targets, and high throughput first—never compress into coarse city GNNs + 800-dim flat vectors or start with 50/50 TD self-grading. |
| **P1 — M3 Upgrades** | Run **100-game overfit capacity test** & **same-state counterfactual ranking diagnostic** before ever widening; transition to **512–1,024-table search-free On-Policy PPO** (`GAE λ=0.95`, `clip=0.2`, KL early-stop, `2–3` epochs/batch then discard) with **lead/margin + `M_mean` objective conditioning**, **per-generation behavioral telemetry**, and a **50% mirror + 50% frozen multi-objective historical league + random per-seat behavioral preference nudges** (+ optional CTDE `PrivCritic` & multi-depth pairwise value calibration). | Break the human/search throughput ceiling cleanly and catch silent mirror equilibrium collapse via behavioral counts. |
| **P2 — M4 Finishers** | **Two-Speed Progressive Multi-World Racing** for CPU/WASM deployment: distill tiny **`int16`/`int8` SIMD rollout policy** (`<100 µs/eval`, `fp32` tie-break fallback), call full evaluator ONLY at root afterstates & mid-horizon checkpoints (steps 4–8 / 6 & 8), race candidates across staged deals `1→32` with tightening prune gaps (`30→3`), enable **within-turn multi-action pairing** (`actions_remaining >= 2`), populate rival seats with a **diverse neural opponent ensemble**, and ship streamed `fp16` binary WASM. | Spend CPU time on world count (`32` vs `4`) and mid-horizon depth (`4–8` actions) rather than running a bloated full net on every shallow leaf. |
| **Explicitly Avoid** | Compressing atomic slots into city-level GNNs + 800-dim hand-engineered flat features; 50/50 TD/search self-grading value targets in delayed-scoring Euros; permanent 50%+ human SL batch anchors that cap RL; pure 4-copy mirror PPO without behavioral telemetry or frozen diverse rivals; splitting main actions (NN) from discards/sub-prompts (heuristics); running a heavy 8M full network on every leaf of a 4-world CPU MCTS tree; judging 4P runs on 200-game tests. | Proven sources of value stagnation, silent mirror collapse, or 2–3× slower yet weaker CPU inference. |

---

## Recipe A: Zero-GPU / Pure-Browser Lookahead + Offline Supervised Micro-Models (T1 CPU)

*Best when you have no GPU (or must deploy zero-server in a browser Web Worker) and have either verified human replays or a strong domain heuristic baseline.*

1. **Engine & Domain Search (Rust -> WASM)**:
   - Build a clean, zero-allocation Rust rules engine with strict viewer-safe `public_view` and deterministic `SplitMix64` world sampling.
   - Implement **multi-horizon bounded domain lookahead**:
     - Candidate pruning via fast heuristic + learned priors.
     - **2-turn / continuation lookahead** (evaluating multi-part action continuations and next-own-turn replies through real native rules).
     - **Opening & endgame deeper lookahead** + **nested opponent forecast** (1-ply bounded opponent search inside sampled worlds so the bot anticipates contested drafts/tracks).
2. **Modular Micro-Models (Trained on CPU in Minutes)**:
   - Decompose learning into small, specialized JSON-exported models embedded right in WASM:
     - **Residual Value Forest (GBDT / `HistGradientBoostingRegressor`)**: Predict residual endgame score or remaining-turns-adjusted residual (`target = anchor_score - tempo_rate * remaining_turns - current_score`), max depth ~4, <=500 trees, L2 regularized.
     - **Counterfactual Action Ranker (Tiny 1-Hidden-Layer MLP, 48–64 units, pure NumPy)**: Group each demonstrated action with `K` legal alternatives from the *exact same sampled world* and train listwise cross-entropy ranking.
     - **Action-Kind Prior / Card Value Model**: Compact standardized features (100–250 floats, strictly zero game IDs or private hidden deck identities).
3. **Governance**: Split strictly by game ID (`seed % 10 == 0`); embed 3 verification input/output checks inside every exported JSON model; **promote strictly on native head-to-head gameplay benchmarks, never offline RMSE/cross-entropy alone**.

---

## Recipe B: Verified Human Replays + Single GPU/MPS -> SL Cold Start + Decoupled High-Throughput RL (T2–T3)

*Best when you have hundreds to thousands of verified human games to accelerate Stage-1 cold start—while refusing to stay capped at the human imitation ceiling.*

### B1. Large-Branching Prompt Eurogames: Two-Stage Hierarchical Proposer + Same-Seed PPO
1. **Offline Action Proposer (BC)**:
   - Fit a lightweight **2-level hierarchical proposer** (Level 1: action family; Level 2: option within family) on audited whole-game-split human trajectories.
   - At decision time, prune legal candidates to Top-`K` by proposer score **plus forced coverage of every legal action family** (e.g., capping active candidates to <=16–24 items while preserving strategic diversity).
2. **Atomic Entity-Table / Attention Policy & Value Network**:
   - Encode atomic board/card/player/market entity rows + candidate action tokens + **engine-precomputed public consequences (or direct Afterstate tables)** rather than flat dense blobs.
   - Start compact (`d=64–256`, 1–2L Attention); extend via **output-preserving (zero-initialized) residual blocks** only after a 100-game overfit check and Value-Headroom Diagnostic confirm capacity limits.
3. **Same-Seed Group-Relative Hybrid PPO**:
   - Roll out multiple independent trajectories from the **exact same initial seed/setup** (Common Random Numbers, CRN).
   - Blend **within-seed group-relative advantage (GRPO-style, ~35%)** with **per-step GAE (~65%)** to slash variance from card/setup luck.
   - Use a **decaying KL anchor** to the cold-start parent (strong early to preserve legal synergies, annealed down once self-play surpasses the human ceiling), **100% pure terminal targets**, and **post-game forecast auxiliary heads** (predicting round-end VP gain and remaining turn opportunities).

### B2. Economic / Network Eurogames (With Replays): Atomic Entity-Table Cold Start -> Decoupled High-Throughput PPO
1. **Lossless Representation & Unified Command Head**:
   - **Atomic Entity-Table Backbone**: Represent every individual board slot, edge/link, market slot, card/merchant, and player as its own row (`N` rows × `d = 64–128`), plus explicit **objective** (`score` vs `lead/margin`) and **remaining-actions** rows, processed by **1–2 layers of global Self-Attention** (`~1.5M–3M` params). Avoid compressing slots into coarse city-level GNN nodes + 700–800-dim hand-engineered dense vectors.
   - **One-Shot Factored Command Head + Afterstate Scoring**: Emit the full turn command jointly under rule masking (eliminating separate discard-head bottlenecks and heuristic candidate truncation), and score top candidates via **engine-executed Afterstates**.
   - **Training-Only `PrivCritic` (CTDE, Optional)**: Reads hidden hands/decks exclusively during RL training to lower GAE/CRN-GRPO variance; never exported to inference.
2. **Staged Training (Cold Start -> Decoupled Search-Free PPO)**:
   - **Stage 0 (Verified SL Cold Start)**: Train on undo-filtered, whole-game/seed-group-split verified human trajectories to jump-start valid economic lines in hours (NOT as a permanent 50%+ batch anchor that caps RL!).
   - **Stage 1 (High-Throughput Search-Free RL)**: Transition to **512–1,024-table parallel search-free On-Policy PPO** (or CRN-GRPO + GAE hybrid, `λ=0.95`, `clip=0.2`, KL early-stop, `2–3` epochs/batch then discard) using **100% pure terminal outcomes** + rules-exact deterministic score offload. Do **not** lock RL inside slow 400-game/hr search-in-the-loop ExIt or mix TD/MCTS self-estimates into delayed-scoring value targets!
   - **Anti-Collapse & Anti-Feeding Governance**: Track **per-generation behavioral telemetry** (strategy/action frequencies); train **50% mirror + 50% frozen multi-objective historical pool** + random per-seat behavioral preference nudges; optimize **relative lead/margin + table-mean margin (`M_mean`)** rather than pure absolute VP so the bot neither collapses into homogeneous mirror lines nor feeds non-leading rivals.
3. **Inference-Time Strategy (M4)**:
   - Replace heavy-leaf 4-world CPU MCTS with **Two-Speed Progressive Multi-World Racing** (detailed in Recipe C §3 below): tiny `int16`/`int8` SIMD rollout policy + selective mid-horizon evaluator + staged deals `1→32` + within-turn multi-action pairing + diverse neural opponent rollouts.

---

## Recipe C: Two-Stage Decoupled Self-Play (Atomic Entity Table + MCTS Bootstrap -> Search-Free Batched PPO + Two-Speed Racing)

*Proven zero-human-data ceiling blueprint for 3–4 player heavy modern Eurogames on a single consumer GPU (T2–T3) + compiled CPU/WASM deployment.*

### 1. Stage 1 — Fast Rules Engine & Pure-Terminal MCTS Cold-Start (Escaping Random Sparsity)
1. **Engine & Binary ABI (M0)**:
   - Build a byte-identical zero-allocation Rust/C++ rules engine verified step-by-step against the authoritative oracle (target **>100k–400k micro-steps/s**).
   - Define a **fixed-layout binary state struct** (`~1 KB` viewer-safe bytes—zero JSON serialization across the engine boundary).
2. **Compact Lossless Architecture (M2)**:
   - **Atomic Entity Table**: 1 row per individual board slot, link/edge, market cell, merchant/field, player, global table, plus **objective** (`score` vs `lead/margin`) and **remaining-actions** rows -> project to `d = 64–128` -> **1–2 layers of global Self-Attention** -> pooled `256-dim` summary feeding policy & value heads (`~1.5M–3M` params).
   - **One-Shot Factored Command Head** (~4–6 words emitted simultaneously under exact rule masking) + **Afterstate Scoring** on top candidates.
   - Run a **100-game overfit sanity test** (`<0.5%` error confirms model capacity is sufficient—do not bloat width/depth blindly).
3. **Pure-Terminal MCTS Bootstrap**:
   - Start from random weights with self-play MCTS (a few hundred sims/move) to bootstrap above random play.
   - **Critical Value Rule**: Train the value head strictly on **100% pure terminal ground-truth outcomes** (0% TD/search self-grading!) and let the rules engine compute all exact deterministic score components directly.
   - Monitor **same-state counterfactual ranking accuracy** (roll out multiple competing legal moves from the same position to terminal end and check whether the value head ranks them accurately). Optionally add **multi-depth pairwise counterfactual ranking loss** (sampling both root states and mid-rollout depth 4–8 states so the ranker generalizes cleanly inside deep rollouts!).

### 2. Stage 2 — Decouple RL from Tree Search: Massive Batched On-Policy PPO + Diverse League
Once Stage-1 MCTS bootstrap climbs onto a solid baseline and slows down:
1. **Distill a 4–5× Faster Policy**: Train a lean fast policy (and/or quantized rollout head) to imitate the Stage-1 network.
2. **Drop Tree Search During RL Training**:
   - Run **512–1,024 parallel tables** straight to terminal game end via pure batched GPU forward passes (**50k–200k+ full games/hour** — 100×–400× faster than search-in-the-loop ExIt!).
   - Clean **On-Policy PPO**: compute GAE (`λ = 0.95`) from per-step value estimates, clipped surrogate (`ε = 0.20`), **KL divergence early-stopping** per batch, and **strictly 2–3 epochs per batch then discard** (100% fresh on-policy data, zero stale replay pollution).
3. **Mandatory Anti-Collapse League & Behavioral Telemetry**:
   - Pure 4-copy mirror PPO routinely gains `+20` points against its own older checkpoint while gaining **0** against external benchmarks by collapsing into a degenerate mirror equilibrium (e.g., all 4 seats spamming one action type).
   - **Log per-generation behavioral counts** (strategy/action-type frequencies) alongside an **external fixed benchmark**.
   - **50/50 Anti-Collapse Mix**: Play **50% pure mirror tables** and **50% 2v2 tables against frozen diverse historical snapshots** trained with distinct objectives (`maximize_score` vs `risk_averse` vs `maximize_lead/margin`), plus **random per-seat behavioral preference nudges** to force off-equilibrium exploration.
   - **Train the Primary Deployment Branch on Lead/Margin**: In multiplayer VP games, specializing the objective context row on **lead/margin over rivals** reliably delivers far stronger competitive win-rates than optimizing raw absolute VP.

### 3. Inference-Time Compute Strategy ("Time Strategy") — Two-Speed Progressive Multi-World Racing
Rather than burning CPU budgets running a heavy full network on every leaf of a shallow 4-world MCTS tree, exploit the **variance and horizon physics** of imperfect-information Euros:
1. **Why 4-World Shallow MCTS Fails**:
   - Hidden-card deal variance between two moves often swings **±10–15 VP**, while the true gap between the best and 2nd-best move is only **~3–4 VP**. With 4 worlds, sampling error ($\sigma / \sqrt{4}$) still exceeds the true signal; **16–32 worlds** are required on close moves.
   - Looking ahead only 1 own action creates massive **horizon illusion** (e.g., predicting `+36 VP` gain when true terminal playout is `-1 VP`); averaging evaluations across **mid-horizon own actions #4–8** (e.g., checkpoints at steps 6 & 8) aligns predicted and true terminal gains.
2. **Asymmetric Two-Speed Runtime (Fast on Single-Thread CPU WASM!)**:
   - Quantize the distilled **tiny rollout policy** to **`int16` / `int8` SIMD** (`i32x4.dot_i16x8` in WASM, falling back to `fp32` only when top-2 words are close) to achieve **`<100 µs/eval`** on a single CPU thread.
   - Execute 90%+ of intermediate rollout steps with the tiny `int16` rollout net; invoke the **full 2.5M evaluator ONLY at root afterstates and 1–2 mid-horizon checkpoints** (e.g., `weights = [0, 0, 0, 0, 0, 0.5, 0, 0.5]` at own actions #6 and #8).
3. **7-Stage Progressive Elimination / Successive Halving Racing**:
   - Score Top-`12–16` candidates via root Afterstate look, then race them across **doubling worlds with tightening elimination thresholds**: e.g., `deals = [1, 1, 2, 4, 8, 16, 32]`, `prune_gaps = [30, 20, 16, 12, 8, 5, 3]` (capped by a total rollout budget such as `400 games` and a soft wall-clock deadline; disable the wall-clock deadline for deterministic daily/ranked replay reproducibility).
   - Easy turns converge in `35–50` rollouts (`~90–170 ms` on single-thread CPU WASM); only the final `2–3` close contenders receive `32–64` worlds!
4. **Within-Turn Multi-Action Pairing**:
   - Whenever a player has `>=2` actions remaining in the current turn, pair `(action_1, action_2)` into joint root candidates (filtered by afterstate gap) before racing so multi-action economic combos are never pruned myopically.
5. **Diverse Neural Opponent Ensemble Inside Rollouts**:
   - Never simulate all 3 rival seats using identical copies of yourself (and never degrade rivals to weak heuristics after 1 turn!). Populate simulated rival seats from a **diverse 4–5 network pool** (distinct training lineages/objectives, optionally including an imitation model of common external styles).

> **When to Use Traditional Pure IS-MCTS + Playout Cap (Alternative #2)**: Only stay in pure IS-MCTS (`PUCT c ~ 0.5`, 25% full / 75% fast value-only Playout Cap, 30% historical seats, still using **100% pure terminal targets** rather than 50/50 self-grading!) if branching is modest (`<=150`), hidden-deal variance is low, and GPU MCTS already sustains hundreds of games/min without stalling.
