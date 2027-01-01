# Archetype: Light & Mid-Weight Modern Eurogames Fast Track (T2A & T2B)

**Applies to**: Clean-rule modern tabletop games with 2–4 players, short-to-medium horizons (20–80 turns), moderate action spaces (20–200 legal moves), and localized randomness (bag draws, tile flips, market refills, dice)—such as tile-drafting games (e.g., Azul), gem/card engine builders (e.g., Splendor), spatial tile-laying games (e.g., Cascadia), route-building games (e.g., Ticket to Ride), and dice-resource trading games (e.g., Catan).

> **Core philosophy**: Do not over-engineer T2 games with T4 or Go-scale infrastructure. A crisp Rust/C++ engine (<1,500 LOC) paired with a cache-friendly evaluator unlocks superhuman or top-club play in **hours to ~1 week** on consumer hardware—often with zero GPU.

### Execution Priority Staging (Applies to Every T2 Track)

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Fast compiled Rust/C++ engine + conformance vectors; **side-to-move leaf encoding symmetry test** (`V(A,B) + V(B,A) ≈ 0`); ONE committed track below; paired evaluation with Wilson 95% CI & Fixed Calibrated Anchors. | **Stop here until `M2` cleanly beats heuristics.** Do NOT mix P1/P2 tricks into Day 1. |
| **P1 — M3 Upgrades** | Selective pruning (`LMR` exempting forcing moves, `RFP`, `FP`), `log-audit` hyperparameter check on data scale-up, training-only aux heads, exact per-game eval memo, Playout Cap / staged LR step-down, move-by-move win-rate trace GUI. | Add **one lever at a time**; promote ONLY if equal-wall-clock SPRT says `ACCEPT_H1_PROMOTE`. |
| **P2 — M4 Finishers** | Conservative exact endgame proof overlay, two-pass past-boundary refinement, WASM SIMD zero-skip GEMV, Theil-Sen latency budgeting. | Inference-only finishers; keep strictly out of core self-play. |
| **Explicitly Avoid** | Heavy KataGo ResNet+MCTS on compact 2P tactical T2A games; blindly widening search-leaf nets on offline `val_loss`; deleting older replay shards ("Pure Elite Data Trap"); rolling champions' pool Elo yardsticks. | Proven wall-clock traps that slow iteration or weaken play. |

---

## 1. Choosing Between the Five Fast-Track Recipes (Priority Order)

| Recipe | Priority / Default Role | Compute Needed | Best Fit Within T2 | Expected Time to Strong Bot |
|---|---|---|---|---|
| **Track 1B: Tiny L1/L2-Cache Quantized NNUE + Alpha-Beta** | **Default #1** (2P Tactical T2A -> Expert/Superhuman) | **T1 CPU-only** (multi-core laptop) | 2P deterministic-within-round / `<=80` branching tactical Euros (`round_boundary_chance=true`) | **3–7 days (zero GPU)** |
| **Track 1A: Search + CMA-ES Heuristic Tuning** | **Default #1** (`hours` budget or `casual_bot`/`strong_club`) | **T1 CPU-only** | Low-hidden-info tactical/drafting Euros needing a fast baseline in hours | **2–8 hours** |
| **Track 2A: CPU-Only Compact AlphaZero** | **Default #1** (3–4P / larger-branching T2A on CPU-only) | **T1 CPU-only** (4–8 core laptop) | Compact-state T2A (`<=300` inputs, `<=250` actions) wanting zero handcrafted eval or 3–4P play | **3–7 days** |
| **Track 2B: GPU Compact AlphaZero / Gumbel AZ** | **Default #1** (3–4P / larger-branching T2A on GPU) | **T2 Single Consumer GPU** | 3–4P or higher-branching public-board Euros (T2A) aiming for superhuman play | **6–48 hours** |
| **Track 3: Maskable PPO (Vectorized Env)** | **Default #1** (T2B High-Stochasticity / Dice / Hidden-Goal) | **T2 Single Consumer GPU** | Dice-heavy, hidden-goal, or 3–4P blocking/trading Euros (T2B) | **12–72 hours** |

---

## 2. Track 1: Expectimax / Determinized MCTS + CMA-ES (Zero GPU)

1. **Fast Compiled Engine**: Implement the game in Rust/C++ with zero heap allocation in the step loop (target >10,000 games/sec random playout or >50,000 states/sec).
2. **Compact Heuristic Evaluation (10–30 interpretable features)**:
   - Immediate score + end-game bonus progress (row/column/set completion potential).
   - Engine efficiency (cost discounts, income rate, action economy, flexibility).
   - Penalty/risk terms (overflow/excess penalties, blocked slots, tempo remaining until endgame trigger).
3. **Search Backbone**:
   - **Within-round deterministic phase** (e.g., drafting after shared market offers are revealed): run **Alpha-Beta / Expectimax** to round end! Often the entire remaining round fits cleanly in a shallow exact search.
   - **Across-round stochastic transitions** (bag draws / card reveals): use **Expectimax** (sampling K=4–16 representative draws) or **Determinized MCTS** with a chance-node branching cap.
4. **Automated Weight Optimization (CMA-ES)**:
   - Parameterize your 10–30 heuristic weights as a real vector `theta`.
   - Optimize `theta` via **CMA-ES** (or evolutionary tournament) using paired duplicate-deal matches against a rotating hall-of-fame pool of past elites.

---

## 2B. Track 1B: Tiny L1/L2-Cache Quantized NNUE + Alpha-Beta (Default #1 for 2P Tactical T2A)

*Why this beats the "Go-Hammer" trap*: On 2-player tactical modern Eurogames that are deterministic within a round with moderate branching (`<=80` moves), copying a heavyweight Go-style ResNet + MCTS + RL pipeline burns weeks on GPU overhead and frequently stalls. A **tiny CPU-cache-resident quantized NNUE paired with selective Alpha-Beta** evaluates **10M–13.5M nodes/sec on a consumer laptop CPU (zero GPU)** and reaches superhuman play in **~1 week**.

### 1. Tiny L1/L2-Cache-Resident Network (`<30 KB int16`) & Canonical Symmetry Collapse
- **Canonical Symmetry Sorting (`k!` Free State Collapse)**: Whenever the board contains $k$ unordered interchangeable displays/factories/piles, **sort them deterministically into one canonical order inside the engine state and Zobrist hash**! For 5 identical displays, canonical sorting eliminates **$5! = 120\times$** redundant duplicate positions across both Transposition Table probes and neural training—far superior to post-hoc data augmentation alone.
- **Feature Vector (~150–250 floats/ints)**: Encode canonicalized public board state + **remaining bag/box pool counts** (exact card/tile counting) + **engine-precomputed deterministic round-end scoring projections** (completed-row/column scores, immediate score deltas, pending penalty totals)—strictly from the **`side_to_move`** perspective (`[STM_features, OPP_features, shared_public_features]`). Never make a tiny network waste capacity doing exact addition/subtraction the engine already knows!
- **Topology**: Keep it intentionally tiny so the **entire parameter set fits inside CPU L1/L2 cache**:
  - Example sweet spot: `~192 -> 64 -> 32 -> 1` (**~14K–20K params**, `<30–40 KB` quantized to `int16`).
  - Use clipped ReLU (`CReLU`/`SCReLU`), SIMD vectorization (`AVX2` / `NEON` / `WASM SIMD`), and zero-input skipping on sparse input slots.
- **Equal-Wall-Clock Sizing Law ("Small-Fast-Deep Beats Big-Slow-Shallow")**:
  - Do **NOT** scale the leaf network up (e.g., `64×32 -> 96×32 -> 128×32`) simply because offline validation MSE decreases.
  - A wider leaf network imposes a **22%–44% per-node speed tax**, sacrificing ~1 full ply of tactical reading depth and routinely **losing Elo (`-2 to -6+ Elo`) under equal wall-clock time**. Always select search-leaf network width strictly by **equal-wall-clock head-to-head SPRT**, never by offline `val_loss` or equal-node tests.

### 2. Mandatory Side-to-Move Leaf Perspective Invariant (Zero-Cost Ghost-Bug Guard)
- **The Silent Killer**: If training encodes positions from `[STM, OPP]` while `evaluate_leaf()` inside Negamax accidentally encodes from `[ROOT_PLAYER, OPP]`, every odd search ply feeds an inverted, out-of-distribution feature tensor to the network.
- **Symptom**: A violent **sawtooth win-rate trace** (`50% -> 95% -> 50% -> 95%`) flipping on alternating turns when plotted move-by-move. Fixing this single encoding perspective bug (always call `encode_stm(state, state.side_to_move())` and negate the scalar if `stm != root_player`) can immediately recover **+70–80 Elo with zero retraining**.
- **M0 Unit Gate**: Assert `|V(encode_stm(s)) + V(encode_stm(swap_seats(s)))| < 1e-4` on random symmetric states and visually inspect a simple move-by-move win-rate trace GUI before scaling training.

### 3. Cache-Aware Alpha-Beta Search & Selective Pruning (+300–365 Elo Lift)
Build in strict priority order—verifying each addition under equal wall-clock time:
1. **P0 — Base Negamax + Iterative Deepening + Round-Boundary Eval**: Stop deterministic tree search cleanly at the pre-deal round boundary (evaluating the deterministic post-round scored state via NNUE, never peeking at hidden future refills).
2. **P0 — CPU L3-Cache-Fit Transposition Table (TT)**:
   - **Critical Hardware Trap**: Oversizing the TT (e.g., 32–128 MB) so it spills out of CPU L3 cache converts hot probes into random DRAM misses (~10× slower), yielding `1.00×` or even *negative* net speedup!
   - Always sweep TT sizes (`2, 4, 8, 16, 32 MB`) on target hardware; compact **~4 MB** L3-resident tables regularly outperform oversized tables dramatically.
3. **P1 — Selective Chess-Engine Pruning (Add One-by-One via Equal-Time SPRT)**:
   - **LMR (Late Move Reductions)**: After strong move ordering (TT move -> immediate forcing/scoring moves -> killer/history moves), reduce search depth (e.g., by 2 plies) for late quiet moves and re-search at full depth if the reduced search beats `alpha`. **Crucial rule**: strictly **exempt forcing, high-scoring, or round/game-ending moves** from reduction.
   - **RFP (Reverse Futility Pruning)**: At shallow depths (`d = 1..2`), prune immediately when `static_eval >= beta + margin * d` (tuned per game's scoring scale).
   - **FP (Futility Pruning)**: At shallow depths, skip quiet moves whose static eval + margin cannot reach `alpha` (again exempting forcing/scoring moves).
   - *Expected ROI*: Lifts average equal-time search depth by ~0.8–1.5 plies (e.g., `5.5 -> 6.3+` plies) for **+300–365 Elo** with zero neural retraining.

### 4. Iterative Teacher -> Student Distillation & Data Hygiene
1. **Generation 0 -> Generation `k` Loop**:
   - Bootstrap Gen 0 with Heuristic Alpha-Beta self-play (random diverse openings for the first 2–4 plies, then searched play).
   - In each subsequent generation, generate self-play positions with the current strongest teacher and train a batch of candidate student NNUEs, promoting strictly via paired equal-time matches (600+ games with Wilson 95% CI).
2. **50/50 Hybrid Target Formula (Breaking the Self-Echo Ceiling)**:
   - Distilling almost purely from shallow self-search scores (e.g., `94% search_eval + 6% terminal_outcome`) hits an early plateau because the student merely memorizes its teacher's systematic blind spots ("student grading its own homework").
   - Anchor targets to **~50% search evaluation + ~50% true terminal outcome**:
     $$y = 0.5 \cdot \sigma(\text{search\_eval} / \tau) + 0.5 \cdot z_{\text{outcome}}$$
   - Switching from ~94/6 to **50/50** reliably breaks distillation plateaus.
3. **Keep a Diverse Accumulated Replay Pool (Avoid the "Pure Elite Data Trap")**:
   - **Do NOT delete older generation shards** to train exclusively on the latest strongest teacher's self-play.
   - Pure elite-only datasets routinely *lose* head-to-head against mixed multi-generation pools (e.g., 0:3 across seeds): earlier shards preserve off-beat openings, sub-optimal lines, and mistake-punishment positions that top-vs-top self-play never visits—critical for crushing imperfect human opponents.
4. **Mandatory Training-Log Audit When Scaling Pool Size 5×–10×**:
   - When a ~15K-param NNUE moves from 200K positions (`~13 samples/param`) to 2.5M+ positions (`~170 samples/param`), overfitting risk drops near zero, and legacy small-data hyperparameters create a **false plateau** (or even negative Elo regression!).
   - Always run `scripts/eval_power.py log-audit` to check two silent ceilings:
     - **Premature Cosine Cutoff**: `best_epoch` landing at `22–24 / 24` (`>=88%` of `max_epochs`) with a still-steep negative `val_loss` slope -> double `max_epochs` (`24 -> 48`).
     - **Legacy Weight-Decay Drag**: `weight_decay = 1e-4` tuned for 200K data strangles a tiny 15K-param net at 2.5M+ samples -> relax to `1e-5`.
   - Fixing both false-ceiling bugs together has turned `-14 Elo` dips into **+400 to +500+ Elo** breakthroughs on the exact same architecture and dataset.

---

## 3. Track 2A & 2B: Compact AlphaZero (CPU-Only or Single GPU)

### Split-Runtime Engineering (Makes CPU-Only Self-Play Viable)
For compact games (`<=300` input floats, `<=250` discrete actions), self-play spends >95% of wall-clock time on tiny forward passes where Python/PyTorch dispatch overhead dominates:
- **Self-play & Inference (Compiled Rust/C++)**: Implement the rules engine, PUCT search, **exact per-game evaluation memo**, and the neural forward pass directly in Rust/C++ (compiled with AVX2/NEON or WASM SIMD + column-major zero-input skipping).
- **Training (Python / PyTorch)**: Read binary sample shards, run batched SGD updates (`lr=0.02 -> 0.002 -> 0.0002 -> 0.00005` across staged runs), export raw flat weights + a mandatory parity sidecar file.
- **Network Architecture**: **Normalization-free residual MLP** (`4` residual blocks × `256` width, ~500K–700K params; value head `256 -> 64 -> 1` with `tanh`; masked policy head). Omitting BatchNorm/LayerNorm guarantees zero train/eval divergence between PyTorch and Rust/WASM.
- **Anti-Memorization Checklist**:
  1. Target a **sample-reuse ratio of ~2×–4×** (e.g., 3,000 games/generation, sliding window of 20 generations, ~1,000 minibatch steps/generation). Never rely on symmetry permutation augmentation alone—it hides slot order without preventing the network from memorizing unique board/score combinations.
  2. Attach **training-only auxiliary heads** (final score margin + final board/structure occupancy, weighted ~0.5 each) that are stripped on export.
  3. Enable **KataGo-style Playout Cap Randomization** (e.g., 25% full search at 400–1,000 sims for policy+value, 75% fast search at 100 sims for value-only).
  4. **Gumbel vs PUCT**: Use Gumbel Sequential Halving *only* if self-play budget is <=200 sims (with small root candidate count `m = 4–16`); once searching >=1,000 sims, standard PUCT is stronger.

---

## 4. Stochastic Round-Boundary Architecture (Deterministic Within Rounds, Random Between Rounds)

Many modern Eurogames have **zero randomness during a round** and inject chance **only once per round** (when refilling markets, flipping offers, or redrawing from a bag/deck). Exploiting this structure cleanly avoids both information leakage and chance-node tree explosion:

### A. Pre-Deal Boundary Stopping + Boundary-Weighted Loss
1. **Leaf Rule**: Stop MCTS expansion the instant a move ends the current round. Never step the engine through the stochastic refill inside the search tree (otherwise the search illegally peeks at the true hidden draw order!).
2. **Pre-Deal Canonical View**: Evaluate the boundary leaf using a `pre_deal_view` observation representing the **post-round scored state immediately before the refill**, containing only public remaining-pool counts. The value head therefore learns the true **expected value averaged over all possible next-round deals**.
3. **Boundary-Weighted Value Loss**: Tag samples as `kind = MOVE (0)` or `kind = BOUNDARY (1)` and apply a higher value-loss weight (`boundary_weight > 1.0`) to boundary samples, because every within-round tree leaf terminates on a boundary valuation. Policy loss is masked to `kind == MOVE` only.

### B. Two-Pass Past-Boundary Refinement (Breaking Late-Round Horizon Plateaus)
Value-panel diagnostics routinely show that pre-deal valuation becomes nearly exact on early round boundaries while stubbornly plateauing on the **penultimate-to-final round boundary**—making 10×–60× more Pass-1 simulations pay almost zero Elo there. Break this ceiling at inference time:
1. Run **Pass 1 search** as usual (stopping at the round boundary).
2. On the critical penultimate round (only while enough remaining moves exist), select the **top-`K` most-visited boundary leaves** from Pass 1.
3. Draw a **shared pool of `D` future deals** (e.g., `D = 8–32`) from public pool counts using Common Random Numbers (same sampled deals evaluated across every candidate boundary leaf to cancel sampling variance).
4. For each `(leaf, sampled_deal)` pair, compute a fast refined value combining:
   - `v_dealt`: single forward pass of the value network on the dealt state, and
   - `m_rollout`: score margin from a **fast greedy policy rollout** to round/game end, mapped via `tanh(m_rollout / sigma)`.
   - Fit linear blend weights + `sigma` offline via 5-fold cross-validation against a **noise-corrected multi-replay value panel** (see `evaluation-and-diagnostics.md`).
5. Run a quick **Pass 2 search** using the refined boundary leaf values in place of raw Pass-1 pre-deal values. Consistently outperforms spending the same wall-clock time on a much deeper Pass-1 search (+30+ Elo at time parity).

### C. Conservative Exact Endgame Proof Overlay (Inference-Only Finisher)
When an endgame trigger becomes reachable within the current deterministic round, append a **node-capped exact Alpha-Beta solver** *after* MCTS finishes:
1. **Trigger Gate**: Activate only when a deterministic rule check confirms at least one legal sequence can terminate the game at the end of the current round.
2. **Round-Local Compact Transposition Key**: Hash only fields that can mutate *within* the current round (omit scores, permanent completed board structures, round index, and hidden draw pools—dramatically shrinking key size and hash cost).
3. **Zero-Leakage Conservative Boundary Scoring**: Any line that finishes the round *without* ending the game hits the next stochastic refill and has no exact outcome. Score it conservatively as:
   - `BELOW_LOSS` (worse than a proven loss) when proving a move is a **forced win** or **forced >=draw**;
   - `ABOVE_WIN` (better than a proven win) when proving a move is a **forced loss**.
   This mathematically guarantees the solver **never reads hidden future deals**.
4. **Strict Override Rule**: If the node cap (e.g., 200K–500K nodes, zero wall-clock reads for determinism) expires, abandon the proof and keep MCTS's move. Otherwise override MCTS's move **only** with a **proven win**, or—if MCTS's move is a proven loss—with a move **proven to at least draw**. Keep the proof strictly out of self-play and network evaluation (+35–50 Elo free at <4% average move overhead).

---

## 5. Track 3: Maskable PPO (High-Stochasticity / Multiplayer T2B)

When dice rolls, hidden objective cards, or 3–4P trading make deep tree search noisy:
1. **Vectorized Batched Environment**: Run 64–512 concurrent games in a GIL-free Rust/PyO3 `BatchEnv` with exact action masks (`-1e9` applied to illegal logits before softmax).
2. **Multi-Seat Self-Play Pool**:
   - Play 70–80% against the latest policy and 20–30% against sampled historical checkpoints to prevent rock-paper-scissors cycling.
3. **Reward Design**:
   - Primary: Terminal win-share (e.g., `1st = +1`, `4th = -1`, or rank-normalized) + small calibrated final-score margin (`0.05–0.15 × normalized_VP`).
   - Avoid dense hand-crafted per-turn shaping once the agent learns legal scoring—it biases tempo decisions.
4. **Hyperparameter Starting Point**:
   - `gamma = 0.995–1.0`, `gae_lambda = 0.95`, `clip = 0.2`, `entropy_coef = 0.01`, `epochs = 2–4`, `target_kl = 0.02–0.03`.
   - Optional **CTDE Critic** (feeds hidden opponent goals/hands to value head only during training) lowers gradient variance for free.
