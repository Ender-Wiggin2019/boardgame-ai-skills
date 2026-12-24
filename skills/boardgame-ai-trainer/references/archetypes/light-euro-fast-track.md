# Archetype: Light & Mid-Weight Modern Eurogames Fast Track (T2A & T2B)

**Applies to**: Clean-rule modern tabletop games with 2–4 players, short-to-medium horizons (20–80 turns), moderate action spaces (20–200 legal moves), and localized randomness (bag draws, tile flips, market refills, dice)—such as tile-drafting games (e.g., Azul), gem/card engine builders (e.g., Splendor), spatial tile-laying games (e.g., Cascadia), route-building games (e.g., Ticket to Ride), and dice-resource trading games (e.g., Catan).

> **Core philosophy**: Do not over-engineer T2 games with T4 infrastructure. A crisp Rust/C++ engine (<1,500 LOC) unlocks superhuman or top-club play in **hours to 2 days** on consumer hardware.

---

## 1. Choosing Between the Four Fast-Track Recipes

| Recipe | Compute Needed | Best Fit Within T2 | Expected Time to Strong Bot |
|---|---|---|---|
| **Track 1: Search + CMA-ES Heuristic Tuning** | **T1 CPU-only** | Low-hidden-info tactical/drafting Euros needing a fast baseline | **2–8 hours** |
| **Track 2A: CPU-Only Compact AlphaZero** | **T1 CPU-only** (4–8 core laptop) | Compact-state T2A games (`<=300` inputs, `<=250` actions) aiming for domain-free expert play & zero-server WASM deploy | **3–7 days** |
| **Track 2B: GPU Compact AlphaZero / Gumbel AZ** | **T2 Single Consumer GPU** | Public-board / low-stochasticity Euros (T2A) aiming for superhuman play | **6–48 hours** |
| **Track 3: Maskable PPO (Vectorized Env)** | **T2 Single Consumer GPU** | High-stochasticity, hidden-goal, or 3–4P blocking/dice Euros (T2B: route/dice games) | **12–72 hours** |

---

## 2. Track 1: Expectimax / Determinized MCTS + CMA-ES (Zero GPU)

1. **Fast Compiled Engine**: Implement the game in Rust/C++ with zero heap allocation in the step loop (target >10,000 games/sec random playout or >50,000 states/sec).
2. **Compact Heuristic Evaluation (10–30 interpretable features)**:
   - Immediate score + end-game bonus progress (row/column/set completion potential).
   - Engine efficiency (cost discounts, income rate, action economy, flexibility).
   - Penalty/risk terms (overflow/floor penalties, blocked slots, tempo remaining until endgame trigger).
3. **Search Backbone**:
   - **Within-round deterministic phase** (e.g., tile-drafting after factories are revealed): run **Alpha-Beta / Expectimax** to round end! Often the entire remaining round fits cleanly in a shallow exact search.
   - **Across-round stochastic transitions** (bag draws / card reveals): use **Expectimax** (sampling K=4–16 representative draws) or **Determinized MCTS** with a chance-node branching cap.
4. **Automated Weight Optimization (CMA-ES)**:
   - Parameterize your 10–30 heuristic weights as a real vector `theta`.
   - Optimize `theta` via **CMA-ES** (or evolutionary tournament) using paired duplicate-deal matches against a rotating hall-of-fame pool of past elites.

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
