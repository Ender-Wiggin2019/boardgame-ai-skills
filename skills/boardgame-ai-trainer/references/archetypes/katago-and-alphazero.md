# Archetype: KataGo & AlphaZero Paradigm (Spatial T1, Gumbel AZ & Multi-Seat IS-MCTS)

**Applies to**:
1. **Direct KataGo-Class Pipeline**: 2-player, zero-sum, spatial/grid perfect-information games with large branching factors and territorial/global scoring (e.g., Go, Hex, Amazons, Havannah, large-board abstracts).
2. **Transferable KataGo + AlphaZero Recipe**: Modern 2–4 player board games (T2A–T4A) using neural-guided MCTS or IS-MCTS.

### Execution Priority Staging

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Compiled Rust/C++ engine + batched GPU server + side-to-move symmetry test; ResNet + Global Pooling (`b6c96` on T2) with Policy + WDL + Ownership/Score heads; Playout Cap Randomization; `reuse-ratio` in `2x–4x`; no promotion gate; Fixed Calibrated Anchors. | Land clean high-throughput self-play before adding search tweaks. |
| **P1 — M3 Upgrades** | Forced Playouts + Policy Target Pruning (ablate in 3–4P!); exact per-game eval memo; staged SGD LR step-down (`lr/10 -> lr/100 -> lr/200`); widen ResNet ONLY after Value-Headroom Diagnostic confirms saturation. | Add one change at a time under powered paired evaluation. |
| **P2 — M4 Finishers** | Same-architecture ensemble distillation, stateless tree layout, Theil-Sen latency budgeting for production playouts. | Apply post-plateau / deployment only. |
| **Explicitly Avoid** | **The "Go Hammer" Trap**: forcing heavy KataGo ResNet+MCTS onto compact 2P tactical games (`<=80` branching, non-spatial); Gumbel search at `>=1,000` sims; rolling champions' pool Elo yardsticks; `>=10x` sample reuse. | Switch compact 2P tactical games to `light-euro-fast-track.md` Track 1B (Tiny NNUE + Alpha-Beta). |

> **Avoiding the "Go Hammer" Trap**: KataGo shines on **large-branching spatial/territorial grids** (Go, Hex, large abstracts) where static evaluation requires spatial CNN receptive fields and Alpha-Beta branching explodes. On **compact 2P deterministic-within-round tactical games** (`<=80` moves, non-grid scoring), heavy ResNet+MCTS runs 1,000× fewer nodes/sec than a `<30 KB` L1/L2-cache NNUE + Alpha-Beta engine and frequently stalls for months while the NNUE reaches superhuman play on CPU in ~1 week.

---

## 1. Why Choose KataGo Over Vanilla AlphaZero

Vanilla AlphaZero learns *only* from sparse binary win/loss outcomes (+1/-1) and spends full MCTS simulation budgets on every single move. **KataGo** solves both inefficiencies, routinely achieving **5×–20× faster convergence** on identical hardware:

| KataGo Innovation | Mechanism | Transferability Beyond Go |
|---|---|---|
| **Playout Cap Randomization (PCR)** | Run full search (e.g., 200–600 sims) on ~25% of turns (record **policy + value**) and fast search (e.g., 50 sims) on ~75% of turns (record **value only**, or skip policy loss). | **Universal (Must-Have)**: Eliminates value-head memorization and multiplies value training coverage 3×–4× in *every* MCTS board game. |
| **Auxiliary Score / Margin & Ownership Heads** | Predict continuous expected score margin, full score distribution (e.g., binned/HL-Gauss), and per-cell territory/ownership alongside win/loss probability. | **High**: Even in non-grid Eurogames, predicting per-seat score margin / VP breakdown stabilizes the backbone and prevents losing agents from throwing games. |
| **Global Pooling Layers** | Pool spatial feature maps (`mean`, `max`, `mean*(sqrt(area)-c)`) and project back as channel biases inside residual blocks. | **High for spatial boards**: Lets local CNN filters reason about global counts (score lead, remaining turns, shared pools, passes). |
| **Forced Playouts & Policy Target Pruning** | Force minimum visits on high-prior root moves during self-play to ensure exploration, then prune forced visits out of the policy training target. | **Conditional**: Strong in 2P deterministic trees; **ablate before keeping** in noisy 3–4P hidden-info games where it is often neutral. |
| **Variable Rule / Board-Size / Komi Conditioning** | Train one network across varied board sizes, starting handicaps, or scoring offsets. | **Medium**: Great for scalable grid games and curriculum warm-starts (e.g., train smaller board first -> transfer to full board). |

---

## 2. Direct KataGo-Class Architecture & Loop (Spatial 2P Games)

1. **Engine**: Compiled Rust/C++ with fast legal-move masks, superko/cycle detection, and batched GPU evaluation server (CUDA Graphs / TensorRT / ONNX).
2. **Network**:
   - **T2 Consumer GPU**: Compact ResNet + Global Pooling (`b6c96` to `b10c128`, ~0.8M–2.5M params).
   - **T3–T4 GPU**: Nested-Bottleneck ResNet + Global Pooling (`b18c384`+, 10M–40M+ params).
   - **Heads**: Policy logits (over board + pass), Win/Draw/Loss value head, Score-mean + Score-std / distributional head, optional per-cell ownership auxiliary head.
3. **Training Loop**:
   - **No Promotion Gate**: Always generate self-play with the latest network (eliminates 30–40% wasted gating time); optionally mix 20–30% recent historical checkpoints if cyclical forgetting appears.
   - **Control Sample-Reuse Ratio Explicitly**: Compute `reuse = (steps_per_gen * batch_size) / (window_games * decisions_per_game)` using `scripts/eval_power.py reuse-ratio`. Keep effective reuse around **2×–4×**; values >=10×–18× cause severe value-head memorization even with symmetry augmentation enabled.
   - **Training-Only Zero-Cost Auxiliary Heads**: Attach auxiliary heads to the trunk during training to predict rich terminal signals (e.g., normalized final score margin `margin / scale` and binary/continuous final board occupancy/structure, weighted ~0.25–0.5 each), and **do not export them** into inference checkpoints. When adding them mid-lineage over a sliding buffer whose older shards lack aux labels, gate the aux loss with a per-sample `has_aux` mask so supervision phases in smoothly without restarting from scratch.
   - **Staged Step-Down LR Schedule (SGD + Momentum)**: On SGD+momentum loops (`momentum=0.9`, `weight_decay=1e-4`), a plateau at initial LR (e.g., `0.02`) is often an optimizer noise floor rather than a capacity ceiling. Keep weights, buffer, and momentum buffers intact while stepping **only the learning rate** down in discrete runs (`lr -> lr/10 -> lr/100 -> lr/200 -> lr/400`), letting each stage run until your stopping rule fires. This single lever routinely unlocks **+150 to +350 Elo** after the initial plateau.
   - **Value Target Blend**: `0.5 * terminal_outcome + 0.5 * root_search_value` (or TD-lambda blend) lowers gradient variance substantially in noisy games. Note: in compact deterministic-round games, ablate search-value blending carefully—pure terminal outcomes + Playout Cap + auxiliary heads can outperform blended targets if the value head underfits late-game boundaries.

---

## 3. Gumbel AlphaZero vs PUCT: Exact Regime Boundaries

Gumbel AlphaZero uses **Gumbel-Top-k + Sequential Halving** at the root and completed-Q policy targets (`softmax(logits + sigma(completed_Q))`). Treat it as a **low-simulation specialist**, NOT a universal drop-in upgrade over PUCT:

| Simulation Budget / Move | Winner | Critical Parameter & Failure Mode |
|---|---|---|
| **Tiny (8–32 sims)** | **Gumbel (+90 to +160 Elo)** | **Keep considered root actions `m` small relative to total budget** (e.g., `m = 4–8` at 16 sims). Setting `m = 16` at 16 sims gives each candidate 1 visit—degenerating into a 1-ply search that loses to PUCT! |
| **Moderate (64–200 sims)** | **Gumbel (+30 to +65 Elo)** | Set `m = 16` (at 64 sims, `m = 32` already regresses). Set `gumbel_scale = 0` for deterministic eval/play; `scale = 1` is only for self-play exploration. |
| **High (>=1,000 sims)** | **PUCT (+50+ Elo over Gumbel)** | Sequential halving spreads budget across bracket stages instead of focusing deeply on the best variations; switching a high-sim search to Gumbel makes full-strength play *weaker*. |
| **Multi-Player (3–4P) Non-Zero-Sum** | **Usually PUCT** | Min-max Q-rescaling inside Gumbel targets can become overly sharp under multi-seat variance; always benchmark against tuned PUCT (`c_puct = 0.5–1.0`). |

---

## 4. Lossless Search Acceleration & Memory Engineering (Bit-Identical)

When a deterministic neural forward pass is a pure function of `(observation, legal_mask)`, two pure-engineering patterns yield massive speedups and RAM reductions with **zero algorithmic approximation**:

1. **Per-Game Exact Evaluation Memo (55–60% Call Elimination)**:
   - Maintain a hash table (`Memo`) per game (shared across moves of that game—both intra-search transpositions AND subtrees carried over to subsequent plies hit the cache; empirical hit rates reach **55–60%**!).
   - **Compact Dictionary-Coded Keys**: Board observation vectors typically contain only ~20–100 distinct discrete float values (normalized small counts/flags). Map the first 255 distinct float bit-patterns encountered in a game to 1-byte codes (`0..254`, with `255` + 4 raw bytes as escape). Keys shrink by ~4× while remaining an **exact bijection** of the raw float array + legal mask.
   - Because cached outputs are exact, search visit counts and self-play samples stay **bit-identical** to an uncached run.
2. **Stateless MCTS Tree Node Layout (-25–30% Peak RAM)**:
   - Store **no game state inside MCTS tree nodes**; replay the short move path from the root during selection (trivial cost for games with <=80 plies/round).
   - Store each action's visit count and value sum on the **child node** only after that action is actually taken (unvisited legal actions store only `(action_id, prior)`). Lets 100K–200K-simulation trees fit inside **~50 MB** in a browser WebAssembly worker.

---

## 5. Adapting AlphaZero / KataGo to Multi-Player Imperfect-Info Board Games

When moving from 2P perfect-info to 3–4P hidden-info board games:
1. **Information-Set MCTS (IS-MCTS) + Determinization**: Resample hidden hands/decks per simulation (or run root-level ensemble determinization) while aggregating statistics over legal moves in the acting player's information set.
2. **Multi-Seat Value Vector**: Output an `N`-dimensional vector (e.g., `softmax` over win-shares for all `N` seats + per-seat normalized score margins). At every tree node, backpropagate and select using **the acting seat's own index**—never apply 2P sign-flipping!
3. **Composite Search Utility**:
   - `U_seat = win_share[seat] + alpha * normalized_score_margin[seat]` (typical `alpha = 0.2–0.35`).
   - Prevents agents who think their win probability dropped near zero from making erratic, kingmaking moves.
4. **PUCT Exploration Tuning**: Sweep `c_puct` early (e.g., `0.25, 0.5, 0.8, 1.25`); in multi-player games with moderate branching, `c_puct ~ 0.5` frequently beats the classic `1.25`.
5. **Root Diversity**: Sample moves proportionally to visit counts (temperature `T=1`) during opening turns + Dirichlet root noise, then switch to greedy (`T->0`) in mid/late game.
