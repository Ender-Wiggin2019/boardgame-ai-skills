# Archetype: Classic Perfect-Information Search & NNUE (T0 – Tactical T1)

**Applies to**: 2-player, zero-sum, deterministic, perfect-information games with sharp tactical lines or small-to-medium branching factors (e.g., Tic-Tac-Toe, Connect Four, Checkers, Othello, Chess, Xiangqi, Shogi).

### Execution Priority Staging

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Bitboard make/unmake engine + `O(1)` Zobrist hash; **side-to-move perspective symmetry test** (`V(A,B)+V(B,A) ≈ 0`); Iterative-Deepening Negamax + L3-cache-fit TT + Quiescence + move ordering; small `int16` NNUE trained on **50/50 search eval + true outcome** over a diverse pool; paired SPRT harness. | Lock fidelity, zero perspective bugs, and L3-fit TT speed before adding reductions. |
| **P1 — M3 Upgrades** | LMR (exempting forcing captures/checks), RFP, FP, aspiration windows (add ONE at a time via equal-time SPRT); multi-generation bootstrapping retaining older diverse shards; `eval_power.py log-audit` when scaling data 5×–10×. | Evaluate **strictly under equal wall-clock time**—never promote a slower wider NNUE on offline `val_loss` alone. |
| **P2 — M4 Finishers** | AVX2/NEON/WASM SIMD zero-input skipping, Syzygy / retrograde endgame tablebases, exact endgame proof overlay. | Apply only after main search+NNUE matures. |
| **Explicitly Avoid** | Oversized DRAM-spilling TTs (32–128 MB on small L3 CPUs); widening leaf NNUEs despite 25–45% NPS drop; purging older generations into a pure-elite-only training pool; naive 95% self-search / 5% outcome targets. | Proven equal-time Elo traps. |

---

## 1. Decision Split: Pure Alpha-Beta vs NNUE vs Lightweight AlphaZero

| Sub-Type | Recommended Recipe | Why |
|---|---|---|
| **T0 Tiny/Small State Space** (Tic-Tac-Toe, Connect Four, Checkers, Othello) | **Bitboard + Iterative-Deepening Alpha-Beta + L3-Fit Transposition Table + Compact Heuristic** (or exact endgame solver) | Evaluates 1M–50M nodes/sec on CPU; reaches superhuman or solved strength with zero GPU training. |
| **T1 Sharp Tactical Games** (Chess, Xiangqi, Shogi) | **Alpha-Beta (LMR/RFP/FP + L3-Fit TT) + NNUE** (Efficiently Updatable Neural Network) | Deep tactical sequences (10–25+ plies) require microsecond `int16` leaf evaluation (`O(1)` incremental accumulator updates per move) that deep CNNs cannot match on CPU. |
| **Domain-Free Baseline / Education** (Othello, Connect Four, small Chess variants) | **Lightweight AlphaZero** (`small ResNet/CNN + PUCT MCTS`) | Requires zero handcrafted evaluation features; trains to superhuman level on T0 games in 1–4 hours on a single consumer GPU. |

---

## 2. Core Engineering Recipe: Alpha-Beta + NNUE

### Engine Representation
- Represent the board using **64-bit / 128-bit bitboards** (or compact incremental arrays) with **make/unmake move** rather than deep state cloning.
- Maintain a **Zobrist hash** updated incrementally in `O(1)` per move for transposition table lookups.
- **Side-to-Move Leaf Perspective Invariant**: Always encode `evaluate_leaf()` from **`state.side_to_move()`** (`[STM, OPP]`) and negate if `stm != root_player`. Encoding from `root_player` feeds inverted features at odd plies, producing a violent alternating-turn **sawtooth win-rate trace** and silently costing ~70–80+ Elo. Gate M0 with `|V(A, B) + V(B, A)| < 1e-4`.

### Search Stack (Add Incrementally, Testing Each via Equal-Time SPRT)
1. **Negamax + Alpha-Beta Pruning** + **Iterative Deepening** (enables strict wall-clock budgeting and move ordering).
2. **CPU L3-Cache-Fit Transposition Table (TT)**: Store best move, depth, score, and bound type (`EXACT`, `LOWER`, `UPPER`). **Sweep TT sizes (`2, 4, 8, 16, 32 MB`) on target hardware**: a TT that spills out of CPU L3 cache into DRAM (~10× slower random latency) can deliver `1.00×` or *negative* speedup vs a compact L3-resident table (~4 MB on laptop CPUs).
3. **Move Ordering** (biggest pruning multiplier): TT move -> winning captures (MVV-LVA / SEE) -> killer moves -> history heuristic.
4. **Quiescence Search**: Search tactical captures/checks at horizon nodes to eliminate the horizon effect.
5. **Selective Pruning & Reductions (Add One-by-One via Equal-Time SPRT)**:
   - **LMR (Late Move Reductions)**: Reduce depth (e.g., by 2 plies) for late quiet moves and re-search at full depth if beating `alpha`, **strictly exempting forcing moves (captures, checks, promotions)**.
   - **RFP (Reverse Futility Pruning)** at depth `1..2` when `static_eval >= beta + margin * d`, and **FP (Futility Pruning)** skipping quiet late moves far below `alpha` (exempting forcing moves).
   - Null-Move Pruning (watch for zugzwang) & Aspiration Windows.

### NNUE Training Pipeline
1. **Sparse Feature Set**: Encode relative piece-square interactions (e.g., King-bucketed Piece-Square features or board-symmetric sparse binary indices) so moving one piece flips only 2–4 input bits.
2. **Cache-Friendly Architecture & Equal-Wall-Clock Sizing Law**:
   - Sparse input -> incrementally-updated accumulator (`64–1024` int16 depending on game size; keep ultra-compact `<30–60 KB` L1/L2-resident for small tactical games) with clipped ReLU (`SCReLU`) -> 2 tiny dense hidden layers (`32 -> 32 -> 1`), quantized to `int8/int16` for CPU SIMD (AVX2 / NEON / WASM SIMD).
   - **Small-Fast-Deep vs Big-Slow-Shallow**: Never promote a wider NNUE solely because offline `val_loss` drops—if widening cuts nodes/sec by 20–45%, the lost search ply frequently **reduces equal-time Elo**. Always test width changes at equal wall-clock time.
3. **50/50 Hybrid Target Blend & Diverse Replay Pool**:
   - Generate quiet (non-tactical) positions via self-play using an initial heuristic Alpha-Beta engine (random opening plies + search).
   - Label each position with a balanced blend of **~50% search score** (`0.5 * sigmoid(eval / tau)`) and **~50% true terminal outcome** (`0.5 * WDL`). Avoid ~95/5 pure search-eval distillation, which hits a self-reinforcing ceiling.
   - **Keep Diverse Older Generations in the Pool**: Do *not* purge earlier generations to train solely on the latest elite teacher's games—older shards preserve off-beat lines and tactical blunders so the NNUE learns how to punish suboptimal play.
4. **Iterative Bootstrapping & Log Audit**: Replace heuristic eval with NNUE v1 -> generate cleaner higher-depth self-play -> train NNUE v2 (2–4 generations yield massive Elo jumps). Whenever the accumulated dataset grows 5×–10× (`samples/param > 100`), run `scripts/eval_power.py log-audit` to catch **premature cosine LR cutoff** (`best_epoch` hitting `>=88%` of `max_epochs`) and **legacy small-data `weight_decay` drag** (`1e-4 -> 1e-5`).

---

## 3. Common Pitfalls & Guardrails
- **Never skip quiescence search** in tactical capture games—static leaf evaluation right before a recapture ruins search accuracy.
- **Filter tactical/in-check positions** when training NNUE evaluation heads; train primarily on quiet positions where static evaluation is meaningful.
- **Evaluate via Equal-Time SPRT** (`scripts/eval_power.py sprt`) with diverse opening books (fixed 2-game paired color swaps per opening) and Wilson Score 95% CIs (`eval_power.py analyze`) so every pruning tweak and width change is proven to add real wall-clock Elo.
