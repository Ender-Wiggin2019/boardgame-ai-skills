# Archetype: Heavy Multi-Player Modern Eurogames (T4A)

**Applies to**: 1–4 player heavy strategy Eurogames featuring economic networks, shared resource markets, delayed multi-era scoring, 50–300 unique cards/buildings/technologies, multi-step nested prompts, and non-zero-sum multiplayer interaction (kingmaking, blocking, shared-infrastructure feeding).

Choose your exact recipe based on **Hardware Tier × Human Data Availability** (use the committed `selected_recipe_id` from `ai-blueprint.json`).

---

## 0. Six First-Principles Laws for Heavy Multi-Entity Eurogames

Before picking a loop, lock in these six structural laws—violating them is the #1 reason heavy-Euro AIs stall in local plateaus, bloat to 50k+ LOC of conflicting patches, or burn 3× more CPU at inference for worse play:

1. **Lossless Atomic Entity Table (`N × d`) + Raw Linear Skip (Zero Handcrafted Strategic Features)**:
   - In modern Eurogames, dependencies are **globally cross-category**, not local 2-hop graph neighborhoods: a single build slot depends simultaneously on a distant link, a global resource market cell, a bonus token, a player's cash, and the turn clock.
   - Feed raw lossless integer board facts via `asinh(x)`, give **every atomic game object its own row** (every board slot, link/edge, market cell, card/merchant, player, plus **objective** and **remaining-actions** rows), project to `d = 64–128`, apply **1–2 layers of global Self-Attention**, and fuse with a **direct `asinh(x)` raw linear skip** (`~1.5M–3M` total params).
   - **Stop engineering derived strategic ratios, explicit clock extras, or static map-edge biases once raw state is lossless**—static map coordinates are already encoded by row index, clocks are readable from raw state, and handcrafted feature layers add silent bug surface for ~0 gain. Verify capacity with a **100-game overfit check** (`<0.5%` error proves capacity is NOT the bottleneck!).
2. **One-Shot Factored Command Grammar + Whole-Command Single PPO Ratio Clip**:
   - Factor each complete turn command into a rule-masked sequence of semantic words (first word selects action+location—median `~30–60` legal choices instead of `10k–1M` full combos; subsequent words select card, payments, cubes, optional 2nd track).
   - Read the board **once**, emit `T` lightweight tail query vectors in one MLP pass to resolve all remaining sub-words via cheap dot-products against word keys while **re-querying exact legal masks after every payment/resource spend** (~3.5×–4× more decisions/hour than per-word trunk calls, and eliminates split discard/payment heuristics).
   - **Critical PPO Mechanic**: Sum log-probabilities across all **non-forced** words in the command (forced choices add `0`) and **clip the PPO importance ratio ONCE per complete command**—never per word! Per-word clipping distorts credit assignment in favor of complex multi-word actions.
3. **Pure-Terminal Residual Value + Non-Saturating / Mildly Convex Payoff Utility**:
   - **Rules settle what is on the board; the network predicts only the uncertain future residual** (`final = rules_settled_points + scale * net.value(h)`). Never blend TD or search self-estimates into long-horizon value targets ("grading your own homework" freezes move discrimination!). Use GAE (`λ=0.95`) strictly for advantages while fitting value heads **100% to real terminal outcomes** (with `~3×` value-head LR, zero weight decay in long self-play, and KL-adaptive LR).
   - **Never cap elite upside with saturating utilities (`tanh`/`arctan`)**: saturating gradients kill the drive to push top score ceilings. Use linear or **mildly convex upside utility** above strong-play thresholds, plus an explicit **objective context row** toggling absolute score vs **composite lead** (`0.5 * min_gap_to_best_rival + 0.5 * mean_gap`).
4. **Before-State vs Afterstate Information Asymmetry (Why Rollout-Argmax Copying Fails & What Works Instead)**:
   - Empirically, the **before-state** explains only a tiny fraction (`~1%–2%`) of the true difference among competing candidate moves, whereas the **afterstate** explains `~4×–8×` more (`~7%–9%`). Consequently, **supervised cross-entropy imitation of noisy rollout/search `argmax` winners into the before-state policy repeatedly loses strength!**
   - Use two specialized mechanisms matched to each state type:
     - **Before-State Policy Refinement -> Common-Deal Counterfactual Policy Gradient**: Pick top `K` likely first words, give all `K` the **exact same reshuffled hidden deal**, average mid-horizon evaluations (own actions 4–8) to get `y_i`, subtract the old policy's weighted mean `E_old[y]`, and directly maximize `sum(p_new * (y - E_old[y])) - β * KL(p_old || p_new)` while anchoring tail logits and value outputs.
     - **Afterstate Evaluation -> Within-Decision Centered Judge + Legal-Follow-Up Correction (Root-Only!)**: Train a dedicated afterstate judge strictly on **within-decision centered squared error** (subtract weighted per-decision mean from both predictions and targets so 100% of capacity learns *relative candidate order*, not noisy global score levels!). Freeze the judge and attach a lightweight cross-attention **Correction Head** reading the engine's enumerated **legal follow-up action table** (cost + immediate payoff rows) trained via **pairwise Smooth-L1 loss**. **Hard OOD Boundary**: invoke this judge **strictly at the root** (single look & within-turn pairs)—never inside deep rollouts (steps 4–8), where OOD drift degrades accuracy and loses points!
5. **Orthogonal 4-Role Network Decoupling & Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net**:
   - **Never force one monolithic 8M network to handle root proposal, afterstate ranking, multi-style rollouts, and global scoring.** Split cleanly into **4 orthogonal, single-purpose roles**: (1) Intuition Policy + Residual Value (`~2–3M`), (2) Counterfactual Policy Refinement (refines #1), (3) Root-Only Afterstate Relative Judge + Legal-Follow-Up Correction (`~3–4M`), and (4) **Incremental Running-Sum Rollout Net**.
   - **Optimize work per move, not parameter count**: For CPU/WASM multi-world rollouts, distill a high-capacity (`~2–4M` param) **NNUE-Style Incremental Running-Sum MLP-Mixer**:
     - Each simulated seat caches its first-layer wide accumulator and entity-part accumulators; each step applies an **incremental diff update** over **only the few changed input indices (`x_new != x_old`)**; sister candidates sharing the same deal clone their parent's accumulators directly.
     - Replace $O(N^2)$ Self-Attention with a tiny channel MLP-Mixer, and host **4–5 distinct opponent styles inside ONE shared network** via tiny per-style biases/projections (~3× faster than juggling separate opponent nets!).
6. **Decouple RL Throughput, Cache Offline Rollout Corpora, and Obey Empirical Anti-Dogma Laws**:
   - **Throughput**: Decouple Stage-2 RL from slow MCTS (`300–600 games/hr`) into **512–1,024-table search-free batched On-Policy PPO** (`50k–250k+ games/hr`, 100×–500× faster) with a **50/50 mirror + frozen multi-objective league** + behavioral telemetry. For multi-pass counterfactual / judge / correction stages (`3–10` epochs), **generate and cache the rollout corpus once**—regenerating rollouts online per minibatch wastes `10×–40×` compute!
   - **Anti-Dogma Red Lines (Empirically Proven Traps)**:
     - **Never push winning archetype plans** (e.g., archetype-routing priors / FiLM nudges toward lines seen in high-scoring games): *"A winning plan is the result of favorable cards and openings, not the cause"*—even gentle pushing consistently loses strength.
     - **Never replace expected mean with CVaR / worst-quartile rollout selection**: across sampled worlds, the **mean** beats pessimistic tail selection; caution fails to save bad deals and kills upside on good ones.
     - **Never optimize global absolute score MAE at the expense of within-decision ordering**: big absolute-MAE reductions yield negligible gameplay gain unless candidate ordering improves.
     - **Keep core code lean (<5k–10k LOC)** and delete every feature, loss term, or search heuristic that fails a statistically powered paired CI.

### Execution Priority Staging

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Byte-identical zero-allocation Rust/C++ engine (**~1–2 KB fixed struct**, >100k–400k steps/s, zero JSON) + unified legal word-masking + zero-leakage test; ONE committed recipe (`Recipe A` CPU Lookahead+GBDT, `Recipe B1/B2` Verified-SL Cold Start -> Decoupled PPO, or `Recipe C` Atomic Entity Table + MCTS Bootstrap -> Search-Free PPO); **lossless raw inputs + raw `asinh` skip (0 handcrafted strategic features)**; **whole-command single PPO clip**; **100% pure terminal residual targets + non-saturating/mildly convex utility**; powered paired harness (`eval_power.py`). | Lossless representation, pure terminal residual targets, whole-command PPO math, and >50k+ games/hr throughput architecture first. |
| **P1 — M3 Upgrades** | Run **100-game overfit capacity test** & **within-decision relative ranking check**; scale via **512–1,024-table search-free On-Policy PPO** (`GAE λ=0.95` for advantage only, `clip=0.2`, KL-adaptive LR, 2–3 passes then discard, **50/50 mirror + frozen multi-objective league + behavioral telemetry**); then generate **offline-cached counterfactual rollout corpora ONCE** to run (a) **Common-Deal Counterfactual Policy-Gradient Refinement** and (b) **Root-Only Within-Decision Centered Afterstate Judge + Legal-Follow-Up Menu Correction** (pairwise Smooth-L1). | Decouple responsibilities cleanly; cache multi-pass counterfactual corpora offline (avoids 10×–40× redundant rollouts); never plug root afterstate judges into deep OOD rollouts. |
| **P2 — M4 Finishers** | Distill **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated input/part accumulators, sister-branch cloning, channel mixer, 4–5 rival styles in 1 trunk, `int16`/`fp16` SIMD `<100 µs/eval`) and deploy **Two-Speed Progressive Multi-World Racing**: root-only afterstate judge + within-turn multi-action pairing (`actions_remaining >= 2`) + staged deals `1→32` with tightening elimination gaps + main-net value checkpoints at mid-horizon own actions #4–8 (expected **mean**, never CVaR!). | Low work per move (not tiny weight count); spend CPU on 32 worlds × 8-step depth via incremental accumulators instead of bloated 4-world leaves. |
| **Explicitly Avoid** | Monolithic 8M multi-head nets; city-level GNNs + 800-dim handcrafted feature stacks; TD/search self-grading value targets; **archetype plan-pushing priors**; **CVaR / worst-quartile rollout selection**; **supervised rollout-argmax copying**; **bounded saturating (`arctan`) payoff utilities**; **chasing global absolute MAE over within-decision ordering**; **plugging root afterstate judges into deep OOD rollouts**; regenerating multi-pass rollout corpora online; permanent >50% human SL anchors; keeping dead patches that fail powered paired CIs. | Empirically proven sources of stagnation, negative-ROI complexity bloat, or 10×–40× wasted compute. |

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

### 2. Stage 2 — Search-Free Batched PPO + Counterfactual Policy Gradient + Root-Only Afterstate Judge
Once Stage-1 MCTS (or verified SL) bootstrap escapes random sparsity:
1. **Drop Tree Search During Massive Self-Play RL**:
   - Run **512–1,024 parallel tables** straight to terminal game end via pure batched GPU forward passes (**50k–250k+ full games/hour** — 100×–500× faster than search-in-the-loop ExIt!).
   - **Clean Whole-Command On-Policy PPO**: sum log-probs across all non-forced words in a command and **clip the PPO ratio once per complete command** (`0.8–1.2`); compute GAE (`λ = 0.95`) strictly for advantages while training the value head **100% on real terminal scores** (rules-settled base + network residual, `~3×` value-head LR, zero weight decay, KL-adaptive LR targeting `~0.007`, stop passes above `KL > 0.03`, discard batch after 2–3 passes).
   - **Anti-Collapse League & Non-Saturating Payoff**: Play **50% pure mirror + 50% 2v2 tables against frozen multi-objective historical snapshots** + random per-seat behavioral nudges while logging **per-generation behavioral telemetry**. Optimize **non-saturating / mildly convex score upside** and **composite lead** (`0.5 * min_gap + 0.5 * mean_gap`), never bounded `arctan` or archetype plan-pushing priors!
2. **Stage 2B — Common-Deal Counterfactual Policy-Gradient Refinement (Offline-Cached)**:
   - Generate a fixed bank of non-trivial decisions once (e.g., where top-1 prob `< 97%`), expand top `K` (`<=8`) first words on the **exact same reshuffled deal**, roll out to mid-horizon own actions 4–8 to obtain `y_i`, and **persist the dataset offline** for multi-pass training.
   - Compute relative advantage `A_i = y_i - E_old[y]` and maximize `sum(p_new * A) - β * KL(p_old || p_new)` plus tiny preservation penalties on later-word logits and value outputs. **Never do supervised cross-entropy imitation of the noisy argmax!**
3. **Stage 2C — Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Correction**:
   - Initialize a dedicated afterstate judge from the policy backbone (freezing word heads). Play each candidate first, read the resulting afterstate from the acting seat's perspective, and train strictly on **within-decision centered squared error** (subtract weighted per-decision mean from both predictions and targets before MSE!).
   - Freeze the judge and train a lightweight **Correction Head** over the engine's exact enumerated **legal follow-up action table** (action word + cost/payoff summary rows pooled via 4-head cross-attention) using **pairwise Smooth-L1 loss** over the **offline-cached** counterfactual corpus.
   - **Hard OOD Boundary**: Call this judge + correction **strictly at the decision root** (root look & within-turn pairs)—never inside deep steps 4–8 rollouts!

### 3. Stage 3 — Incremental Running-Sum Multi-Style Rollout Net & Two-Speed Progressive Multi-World Racing
Rather than burning CPU budgets running a heavy full network on every leaf of a shallow 4-world MCTS tree, exploit the **variance, horizon, and state-diff physics** of imperfect-information Euros:
1. **Why 4-World Shallow MCTS Fails**:
   - Hidden-card deal variance between two moves often swings **±10–15 VP**, while the true gap between the best and 2nd-best move is only **~3–4 VP**. With 4 worlds, sampling error ($\sigma / \sqrt{4}$) still exceeds the true signal; **16–32 worlds** are required on close moves (with **expected mean** selection—never CVaR/worst-quartile!).
   - Looking ahead only 1 own action creates severe **horizon illusion**; averaging evaluations across **mid-horizon own actions #4–8** aligns predicted and true terminal gains.
2. **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net (Fast on CPU/WASM!)**:
   - Distill a dedicated rollout network (`~2–4M` params—optimizing *compute per move*, not parameter count!) via KL matching against both your primary policy and **4 distinct diverse opponent styles inside ONE shared trunk** (differentiated by tiny per-style input/hidden/query biases).
   - Maintain persistent per-seat first-layer accumulators (`wide` + `entity-part` sums); each move applies an **incremental diff update** over **only the few changed input indices (`x_new != x_old`)**, and sister candidates sharing the same deal clone their parent's accumulators directly. Replace $O(N^2)$ Self-Attention with a tiny channel **MLP-Mixer** (`int16`/`fp16` SIMD, `<100 µs/eval` on CPU).
   - Execute 90%+ of intermediate rollout steps with this single incremental multi-style net; invoke the **main net value head ONLY at mid-horizon checkpoints** (own actions #4–8) and the **Afterstate Judge + Correction ONLY at the root**!
3. **Progressive Elimination / Successive Halving Racing + Within-Turn Pairing**:
   - Score Top-`12–16` candidates via root Afterstate Judge (and pair `(action_1, action_2)` jointly whenever `actions_remaining >= 2`), then race them across **doubling worlds with tightening elimination thresholds** (e.g., `deals = [1, 1, 2, 4, 8, 16, 32]`, total rollout cap ~`400 games`; disable wall-clock deadlines for deterministic daily/ranked reproducibility).
   - Easy turns converge in `35–50` rollouts; only the final `2–3` close contenders receive `32` deals—delivering **2–3× lower single-thread CPU latency AND dramatically higher strength** than heavy-leaf 4-world CPU MCTS.

> **When to Use Traditional Pure IS-MCTS + Playout Cap (Alternative #2)**: Only stay in pure IS-MCTS (`PUCT c ~ 0.5`, 25% full / 75% fast value-only Playout Cap, 30% historical seats, still using **100% pure terminal targets** rather than 50/50 self-grading!) if branching is modest (`<=150`), hidden-deal variance is low, and GPU MCTS already sustains hundreds of games/min without stalling.
