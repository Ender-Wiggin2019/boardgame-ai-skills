# Archetype: Heavy Multi-Player Modern Eurogames (T4A)

**Applies to**: 1–4 player heavy strategy Eurogames featuring economic networks, shared resource markets, delayed multi-era scoring, 50–300 unique cards/buildings/technologies, multi-step nested prompts, and non-zero-sum multiplayer interaction (kingmaking, blocking, shared-infrastructure feeding).

There are only **TWO** committed stacks for T4A—choose strictly by **Compute**:
- **Have a consumer GPU or Apple Silicon MPS (`T2+`)**: **Recipe 1 (`T4A-ENTITY-DECOUPLED-RL`)** — one clean, unified superhuman stack regardless of whether you have zero or some human replays.
- **CPU-only / Zero-Server Browser (`T1`)**: **Recipe 2 (`T4A-CPU-LOOKAHEAD-GBDT`)**.

---

## 0. Six First-Principles Laws (and What Legacy Baggage We Cut)

Before writing a line of training code, lock in these six laws—and **skip** legacy habits (small-replay SL + KL anchors, 2-level BC proposers + 35/65 CRN-GRPO hybrids, default `PrivCritic`, multi-head auxiliary soups, monolithic 8M multi-head networks) that waste weeks without lifting strength:

1. **Lossless Atomic Entity Table (`N × d`) + Raw Linear Skip (Zero Handcrafted Strategic Features)**:
   - Dependencies in modern Eurogames are **globally cross-category** (a single build slot depends simultaneously on a distant link, a global resource market cell, a bonus token, cash, and the turn clock)—not local 2-hop graph neighborhoods.
   - Feed raw lossless integer facts via `asinh(x)`, give **every atomic game object its own row** (every slot, edge/link, market cell, card/merchant, player, plus **objective** and **remaining-actions** rows), project to `d = 64–128`, apply **1–2 layers of global Self-Attention**, and fuse with a **direct `asinh(x)` raw linear skip** (`~1.5M–3M` total params).
   - **Zero handcrafted strategic ratios, clock extras, or static map-edge biases** once raw state is lossless—and **build this directly on Day 1** (do not waste weeks writing 800 flat MLP features only to throw them away in M3). Verify capacity with a **100-game overfit check** (`<0.5%` error proves capacity is NOT the bottleneck!).
2. **One-Shot Factored Command Grammar + Whole-Command Single PPO Ratio Clip**:
   - Factor each complete turn command into rule-masked semantic words (first word selects action+location—median `~30–60` legal choices instead of `10k–1M` full combos; subsequent words select card, payments, cubes, optional 2nd track).
   - Read the board **once**, emit `T` lightweight tail query vectors in one MLP pass to resolve all remaining sub-words via cheap dot-products against word keys while **re-querying exact legal masks after every payment/resource spend** (~3.5×–4× more decisions/hour; completely replaces lossy 2-level BC action proposers and split discard heuristics!).
   - **Critical PPO Mechanic**: Sum log-probs across all **non-forced** words (forced choices add `0`) and **clip the PPO ratio ONCE per complete command**—never per word.
3. **Pure-Terminal Residual Value + Non-Saturating / Mildly Convex Payoff Utility**:
   - **Rules settle what is on the board; the network predicts only the uncertain future residual** (`final = rules_settled_points + scale * net.value(h)`). Never blend TD or search self-estimates into long-horizon value targets! Use GAE (`λ=0.95`) strictly for advantages while fitting value heads **100% to real terminal outcomes** (`~3×` value-head LR, zero weight decay in long self-play, KL-adaptive LR).
   - **Skip `PrivCritic` and multi-head auxiliary soups by default**: exact rules-settled points + 4-seat continuous terminal scores already provide dense supervision without dual-encoder maintenance or loss-weight chaos.
   - **Never cap elite upside with saturating utilities (`tanh`/`arctan`)**: use linear or **mildly convex upside utility** above strong-play thresholds + an explicit **objective context row** toggling absolute score vs **composite lead** (`0.5 * min_gap_to_best_rival + 0.5 * mean_gap`).
4. **Before-State vs Afterstate Information Asymmetry (Why Rollout-Argmax Copying Fails)**:
   - The **before-state** explains only `~1%–2%` of candidate variance, whereas the **afterstate** explains `~7%–9%`. Consequently, **supervised cross-entropy imitation of noisy rollout/search `argmax` into the before-state policy repeatedly loses strength!**
   - Match each mechanism to its state type (caching the counterfactual rollout corpus **once offline** across epochs to avoid `10×–40×` wasted compute!):
     - **Before-State Policy -> Common-Deal Counterfactual Policy Gradient**: Roll out top `K<=8` first words on the **exact same reshuffled deal** to mid-horizon own actions 4–8 (`y_i`), subtract `E_old[y]`, and maximize `sum(p_new * (y - E_old[y])) - β * KL(p_old || p_new)` while anchoring later words and value.
     - **Afterstate Evaluator -> Root-Only Within-Decision Centered Judge + Legal-Follow-Up Correction**: Train a dedicated afterstate judge strictly on **within-decision centered MSE** (learning *relative candidate order*, never noisy global score levels!), then freeze it and attach a lightweight cross-attention **Correction Head** over the engine's enumerated **legal follow-up action table** (pairwise Smooth-L1). **Hard OOD Boundary**: call this judge **strictly at the root**—never inside deep steps 4–8 rollouts!
5. **Orthogonal 4-Role Network Decoupling & Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net**:
   - Split cleanly into **4 orthogonal single-purpose roles** instead of one 8M monolith: (1) Intuition Policy + Residual Value (`~2–3M`), (2) Counterfactual Policy Refinement (refines #1), (3) Root-Only Afterstate Relative Judge + Legal-Follow-Up Correction (`~3–4M`), and (4) **Incremental Running-Sum Rollout Net**.
   - **Optimize compute per move, not parameter count**: Distill a `~2–4M` param **NNUE-Style Incremental Running-Sum MLP-Mixer** that caches per-seat wide & entity-part accumulators, applies an **incremental diff update** over only changed inputs (`x_new != x_old`), clones accumulators across sister candidates on the same deal, drops $O(N^2)$ attention for a tiny channel mixer, and hosts **4–5 rival styles inside ONE shared trunk** via tiny per-style biases (~3× faster than juggling separate opponent nets!).
6. **Empirical Anti-Dogma Red Lines & Complexity Budget**:
   - **Never push winning archetype plans** (e.g., plan-routing priors / FiLM nudges): *"A winning plan is the result of favorable cards and openings, not the cause"*—forcing it consistently loses strength.
   - **Never replace expected mean with CVaR / worst-quartile rollout selection**: the plain **mean** beats pessimistic tail selection across sampled worlds.
   - **Never chase global absolute score MAE** at the expense of within-decision ordering.
   - **Keep core code lean (`<5k–10k LOC`)**: delete every feature, loss term, or search heuristic that fails a statistically powered paired CI (`256+` tables).

### Execution Priority Staging

| Stage | What Belongs Here | Rule |
|---|---|---|
| **P0 — Day 1 (`M0–M2`)** | Byte-identical zero-allocation Rust/C++ engine (**~1–2 KB fixed struct**, >100k–400k steps/s, zero JSON) + unified word-masking + zero-leakage test; **lossless Atomic Entity Table + raw `asinh` skip** (0 handcrafted strategic features); **One-Shot Factored Command (whole-command single PPO clip)**; **100% pure terminal residual targets** (rules settle board; zero TD self-grading, zero `PrivCritic`/aux-head soup); non-saturating/mildly convex payoff; powered paired harness (`eval_power.py`). | Land lossless representation, pure terminal residual targets, and >50k+ games/hr throughput architecture on Day 1. |
| **P1 — M3 Upgrades** | Run **100-game overfit check** & **within-decision relative ranking check**; scale via **512–1,024-table search-free On-Policy PPO** (`GAE λ=0.95` for advantage only, `clip=0.2`, KL-adaptive LR, 2–3 passes then discard, **50/50 mirror + frozen multi-objective league + behavioral telemetry**); then generate **one offline-cached counterfactual rollout corpus** to train (a) **Common-Deal Counterfactual Policy Gradient** and (b) **Root-Only Within-Decision Centered Afterstate Judge + Legal-Follow-Up Correction** (pairwise Smooth-L1). | Cache multi-pass counterfactual corpora offline (saves 10×–40× compute); never plug root afterstate judges into deep OOD rollouts. |
| **P2 — M4 Finishers** | Distill **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated accumulators, sister cloning, channel mixer, 4–5 rival styles in 1 trunk, `<100 µs/eval` CPU/WASM) and deploy **Two-Speed Progressive Multi-World Racing**: root-only afterstate judge + within-turn multi-action pairing (`actions_remaining >= 2`) + staged deals `1→32` + main-net value checkpoints at own actions #4–8 (expected **mean**, never CVaR!). | Spend CPU on 32 worlds × 8-step depth via incremental accumulators instead of bloated 4-world leaves. |
| **Explicitly Avoid** | Small-replay SL+KL anchors (`<5,000` games); 2-level BC proposers + 35/65 CRN-GRPO hybrids; default `PrivCritic` or aux-head soups; monolithic 8M multi-head nets; city GNNs + 800-dim handcrafted features; TD self-grading; **archetype plan-pushing priors**; **CVaR / worst-quartile selection**; **supervised rollout-argmax copying**; **bounded `arctan` utilities**; **chasing global MAE over within-decision ordering**; **root judges inside deep OOD rollouts**; regenerating rollouts online across epochs. | Proven sources of wasted weeks, negative-ROI complexity bloat, or 10×–40× wasted compute. |

---

## Recipe 1 (Primary GPU/MPS Stack): Lossless Atomic Entity Table + Search-Free Batched PPO + Orthogonal 4-Role Stack

*Unified superhuman blueprint for 3–4 player heavy modern Eurogames on a single consumer GPU or 32–64 GB Apple Silicon MPS (~4–7 days wall-clock with offline corpus caching).*

> **What about Human Replays?**
> - **`<5,000` human games**: Do **NOT** build an SL+KL-anchor pipeline—keep them as a zero-effort **untouched external OOD benchmark** and start clean with Stage 1 below.
> - **`>=5,000–10,000+` clean verified expert games**: You may optionally replace Stage-1 MCTS bootstrap with a brief **Stage-0 whole-game-split SL warm-start** on the exact same Atomic Entity Table, then **drop the KL anchor completely** once Stage-2 search-free PPO surpasses SL.
> - **Closed-Engine Fallback**: Only if an external binary engine literally forbids refactoring actions into factored words, prepend a lightweight 2-level action proposer covering every legal action family.

### 1. Stage 1 — Fast Rules Engine & Pure-Terminal Bootstrap
1. **Engine & Binary ABI (M0)**: Byte-identical zero-allocation Rust/C++ rules engine (`~1–2 KB` fixed struct, >100k–400k steps/s, zero JSON across the FFI/WASM boundary).
2. **Compact Lossless Architecture (M2)**: Lossless Atomic Entity Table (`d=64–128`, `1–2L` global Self-Attention) + direct raw `asinh(x)` linear skip (`~1.5M–3M` params) + One-Shot Factored Command Head (dynamic legal re-masking after each payment). Verify with a **100-game overfit check** (`<0.5%` error).
3. **Bootstrap Above Random Sparsity**: Run brief zero-start MCTS bootstrap (or direct warm-start) using **100% pure terminal residual targets** (`final = settled + scale * net.value`, zero TD self-grading!).

### 2. Stage 2 — Search-Free Batched PPO + Offline-Cached Counterfactual PG + Root-Only Afterstate Judge
1. **Drop Tree Search During Massive Self-Play RL**:
   - Run **512–1,024 parallel tables** straight to terminal game end via pure batched GPU forward passes (**50k–250k+ full games/hour** — 100×–500× faster than search-in-the-loop ExIt!).
   - **Whole-Command On-Policy PPO**: sum log-probs across all non-forced words and **clip the PPO ratio once per complete command** (`0.8–1.2`); compute GAE (`λ = 0.95`) strictly for advantages while fitting value heads **100% on real terminal scores** (`~3×` value-head LR, zero weight decay, KL-adaptive LR targeting `~0.007`, stop passes above `KL > 0.03`, discard batch after 2–3 passes).
   - **Anti-Collapse League & Non-Saturating Payoff**: Play **50% mirror + 50% 2v2 tables against frozen multi-objective historical snapshots** + random per-seat behavioral nudges while logging **per-generation behavioral telemetry**. Optimize **non-saturating / mildly convex score upside** and **composite lead** (`0.5 * min_gap + 0.5 * mean_gap`).
2. **Stage 2B — Common-Deal Counterfactual Policy-Gradient Refinement (Offline-Cached)**:
   - Generate a fixed bank of non-trivial root decisions **once**, expand top `K<=8` first words on the **exact same reshuffled deal**, roll out to mid-horizon own actions 4–8 (`y_i`), and **persist the corpus offline** for multi-pass training.
   - Maximize `sum(p_new * (y - E_old[y])) - β * KL(p_old || p_new)` plus tiny preservation penalties on later-word logits and value outputs. **Never do supervised cross-entropy imitation of the noisy argmax!**
3. **Stage 2C — Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Correction**:
   - Initialize an afterstate judge from the policy backbone (freezing word heads). Execute each candidate first, read the resulting afterstate from the acting seat's perspective, and train strictly on **within-decision centered MSE** (subtract weighted per-decision mean from both predictions and targets!).
   - Freeze the judge and train a lightweight **Correction Head** over the engine's enumerated **legal follow-up action table** (pooled via 4-head cross-attention) with **pairwise Smooth-L1 loss** over the **offline-cached** corpus.
   - **Hard OOD Boundary**: Invoke this judge + correction **strictly at the decision root** (root look & within-turn pairs)—never inside deep steps 4–8 rollouts!

### 3. Stage 3 — Incremental Running-Sum Multi-Style Rollout Net & Two-Speed Progressive Racing
1. **Why 4-World Shallow MCTS Fails**: Hidden-card deal variance between competing moves often swings `±10–15 VP` while the true top-1/top-2 gap is `~3–4 VP` (**16–32 worlds** are needed on close moves, selected by **expected mean**—never CVaR!), and 1-step lookahead suffers severe horizon illusion (**mid-horizon own actions #4–8** align with terminal gains).
2. **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net**:
   - Distill a dedicated `~2–4M` param rollout net matching your primary policy plus **4 distinct diverse opponent styles inside ONE shared trunk** via tiny per-style biases.
   - Maintain persistent per-seat first-layer accumulators (`wide` + `entity-part` sums); apply an **incremental diff update** over only changed inputs (`x_new != x_old`), clone accumulators across sister candidates sharing the same deal, and replace $O(N^2)$ attention with a tiny channel **MLP-Mixer** (`int16`/`fp16` SIMD, `<100 µs/eval` on CPU).
3. **Progressive Elimination Racing + Within-Turn Pairing**:
   - Score Top-`12–16` candidates via root Afterstate Judge (and pair `(action_1, action_2)` jointly whenever `actions_remaining >= 2`), then race them through staged world doubling (`deals = [1, 1, 2, 4, 8, 16, 32]`, total cap ~`400 games`; disable wall-clock deadlines for deterministic daily/ranked reproducibility), calling main-net value ONLY at mid-horizon steps 4–8!

---

## Recipe 2 (Zero-GPU / Pure-Browser Fallback): Bounded Domain Lookahead + Offline GBDT / Tiny-MLP (T1 CPU)

*Use ONLY when you have no GPU (or must deploy zero-server in a browser Web Worker in days).*

1. **Engine & Domain Search (Rust -> WASM)**: Zero-allocation Rust rules engine (`public_view`, deterministic `SplitMix64` world sampling) + bounded **2-turn / continuation lookahead** + **1-ply nested opponent forecast** inside sampled worlds.
2. **Modular Micro-Models (CPU Minutes)**:
   - **Residual Value Forest (`HistGradientBoostingRegressor`)**: Remaining-turns-adjusted residual target (`anchor_score - tempo_rate * remaining_turns - current_score`), max depth ~4, `<=500` trees, L2 regularized.
   - **Counterfactual Action Ranker (Tiny 1-Hidden-Layer MLP, 48–64 units, pure NumPy)**: Same-world listwise cross-entropy over legal alternatives.
3. **Governance**: Split strictly by game ID (`seed % 10 == 0`); embed 3 verification input/output checks inside every exported JSON model; **promote strictly on native head-to-head gameplay benchmarks, never offline RMSE alone**.
