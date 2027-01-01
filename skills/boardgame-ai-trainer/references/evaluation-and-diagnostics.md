# Statistical Evaluation & Plateau Diagnostics

Rigorous evaluation and systematic root-cause diagnosis separate projects that steadily climb in strength from projects that chase phantom gains for weeks.

---

## 1. Statistically Powered Evaluation Protocol

### Why Small Samples Lie
- In a **2-player** game, single-game outcome std is ~0.50; detecting a +5 pp win-rate gain (55% vs 50%) at 80% power requires ~**780 unpaired games** (reduced substantially by paired duplicate deals).
- In a **4-player** 1v3 match, single-game win-share std is ~0.44; distinguishing +/-0.03 win-share reliably requires ~**1,700 paired games per direction** (3,400 total). A 200-game test can only detect massive +/-0.07+ swings—calling a 200-game tie "no effect" is a statistical fallacy.

### Mandatory Evaluation Rules
1. **Compute sample size first** using `scripts/eval_power.py sample-size`.
2. **Use Paired, Seat-Rotated Matches**:
   - Play identical RNG seeds / deals across symmetric seat assignments (e.g., 2P: Candidate plays Seat 0 then Seat 1 on the same seed; 4P: Candidate plays 1 seat vs 3 baselines across all 4 seat rotations, or 1v3 + 3v1 mirrored pairs).
   - Pairing cancels deal/setup luck and shrinks variance dramatically.
3. **Strict Three-State Verdict & Wilson Score 95% CI (Never Naive Wald CI)**:
   - Report every test strictly as **`BETTER`**, **`WORSE`**, or **`INCONCLUSIVE`** (never say "no effect" when the confidence interval still spans meaningful gains).
   - For win-rate proportions, always use the **Wilson Score 95% CI** (`scripts/eval_power.py analyze`), **never** the naive Wald interval $\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}$:
     $$\text{CI}_{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
     Naive Wald collapses to `[100%, 100%]` on a 10/10 win streak (and falsely declares `1/1` significant), whereas Wilson Score honestly reports `[72.25%, 100%]` for 10/10 wins.
4. **Equal-Wall-Clock Law for Search-Leaf Evaluators**:
   - Never compare two search-leaf networks (e.g., `64×32` vs `128×32` NNUE, or MLP vs Transformer) strictly by offline `val_loss` or equal node counts. A 20%–45% wider/slower network routinely drops offline `val_loss` while **losing Elo under equal wall-clock time** because it forfeits ~1 ply of search depth. Always run final promotion matches under **equal wall-clock time** on target hardware.
5. **Track Score Margin as a Lower-Variance Secondary Metric**:
   - In VP-based games, score difference (VP margin) typically has much lower relative variance than binary win/loss and catches regressions earlier.
6. **Prevent Anchor Saturation, Rolling-Pool Elo Inflation & Peeking Bias**:
   - **Warning — Rolling Champions' Pool Elo Ratchet Trap**: Do *not* measure long runs by maintaining a rolling pool of "champions" where a new milestone replaces the weakest champion whenever its noisy rating (`+/-7 Elo`) beats it and keeps its entry rating. Selection bias systematically keeps lucky high-rated checkpoints and drops unlucky ones, **inflating the entire Elo scale by 2×–3×** (e.g., reporting +240 Elo when direct head-to-head is +105 Elo, or reporting +30 Elo on a completely flat run). Even jointly refitting all logged pool matches fails to remove this drift because distant checkpoints connect only through biased short chains.
   - **Proven Alternative — Fixed Calibrated Anchors**: Select **3–4 committed milestones** spanning weak-to-strong tiers, lock their relative ratings *once* via a high-precision round-robin (e.g., 4,000 games/pair), and evaluate every future milestone on **fresh unseen seeds** against those fixed anchors with **zero admission or replacement**. When your best checkpoint saturates the top anchor (>85% win-rate), lock a new fixed anchor suite rather than ratcheting continuously.
   - **Verify Proxy Rank Monotonicity**: If milestones are evaluated at a low simulation proxy (e.g., 200 sims) for speed while production ships at high simulations (e.g., 10,000+ sims), periodically run direct high-sim matches between spaced milestones to confirm **zero rank reversals**.
   - **Null Match (Seat-Advantage) Calibration**: Before establishing any fixed win-rate promotion gate (e.g., "must beat benchmark >=60%"), run the **null match** (an identical deterministic player against itself over the exact same seeds). In asymmetric turn-order games, seat advantage alone can split identical players 58%–62%; a threshold below or near the null gates nothing.
   - **No Peeking & Float-Safe Stop Rules**: Never stop an evaluation early when `p < 0.05`—use **SPRT** (`scripts/eval_power.py sprt`) with pre-registered bounds. When automating patience/stopping rules on progress sums or ratings, round comparisons to a fixed precision (e.g., 9 decimal places) so IEEE-754 rounding noise (`1.8899999999999997 < 1.8900000000000001`) never triggers false early halts.
7. **External Generalization, Stale-by-Design Blunder Corpus & Interactive Win-Rate Trace GUI**:
   - Maintain a held-out set of positions from real human play or independent external bots. Self-play agents often stay overconfident on out-of-distribution board states humans reach; monitoring value calibration on external positions catches blind spots early.
   - Maintain a **stale-by-design tactical blunder corpus** (frozen reference evaluations tagged with the commit that produced them). Never auto-regenerate reference values alongside the bot—otherwise every regression scores as a tie against itself.
   - **Build a Lightweight Move-by-Move Win-Rate Trace GUI as a Debugging Microscope**: Plotting the engine's move-by-move win-rate curve immediately exposes silent "ghost bugs" invisible in aggregate loss logs—most famously a **violent sawtooth curve (`50% -> 95% -> 50% -> 95%`)** on alternating turns caused by a **side-to-move vs root-player leaf-encoding perspective mismatch** (fixing this single bug has recovered **+70–80 Elo with zero retraining**).

---

## 2. Noise-Corrected Multi-Replay Value Panel (Fast Exact Value Diagnostics)

Raw MSE against single-game terminal outcomes `z` contains huge irreducible stochastic variance, so it cannot tell you *how close your value head is to ground truth* or *which round/phase is broken*.

### Unbiased Estimator Formula
Sample 1,000–2,000 held-out positions (split by game phase / round, separating move positions from stochastic round boundaries). For each position `i`, run `R >= 16` independent continuation replays to game end with hidden deck/bag orders freshly reshuffled, obtaining empirical mean win value `p_hat_i` and sample variance `s_i^2` across the `R` replays.

Naive MSE `mean((v_i - p_hat_i)^2)` **overstates** true error `E[(v - p)^2]` by `p_hat`'s own sampling variance `sigma^2 / R` (often ~0.04 in noisy early rounds, completely swamping real gains!). Subtract the unbiased variance estimator:

$$\widehat{\text{MSE}}_{\text{true}} = \frac{1}{N}\sum_{i=1}^{N}(v_i - \hat{p}_i)^2 \;-\; \frac{1}{N}\sum_{i=1}^{N}\frac{s_i^2}{R}$$

Run `scripts/eval_power.py value-panel` to compute per-round noise-corrected MSE, bias, and **paired bootstrap 95% CIs** between two checkpoints in seconds. If error collapses near `0.005–0.01` on early rounds while remaining `>0.15` on the penultimate round boundary, you have pinpointed a late-game horizon bottleneck (addressable via two-pass past-boundary refinement or deeper features, not more generic early-game training).

### Three Complementary Value-Discrimination Checks (Essential for Heavy Delayed-Scoring Euros)
1. **Within-Decision Relative Ordering vs Global Absolute-MAE Illusion**:
   - Cutting global absolute-score MAE dramatically (e.g., by 25%–30%) often produces near-zero gameplay gain because cross-game score levels are dominated by deal/setup variance—**choosing moves needs the relative ORDER of candidates within one decision, not the absolute level**.
   - Sample held-out positions, play `3–8` distinct legal candidates from the **same state** on the **exact same reshuffled deal** to mid-horizon or terminal end, and measure **within-decision relative ranking accuracy**. If ranking stays flat across generations, strip TD/search bootstrapping immediately and switch to **100% pure terminal residuals + within-decision centered afterstate evaluation**.
2. **Before-State vs Afterstate Variance Split & Root-Only OOD Boundary Check**:
   - Check how much candidate variance is explained from the *before-state* (often only ~1–2%) vs the *afterstate* (~7–9%). Because before-states are so noisy, **never use supervised cross-entropy imitation of rollout `argmax`**—use **Common-Deal Counterfactual Policy Gradient** for before-state policies and **Within-Decision Centered MSE + Legal-Menu Pairwise Correction** for afterstate judges.
   - Always check afterstate judge error at **both** root depth (`step 1`) and deep rollout depths (`steps 4–8`)—a root-trained afterstate judge typically suffers severe OOD drift at depths 4–8 and **must be restricted strictly to the decision root** (let the main self-play value head evaluate deep rollout checkpoints!).
3. **Horizon-Illusion & Deal-Variance Check**:
   - Measure (a) the single-deal standard deviation of score difference between competing moves vs the true mean gap between the best and 2nd-best move (if deal swing is `±12 VP` while true gap is `3.5 VP`, 4 worlds is statistically blind—use 16–32 worlds via progressive racing with **expected mean**, never CVaR!), and (b) predicted move gain at **depth 1** vs **averaged depths 4–8** against true terminal playout gain.

---

## 3. Systematic Plateau Diagnostic Tree

When playing strength stops improving, **do not guess a random algorithm trick**. Run these five diagnostics in exact order:

```text
Strength Stalled?
  ├─ 1. THROUGHPUT CHECK: Are we simply starved of iterations/wall-clock?
  │     ├─ Measure GPU utilization %, decisions/sec, games/min, OS throttling, VRAM leaks.
  │     └─ If GPU util < 50%: optimize simulation/encoding/IPC first (not the neural net).
  │
  ├─ 2. SAMPLE REUSE, INTAKE & MEMORIZATION CHECK:
  │     ├─ Compute effective sample reuse via `eval_power.py reuse-ratio`:
  │     │    reuse = (steps_per_gen * batch_size) / (window_games * decisions_per_game).
  │     │    • If reuse >= 10x and train_MSE << fresh_MSE (e.g., 0.33 vs 0.90): VALUE MEMORIZATION!
  │     │    • Fix: Increase games/generation (or cut steps/gen) until reuse drops to ~2x-4x,
  │     │      and add Playout Cap value-only samples. (Symmetry augmentation alone will NOT fix it!)
  │     ├─ Benchmark per-round fresh value MSE against a trivial 1-feature linear score-difference line:
  │     │    • If your neural net loses to a linear score formula on fresh games, fix reuse/data before anything else.
  │     ├─ Log per-phase/per-act intake rate (early game vs midgame vs endgame) in async PPO.
  │     └─ Check exploration noise: forced random actions in macro decisions inject huge outcome variance.
  │
  ├─ 3. HEALTH, OPTIMIZER, TRAINING-LOG AUDIT & PERSPECTIVE CHECK:
  │     ├─ Inspect a move-by-move win-rate trace GUI: violent sawtooth flips (`50% -> 95% -> 50%`)
  │     │  between turns indicate a side-to-move vs root-player leaf encoding bug (+70-80 Elo zero-retrain fix!).
  │     ├─ Run `eval_power.py log-audit` whenever dataset size grows 5x-10x:
  │     │    • `best_epoch >= 88% of max_epochs` with negative val slope => PREMATURE COSINE CUTOFF (2x epochs).
  │     │    • `samples/param >= 50` with legacy `weight_decay >= 5e-5` => OVER-REGULARIZATION (relax 1e-4 -> 1e-5).
  │     ├─ Check gradient norms, weight-displacement ratios, dormant units, policy entropy by decision type.
  │     ├─ On SGD+momentum self-play loops: try stepping LR down cleanly (lr/10 -> lr/100 -> lr/200)
  │     │  while inheriting momentum buffers — often unlocks +150 to +350 Elo after initial convergence!
  │     ├─ Check if entropy collapsed on rare macro decisions (give macro decisions a higher entropy coef).
  │     └─ Check if a validation rollback gate is silently rejecting every update on a tiny validation split.
  │
  ├─ 4. NOISE-CORRECTED VALUE-HEADROOM, RANKING & CAPACITY DIAGNOSTIC:
  │     ├─ Run a 100-game overfit sanity test BEFORE widening/deepening:
  │     │    • If the current net memorizes 100 games to <0.5% error, raw capacity is NOT the bottleneck!
  │     ├─ Run Same-State Counterfactual Ranking Check (roll out competing legal moves to terminal end):
  │     │    • Flat ranking accuracy across generations => TD/search self-grading value poisoning!
  │     │      Fix: Switch to 100% pure terminal ground truth + offload rules-exact score terms.
  │     ├─ Evaluate on a fixed R>=16 replay panel (`eval_power.py value-panel`) broken down by round/phase.
  │     ├─ Compare Network noise-corrected MSE (or R^2) vs Search/Rollout MSE (or R^2):
  │     │    • Large gap => Value head has major headroom.
  │     ├─ Freeze the backbone and retrain ONLY a 4x larger value head (or double data/value weight):
  │     │    • If head-only retraining fails to close the gap => BACKBONE / INPUT REPRESENTATION IS SATURATED!
  │     │    • Warning: Do not confuse "wider network learns faster on an early offline screen" with
  │     │      "wider network reaches a higher self-play ceiling" — validate on full-lineage convergence.
  │     │    • Action: Upgrade to a lossless Atomic Entity Table (1 row per slot/edge/market/card/player +
  │     │      1-2L Attention) or add engine-executed Afterstates / exact public previews.
  │
  └─ 5. CHURN, BOUNDARY HORIZON, BEHAVIORAL COLLAPSE & OPPONENT-DISTRIBUTION CHECK:
        ├─ Measure policy flip-rate across adjacent checkpoints; if close games oscillate due to RL churn
        │  -> apply Same-Architecture Ensemble Distillation.
        ├─ Value panel error concentrated solely at the penultimate round boundary?
        │  -> Apply Two-Pass Past-Boundary Refinement + Conservative Exact Endgame Proof at inference.
        ├─ Track per-generation behavioral telemetry (strategy/action frequencies) vs an external anchor!
        │  Beating older self (+20 VP) while gaining 0 vs external bots => SILENT MIRROR COLLAPSE:
        │  • Fix: 50% mirror + 50% frozen multi-objective historical pool + random seat preference nudges
        │    + explicit lead/margin objective conditioning (or Reality-Calibrated Opponent Libraries in 8P).
        └─ Horizon-Illusion Check: depth-1 lookahead hallucinates gains while steps 4-8 align with terminal?
           -> Deploy Two-Speed Progressive Multi-World Racing (int16 fast rollout + mid-horizon eval, deals 1->32).
```

---

## 4. Common "Clever Tricks" That Frequently Disappoint (Ablate Carefully)

Before investing weeks into complex add-ons, note that empirical board-game ablations frequently show **neutral or negative wall-clock ROI** for:
- **Pushing Winning Archetype Plans ("Cause-vs-Effect Fallacy")**: Adding plan-routing heads, FiLM conditioning, or reward nudges to steer the AI toward the strategic archetype most common in high-scoring games repeatedly **loses substantial strength** (even gentle nudges hurt). High-scoring plans only succeed when cards and opponents allow them—they are the *result* of a good game, not its cause.
- **Risk-Averse / CVaR / Worst-Quartile Rollout Selection**: Picking moves by worst-quartile / CVaR / pessimistic "shock worlds" across imagined games consistently **loses to the plain expected mean**—caution fails to rescue bad deals while throwing away upside on normal and good deals.
- **Supervised Copying of Rollout / Search `argmax` into a Before-State Policy**: Because the before-state explains only ~1%–2% of candidate variance (vs ~7%–9% after the move), supervised imitation of noisy rollout winners repeatedly degrades strength. Use **Common-Deal Counterfactual Policy Gradient** (`sum(p_new * (y - E_old[y])) - β * KL`) instead.
- **Plugging a Root-Trained Afterstate Judge into Deep Rollout Leaves**: Root afterstate evaluators suffer sharp OOD drift 4–8 actions later and hurt whole-game strength; keep them strictly at the decision root and evaluate deep rollouts with the on-policy self-play value head.
- **Chasing Global Absolute Score MAE Instead of Within-Decision Candidate Ordering**: Slashing global absolute MAE by 25%–30% yields near-zero gameplay improvement unless within-decision relative ordering improves; train evaluators with **within-decision mean centering** and pairwise loss.
- **Bounded Saturating Payoff Utilities (`tanh`/`arctan`) on High-Ceiling VP Games**: Saturating gradients at the upper tail starve exploration of elite high-scoring lines; use linear or mildly convex upside utility instead.
- **Regenerating Multi-Candidate Rollouts Online Across Multi-Pass Counterfactual/Judge Epochs**: Re-rolling 8×32-step continuations on every minibatch for 5–10 epochs wastes **10×–40×** compute; generate and cache the counterfactual corpus once offline, then iterate epochs cleanly.
- **Adding Redundant Clock Inputs, Hand-Engineered Strategic Ratios, or Static Graph-Edge Biases**: Once raw entity-table state is lossless, networks read era/round and static map geometry automatically; derived feature layers add silent bug risk for ~0 empirical gain.
- **Pure Elite-Only Replay Pruning ("Pure Elite Data Trap")**: Deleting earlier self-play generations to train exclusively on the newest top teacher's games repeatedly *weakens* the network (e.g., losing 0:3 against a mixed pool), because it forgets how to punish off-beat openings and suboptimal human blunders.
- **Widening Search-Leaf Networks on Offline `val_loss` Alone** (e.g., `64×32 -> 128×32` NNUE): Cuts nodes/sec by 20%–45%, sacrifices ~1 full ply of search depth, and loses equal-wall-clock Elo despite lower offline loss.
- **Oversizing Transposition Tables Past CPU L3 Cache** (e.g., allocating 32–128 MB on a small-L3 laptop CPU): Random DRAM cache misses (~10× slower) can yield `1.00×` or *negative* speedup vs a compact L3-resident ~4 MB table.
- **Near-Pure Self-Search or 50/50 TD Self-Grading Value Targets**: On short-horizon tactical NNUE distillation, `94% search_eval + 6% outcome` hits a self-echo ceiling (`50/50` breaks it). On **long-horizon delayed-scoring Eurogames**, even `50% self-eval + 50% terminal` stalls same-state move ranking for dozens of generations ("grading your own homework")—use **100% pure terminal ground truth + rules-exact deterministic score offload**!
- **Blindly Widening/Deepening or Adding Graph Edge Biases Instead of Using Lossless Atomic Entity Tables**: When a compact net already memorizes 100 games to `<0.5%` error, doubling width/depth or hand-wiring map adjacency edges typically yields zero gain, whereas switching from compressed cells/city nodes to a **1-row-per-atomic-object table** yields ~25× sample efficiency.
- **Running Heavy Full-Size Networks on Every Leaf of a Shallow 4-World CPU MCTS Tree**: Burns 2–3× more CPU latency per move while leaving deal-sampling noise above the true top-1/top-2 gap; Two-Speed `int16` Progressive Multi-World Racing is simultaneously faster and stronger on the exact same CPU.
- **Strict AlphaZero Promotion Gating** in noisy multiplayer games (burns 30–40% of wall-clock trying to pick a winner amid high variance; training directly on latest weights + periodic fixed-anchor evaluation is faster and smoother).
- **Rolling Champions' Pools Without Fixed Anchors** (ratchets Elo upward 2×–3× via selection bias).
- **Symmetry Augmentation Alone as a Fix for Value Memorization** (permuting interchangeable slots fails when remaining board/score state still fingerprints each game; fix sample-reuse ratio first).
- **Offline Capacity Screens Extrapolated Blindly to Self-Play Ceilings** (wider networks often win early offline screens simply because they learn *faster*, then finish level with or below the leaner network at self-play convergence).
- **Heavy PFSP Matchmakers / Exploiter Sub-Loops Inside Slow MCTS** (wastes 40–50% of single-GPU wall-clock in slow search-in-the-loop runs; contrast with **zero-overhead 50/50 mirror + frozen multi-objective historical pool + random seat preference nudges in high-throughput search-free PPO**, which costs ~0% throughput and is essential to prevent silent mirror equilibrium collapse!).
- **Gumbel Search at High Simulation Budgets (>=1,000 sims) or 3–4P Noisy Games** (great at 16–200 sims with small `m`, but loses to PUCT at 1,000+ sims).
- **Distilling Sparse/Noisy Search or Lookahead Labels** directly into a policy/value network (small noisy gaps or rare 1–2% boundary lookahead shards rarely transfer cleanly; distilling a smooth same-architecture checkpoint ensemble transfers far better).
- **Widening an Already-Saturated Flat MLP** (e.g., 512 -> 1024) instead of switching to a topology-aligned Entity Transformer / GNN.
- **Letting the Policy Choose Equivalent Low-Level Sub-Options** (e.g., picking which identical resource supply node to spend from) inside the main action prior—better resolved post-search via value evaluation or deterministic canonicalization.

---

## 5. Master Best-Practice vs. Proven-Pitfall Contrast Matrix (4 Strategic Axes)

Before launching or debugging any board-game AI project, cross-check your design against these **empirically verified wins vs. proven dead ends**:

| Strategic Axis | Verified Best Practice (What Actually Delivers Superhuman ROI) | Proven Failed Path / Common Trap (Avoid Explicitly) |
|---|---|---|
| **1. Game Engine & State Representation** | • Zero-allocation Rust/C++ rules kernel (`~1–2 KB` fixed struct, `>100k–10M` steps/s) verified 100% against authoritative oracle.<br>• **Canonical symmetry sorting** of unordered containers (`k!` state collapse, e.g., $5!=120\times$).<br>• Engine offloads **exact deterministic arithmetic** (settled points, round-end projections, remaining pool counts) + lossless raw observations.<br>• **L3-cache-fit TT (~4 MB)** on Alpha-Beta; **per-game exact eval memo** on MCTS.<br>• Mandatory M0 **side-to-move perspective symmetry test** & **zero-leakage policy test**. | • Training through browser/UI plugins or unverified approximate rewrites.<br>• Compressing atomic slots into city-level GNNs + 800-dim handcrafted derived feature stacks (adds silent zero-feature bugs for ~0 gain).<br>• Allocating oversized `32–128 MB` TTs that spill past CPU L3 into DRAM (`1.00×` or worse speedup).<br>• `[ROOT, OPP]` leaf encoding bug while training on `[STM, OPP]` (sawtooth win-rate trace, `-70–80 Elo`). |
| **2. Scale, Throughput & Iteration Speed** | • Treat **speed = falsification velocity**: prioritize `10M+` nodes/s CPU (Route 1) or `50k–250k+` games/hr search-free batched PPO (Route 3).<br>• Cache encoded collections in RAM on `32–64 GB` hosts; **cache multi-pass counterfactual/judge rollout corpora offline once** (saves `10×–40×`).<br>• Benchmark `fp32` vs `amp` on Apple Silicon MPS (`fp32` often wins 1.5×–3.5× on 1–4M nets).<br>• Cut sunk cost early: reboot cleanly onto the right paradigm instead of defending months of stagnant patches. | • Staying inside slow search-in-the-loop ExIt (`300–600` games/hr) for all RL on heavy Euros.<br>• Regenerating multi-candidate deep rollouts online across 5–10 training epochs.<br>• Assuming high offline `val_loss` or flat curves after scaling data 10× means capacity saturation without running `eval_power.py log-audit` (`best_epoch` cutoff & legacy `weight_decay`).<br>• Accumulating `50k–80k LOC` of symptom-driven patches instead of keeping core code `<5k–10k LOC`. |
| **3. Parameters & Architecture (Transformer vs NNUE/MLP)** | • **Compact 2P tactical**: `<30 KB` L1/L2-resident `10K–20K`-param `int16` NNUE (`small-fast-deep` beats `big-slow-shallow`).<br>• **Compact 2–4P Euro**: `~500K` norm-free residual MLP.<br>• **Heavy multi-entity Euro**: **Orthogonal 4-Role Decoupling** — compact `1–2L` (`1.5M–3M`) Atomic Entity-Table Transformer + raw `asinh` skip for main net/root judge, plus **Incremental Running-Sum ("NNUE-Style") Multi-Style MLP-Mixer** (`~2–4M`, diff-updated accumulators, 4–5 styles in 1 trunk) for rollouts.<br>• **Deep `6–8L` (`5–40M`) Transformers**: reserved strictly for `250–10,000+` dynamic card pools (`T4B`). | • **"Go Hammer" / "Transformer-by-Default"**: putting ResNets/Transformers onto compact 2P tactical games (`1,000×–10,000×` slower than NNUE).<br>• Cramming proposal, global scoring, afterstate ranking, and multi-style rollouts into one monolithic `8M–15M` multi-head network.<br>• Widening search-leaf NNUEs (`64×32 -> 128×32`) based on offline `val_loss` while losing equal-wall-clock Elo.<br>• Doubling Transformer width/depth or wiring static map edges after a compact net already passes the `100`-game overfit check (`<0.5%` error). |
| **4. Learning Targets, Search & Evaluation** | • **Delayed-scoring Euros**: **100% pure terminal residual targets** (rules settle board; GAE for advantage only), **whole-command single PPO clip**, non-saturating / mildly convex payoff utility, and 50/50 mirror + frozen multi-objective league.<br>• **NNUE tactical distillation**: **50/50 search eval + true outcome** over a **diverse multi-generation pool** (never purge older shards!).<br>• **Distilling rollouts**: **Common-Deal Counterfactual Policy Gradient** (before-state) + **Root-Only Within-Decision Centered Afterstate Judge + Legal-Follow-Up Correction** (never inside deep OOD rollouts!).<br>• **Test-time**: `LMR/RFP/FP` (Route 1) or **Two-Speed Progressive Multi-World Racing** (`deals 1->32`, **expected mean**, within-turn action pairing) (Route 3).<br>• **Scoreboard**: Powered paired duplicate deals + **Wilson Score 95% CI** + equal-wall-clock SPRT + Fixed Calibrated Anchors. | • **50/50 TD self-grading** in long-horizon delayed-scoring Euros (or `95/5` pure search eval in tactical NNUE distillation).<br>• **Purging older generations ("Pure Elite Data Trap")** — forgets how to punish off-beat openings & human blunders.<br>• **Pushing winning archetype plans** (confuses result with cause — loses strength!).<br>• **CVaR / worst-quartile rollout selection** (loses to plain expected mean!) & **bounded `arctan` utilities**.<br>• **Supervised copying of noisy rollout `argmax`** into before-state policy (loses strength!).<br>• **Chasing global absolute score MAE** instead of within-decision relative ordering.<br>• Naive Wald CI (collapses on 10/10), rolling champions' pools (`2×–3×` Elo inflation), or judging 4P on 64–200 games. |
