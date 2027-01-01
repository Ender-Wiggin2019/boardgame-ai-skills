# Plateau Breaking, Distillation & Production Deployment

Once M3 training matures, the final 10–20% of practical competitiveness and product usability comes from **distillation, targeted inference-time compute, and zero-drift lightweight deployment**.

---

## 1. Breaking Late-Stage `T4B` PPO Churn via Ensemble Distillation (Opt-In Niche)

*Scope*: Useful strictly for massive-content `T4B` PPO runs (`400–1,000` steps) that enter a noisy late-stage coin-flip churn plateau. **Not needed** on clean NNUE/Alpha-Beta (`Route 1`) or 4-role decoupled heavy Euros (`Route 3` §1B below, which refine via counterfactual PG + root judge + 32-world racing).

**Proven Recipe (Same-Architecture Ensemble Distillation)**:
1. Collect 4–8 strong, diverse late-stage checkpoints (from different update steps or seeds with the **same architecture**).
2. Generate target state distributions by rolling out the **student's current policy** (on-policy state visitation avoids covariate shift).
3. Compute the **smooth ensemble average** of teacher policy logits/probabilities and value predictions on those states.
4. Train a single student network (initialized from a strong checkpoint) with KL divergence to the ensemble policy + MSE/HL-Gauss to the ensemble value.
5. **Why it beats search-label distillation**: Ensemble teachers produce dense, smooth, low-variance probability targets across every legal move, whereas sparse search re-picks carry high noise and tiny Q-value margins that networks struggle to absorb.

---

## 1B. Counterfactual Policy-Gradient Refinement & Root-Only Afterstate Judge (Heavy Euros)

When distilling lookahead/rollout discoveries back into fast networks in heavy imperfect-information games, **never use supervised cross-entropy imitation of the noisy rollout `argmax`**—before-states explain only ~1%–2% of candidate variance, so argmax copying repeatedly loses points! Instead, separate distillation into two clean offline-cached stages:

1. **Common-Deal Counterfactual Policy Gradient (Refining Before-State Priors)**:
   - Sample non-trivial root states once, pick top `K` (`<=8`) legal first words, give all `K` the **exact same reshuffled hidden deal**, and roll out to mid-horizon own actions 4–8 to obtain `y_i` (persist corpus offline across epochs!).
   - Subtract the old policy's weighted mean `E_old[y]` to obtain `A_i = y_i - E_old[y]`, and maximize `sum(p_new * A) - β * KL(p_old || p_new)` while anchoring later-word logits and value heads.
2. **Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Correction**:
   - Play each candidate through the fast rules engine first, then train a dedicated afterstate judge strictly on **within-decision centered squared error** (subtract per-decision weighted mean from both predictions and targets so capacity focuses 100% on *relative candidate order*).
   - Freeze the judge and train a lightweight **Correction Head** that cross-attends over the engine's enumerated **legal follow-up action table** (cost + payoff rows) via pairwise Smooth-L1 loss.
   - **Hard OOD Boundary**: Run this judge + correction **strictly at the root** (single look & within-turn pairs)—never inside deep rollouts!

---

## 2. Targeted Test-Time Search (Compute Only Where It Matters)

Running deep search at every decision of a 400–800 step game is prohibitively slow for real-time play, yet pure greedy policies make avoidable within-turn ordering and endgame blunders.

- **Critical-Turn Gating**: Invoke test-time search (PIMC rollouts, IS-MCTS, or bounded beam search) strictly on high-leverage phases—e.g., endgame scoring turns, boss/elite encounters, or era transitions—while running fast greedy forward passes elsewhere.
- **Note on Confidence Gating**: Greedy top-1 probability is often a weak predictor of whether search will change the move; gating by **game phase / turn leverage** is generally more reliable than gating by policy confidence alone.
- **Two-Speed Progressive Multi-World Racing (CPU/WASM Time Strategy for Heavy Imperfect-Info Euros)**:
  - Running a heavy full-size dual-head network (5–10M params) on every leaf of a 4-world CPU MCTS tree burns 800–2,000 ms/move while leaving hidden-deal sampling noise (`±12 VP / sqrt(4) = ±6 VP`) larger than the true top-1 vs top-2 move gap (`~3.5 VP`), and shallow 1-step leaves suffer severe horizon illusion on delayed-compound scoring.
  - **Higher-ROI Architecture (2–3× faster on single-thread CPU WASM AND dramatically stronger)**:
    1. **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net**: Optimize *compute per move*, not parameter count. Distill a `~2–4M` param rollout net that maintains persistent per-seat first-layer accumulators (`wide` + `entity-part` sums), updates **only changed input indices (`x_new != x_old`)** each move, clones accumulators across sister candidates sharing the same deal, replaces $O(N^2)$ Self-Attention with a tiny channel **MLP-Mixer**, and hosts **4–5 distinct rival styles inside ONE shared trunk** via tiny per-style biases (~3× faster than juggling separate opponent nets, `<100 µs/eval` in `int16`/`fp16` SIMD).
    2. **Selective Slow Evaluation**: Invoke the **Root-Only Afterstate Judge + Correction** strictly at root candidates/pairs, and call the **main self-play value head ONLY at mid-horizon rollout checkpoints** (own actions #4–8, eliminating 1-step horizon illusion).
    3. **Successive Halving / Progressive World Doubling (Expected Mean, Never CVaR)**: Score top `12–16` candidates via root afterstate look, then race them through staged world doubling with tightening gap pruning (e.g., `deals = [1, 1, 2, 4, 8, 16, 32]`, total rollout cap ~`400 games`). Always select by **expected mean** across deals (CVaR/worst-quartile selection consistently loses points!). Easy turns finish in ~90–170 ms; only the final 2–3 close contenders get 32 deals!
    4. **Within-Turn Multi-Action Pairing**: Whenever a turn has `>=2` actions remaining, expand joint `(action_1, action_2)` pairs at the root (filtered by afterstate gap) before racing.
- **Distilled Microsecond Opponent Model (`FastOppNet`) for Multi-Player Tree Search**:
  - When staying on PUCT MCTS in 3–4P games, distill a tiny microsecond opponent scorer from the main policy so rival turns avoid passive-opponent blind spots at `<10%` latency cost.

---

## 3. Zero-Server & Low-Latency Deployment Patterns

| Target Environment | Recommended Runtime & Model Format | Numerical Parity Standard | Typical Move Latency |
|---|---|---|---|
| **Browser / Web App (Zero Inference Server)** | **Rust Engine + Model compiled to WebAssembly (WASM SIMD)** running inside a **Web Worker** (prefer **fixed binary state ABI + streamed `fp16`/`int16` binary weights** over JSON serialization!) | Golden fixture check against PyTorch / NumPy (`max abs diff < 1e-5` to `1e-6`, or exact `int16` with `fp32` tie-break parity) | 5–600 ms (greedy ~5–30 ms; Two-Speed `int16` Racing ~100–400 ms; 100-sim MCTS ~200–600 ms) |
| **Ultra-Light Browser / Mobile** | Pure Rust/TS lookahead + **JSON-exported GBDT trees or tiny 1-hidden-layer MLP** | Embedded 3-sample `verification` block inside every model JSON verified on load | 10–300 ms on CPU, zero server cost |
| **Desktop / Native Local Engine** | Native Rust/C++ + **L1/L2-cache-resident `int16` quantized NNUE (`<30–60 KB`) + L3-fit ~4 MB TT** or **ONNX Runtime / libtorch / candle** | Bit-exact legal move check + side-to-move symmetry check (`V(A,B)+V(B,A)≈0`) + float/int16 parity fixture | <0.1–1 ms (NNUE, 10M+ nodes/s) to 50 ms |
| **Live Ranked / Online Game Server** | Dedicated CPU worker pool with **explicit CPU/memory quotas**, **Two-Speed WASM SIMD (`int16` rollout + streamed `fp16` multi-net weights, ~50–60 MB RAM/worker)**, per-move hard wall-clock budget (disabled for deterministic ranked/daily modes), safe fallback, and strict SHA-256 manifest handshake | Continuous canary telemetry + live illegal-move/timeout counters + legal-move rule assertion before commit | 100–1,000 ms P50 (with elastic ceiling for critical turns) |

### CPU & WASM Forward-Pass & ABI Optimizations (Bit-Identical)
When deploying compact neural models inside Rust native or WebAssembly workers where forward passes and feature encoding dominate move latency:
1. **Zero-Serialization Fixed Binary State ABI + Streamed Binary Weights**:
   - Never serialize full game state objects through JSON on every move or rebuild 800-dim hand-engineered candidate arrays per tree node in single-thread WASM. Pack viewer-safe state into a **fixed-layout `~1 KB` binary struct (`Uint8Array`)** and stream native `fp16`/`int8` weights directly into WASM linear memory via a read callback (zero intermediate load buffer; shrinks WASM binary ~10× from multi-MB JSON stacks down to `<250 KB`).
   - On server-resident worker pools (e.g., 2 GB RAM for 3 workers), do **not** artificially starve model bundles to ~3 MB if a **15–25 MB streamed `fp16` multi-net bundle** (~55 MB total WASM memory) lets your Big Evaluator, `int16` Fast Rollout Net, and Diverse Opponent Pool coexist cleanly.
2. **Int16 SIMD Fast Rollout Net with FP32 Tie-Break Fallback**:
   - Run the high-frequency rollout policy in **16-bit integer SIMD (`i32x4.dot_i16x8`)** for `<100 µs/eval` throughput, automatically re-evaluating in `fp32` whenever the top-2 action logits fall within a quantization margin—achieving near-100% decision identity with full `fp32` at 3×–5× lower latency.
3. **Column-Major Zero-Input Skipping GEMV (+35–49% Speedup for Sparse MLPs)**:
   - Store linear weights transposed by input column (`W_col[in_idx][out_idx]`) and accumulate outputs in fixed chunks (e.g., 32 outputs at a time, preserving exact summation order and avoiding platform-divergent FMA so outputs remain bit-identical across x86/ARM/WASM).
   - Skip `if x[in_idx] == 0.0` before touching the column! In board games, ~60–75% of sparse observation inputs and ~50% of post-ReLU hidden activations are exact zeros.
4. **Normalization-Free Export & Per-Load Parity Files**:
   - Avoid BatchNorm/LayerNorm in small deployed MLPs so train and eval paths are identical.
   - Ship a compact `.parity` file (reference PyTorch outputs on a fixed state corpus) beside every checkpoint and assert exact match on every load.
5. **Lazy Dedicated Web Worker**:
   - Isolate heavy WASM neural players in their own dedicated Web Worker, instantiated lazily only when a user selects that AI tier, keeping initial page load zero-cost.
   - Always bundle JS/TS search engines (e.g., esbuild) before benchmarking or running strength ladders—unbundled dev module runners add getter indirection on every node expansion and can read 5×–10× slower than production!

### Outlier-Resistant Latency Budgeting (Theil-Sen + Bisection)
When choosing the shipped simulation count (`play_simulations`) to satisfy strict tail-latency SLAs (e.g., `p95 <= 1.5 s`, `p99.9 <= 2.5 s`):
1. **Never tune with fixed linear steps**—a single OS background spike on `p99.9` will prematurely halt the sweep far below true capacity.
2. **Fit a Theil-Sen robust regression line** (median slope across pairwise points, immune to outliers) through measured `(simulations, percentile_ms)` data, jump directly to its budget crossing, expand geometrically (`100, 200, 400...`) until the pass/fail verdict flips, then **bisect** to the safe bound. Re-measure any pass that fails on `p99.9` alone.
3. **Measure strictly on an idle machine** (not immediately after sustained training, when thermal throttling shifts move times by 15–20%), and **spend higher simulation budgets only where SPRT head-to-head matches prove real Elo gain**!

### Production Deployment Checklist
- [ ] Strip all training-only modules (`PrivCritic`, `AuxHeads`, replay buffers, debug RNG access) from exported inference bundles.
- [ ] Verify every checkpoint against its `.parity` sidecar on load (`max abs diff < 1e-5` to `1e-6`, or exact quantized match).
- [ ] Embed a **model + rules + feature-schema SHA-256 manifest** in every release artifact; fail fast if frontend/server/model versions drift.
- [ ] Benchmark **P50, P95, and P99** latency on realistic idle target hardware (and verify JS/WASM bundle mode, never unbundled dev runner).
- [ ] Maintain a **safe deterministic fallback** (fast greedy forward pass or tactical heuristic) if search exceeds its wall-clock deadline (keep search deterministic by never reading clocks inside core search logic when reproducible play is required).
- [ ] Keep legacy save/replay format compatibility whenever upgrading bundled WASM/native AI binaries.
