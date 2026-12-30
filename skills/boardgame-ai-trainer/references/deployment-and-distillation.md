# Plateau Breaking, Distillation & Production Deployment

Once M3 training matures, the final 10–20% of practical competitiveness and product usability comes from **distillation, targeted inference-time compute, and zero-drift lightweight deployment**.

---

## 1. Breaking Post-Plateau Churn via Ensemble Distillation

In late-stage RL (PPO or self-play), training often hits a noisy equilibrium where the agent wins/loses coin-flip games inconsistently across snapshots—and simply decaying the learning rate barely reduces policy churn.

**Proven Recipe (Same-Architecture Ensemble Distillation)**:
1. Collect 4–8 strong, diverse late-stage checkpoints (from different update steps or seeds with the **same architecture**).
2. Generate target state distributions by rolling out the **student's current policy** (on-policy state visitation avoids covariate shift).
3. Compute the **smooth ensemble average** of teacher policy logits/probabilities and value predictions on those states.
4. Train a single student network (initialized from a strong checkpoint) with KL divergence to the ensemble policy + MSE/HL-Gauss to the ensemble value.
5. **Why it beats search-label distillation**: Ensemble teachers produce dense, smooth, low-variance probability targets across every legal move, whereas sparse search re-picks carry high noise and tiny Q-value margins that networks struggle to absorb.

---

## 2. Targeted Test-Time Search (Compute Only Where It Matters)

Running deep search at every decision of a 400–800 step game is prohibitively slow for real-time play, yet pure greedy policies make avoidable within-turn ordering and endgame blunders.

- **Critical-Turn Gating**: Invoke test-time search (PIMC rollouts, IS-MCTS, or bounded beam search) strictly on high-leverage phases—e.g., endgame scoring turns, boss/elite encounters, or era transitions—while running fast greedy forward passes elsewhere.
- **Note on Confidence Gating**: Greedy top-1 probability is often a weak predictor of whether search will change the move; gating by **game phase / turn leverage** is generally more reliable than gating by policy confidence alone.
- **Distilled Microsecond Opponent Model (`FastOppNet`) for Multi-Player Search**:
  - Standard MCTS in 3–4P games often assumes static/passive opponents or spends 75% of its compute running the heavy main network on opponent turns.
  - **High-ROI Solution**: Distill a tiny, microsecond-latency opponent scorer from your main policy (reusing compact root + candidate features) and invoke it for opponent nodes inside PUCT/lookahead search. This eliminates passive-opponent blind spots (such as feeding shared resources to rivals) at <10% latency cost.

---

## 3. Zero-Server & Low-Latency Deployment Patterns

| Target Environment | Recommended Runtime & Model Format | Numerical Parity Standard | Typical Move Latency |
|---|---|---|---|
| **Browser / Web App (Zero Inference Server)** | **Rust Engine + Model compiled to WebAssembly (WASM SIMD)** running inside a **Web Worker** (weights embedded or fetched as gzipped binary/JSON) | Golden fixture check against PyTorch / NumPy (`max abs diff < 1e-5` to `1e-6`) | 5–600 ms (greedy ~5–30 ms; 100-sim MCTS ~200–600 ms) |
| **Ultra-Light Browser / Mobile** | Pure Rust/TS lookahead + **JSON-exported GBDT trees or tiny 1-hidden-layer MLP** | Embedded 3-sample `verification` block inside every model JSON verified on load | 10–300 ms on CPU, zero server cost |
| **Desktop / Native Local Engine** | Native Rust/C++ + **L1/L2-cache-resident `int16` quantized NNUE (`<30–60 KB`) + L3-fit ~4 MB TT** or **ONNX Runtime / libtorch / candle** | Bit-exact legal move check + side-to-move symmetry check (`V(A,B)+V(B,A)≈0`) + float/int16 parity fixture | <0.1–1 ms (NNUE, 10M+ nodes/s) to 50 ms |
| **Live Ranked / Online Game Server** | Dedicated worker pool with **explicit CPU/memory quotas**, per-move hard wall-clock budget, safe timeout fallback to fast greedy policy, and strict version handshake | Continuous canary telemetry + live illegal-move/timeout counters | 30–2,000 ms (depends on real-time vs turn-based SLA) |

### CPU & WASM Forward-Pass Optimizations (Bit-Identical)
When deploying compact MLPs (<1M params) inside Rust native or Browser WebAssembly workers where forward passes dominate >85% of move time:
1. **Column-Major Zero-Input Skipping GEMV (+35–49% Speedup)**:
   - Store linear weights transposed by input column (`W_col[in_idx][out_idx]`) and accumulate outputs in fixed chunks (e.g., 32 outputs at a time, preserving exact summation order and avoiding platform-divergent FMA so outputs remain bit-identical across x86/ARM/WASM).
   - Skip `if x[in_idx] == 0.0` before touching the column! In board games, ~60–75% of sparse observation inputs and ~50% of post-ReLU hidden activations are exact zeros.
2. **Normalization-Free Export & Per-Load Parity Files**:
   - Avoid BatchNorm/LayerNorm in small deployed MLPs so train and eval paths are identical.
   - Ship a compact `.parity` file (reference PyTorch outputs on a fixed state corpus) beside every checkpoint and assert exact match on every load.
3. **Lazy Dedicated Web Worker**:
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
