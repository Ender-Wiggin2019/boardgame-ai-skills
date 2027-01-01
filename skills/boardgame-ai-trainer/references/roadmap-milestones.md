# Universal M0–M4 Board Game AI Training Roadmap

Never jump straight into multi-week neural training. Progress through five gated milestones—do not advance to the next milestone until every exit gate passes.

---

## M0: Fidelity, Determinism & Information Boundary Gate

**Objective**: Prove the simulation environment is 100% faithful, deterministic, and leak-free.

**Core Work**:
- Build or bind the headless engine with seeded deterministic execution (`reset(seed)`).
- Unify legal action enumeration across main actions, free actions, and **all nested mid-resolution prompts**.
- Implement pure-data state cloning (`fork()`) and viewer-safe projection/determinization (`public_view`, `determinize`).
- Lock version fingerprints (rules hash + catalog hash + feature schema hash) into every dataset and checkpoint.
- If porting to Rust/C++ or implementing a custom simulator, run differential parity fuzzing against the reference engine / rulebook fixtures + real replay verification.

**Hard Exit Gates**:
- [ ] 0 failures across rulebook & edge-case scenario suites.
- [ ] >=5,000–10,000 random states (plus available real game replays) pass **100% exact legal-action & state parity** with the authoritative oracle.
- [ ] Zero-privileged-input unit test proves policy logits are bit-identical when hidden state is zeroed/perturbed.
- [ ] Cross-thread determinism check passes (same seed + actions -> identical terminal state regardless of thread count).

---

## M1: Evaluation Harness, Statistical Power & Baselines

**Objective**: Build a trustworthy scoreboard before training a single weight.

**Core Work**:
- Implement fast baseline opponents: Random Legal, Simple Tactical Heuristic, and (if applicable) Pure Search baseline.
- Compute required **paired, seat-rotated match counts** using `scripts/eval_power.py` for the target minimum detectable effect (e.g., +/-0.03 win-share or +/-15 Elo).
- Fix an immutable validation seed bank and (if replays exist) an **untouched external real-game position holdout set** to monitor out-of-distribution value calibration.
- Verify the **no-update dry run**: run a full rollout -> trajectory -> GAE/target -> loss -> eval cycle with optimizer disabled to confirm zero crashes, zero NaNs, and exact trajectory alignment.

**Hard Exit Gates**:
- [ ] Paired seat-rotated evaluation harness runs end-to-end with exact seed & seat symmetry.
- [ ] Required game count per comparison is explicitly recorded in project docs.
- [ ] Three-state verdict rule (`BETTER` / `WORSE` / `INCONCLUSIVE`) enforced in reporting scripts.
- [ ] Baseline scores/win-rates measured and archived.

---

## M2: Minimal Closed Loop (Cold Start + Throughput First)

**Objective**: Stand up the simplest end-to-end learning loop at maximum hardware utilization, with resumable operations.

**Core Work**:
- **Start clean on architecture**: small residual MLP, lightweight 2-level proposer, GBDT, or a compact **lossless Atomic Entity Table + raw linear skip** (`1–2L` Attention, `~1.5M–3M`, zero handcrafted strategic features) for multi-entity Euros—avoid giant 10M+ monolithic multi-head Transformers while features and action encodings are still churning.
- **Enable GPU batched inference from Day 1** (for neural routes) and measure GPU utilization + decisions/sec.
- Add core anti-overfitting & stability mechanisms from Day 1:
  - MCTS/AZ routes: **Playout Cap Randomization** (e.g., 25% full sims policy+value, 75% fast sims value-only), no slow promotion gate (always train on latest network + mix ~25–30% historical checkpoints).
  - Long-horizon PPO routes: **Segmented submission** + staleness cap + backpressure queue + separate advantage chains if distinct tactical/macro scales exist.
  - Replay cold-start routes: Whole-game/seed-group split + KL anchor to the cold-start checkpoint during early RL updates.
- Make every stage idempotent and **resumable after crash/reboot** (atomic stage markers + rolling trajectory cleanup + idle VRAM checkpoint unloading).

**Hard Exit Gates**:
- [ ] Learning curve clearly beats M1 baselines on paired fixed-seed evaluation.
- [ ] Hardware bottleneck is profiled and documented (`simulation` vs `encoding` vs `IPC` vs `GPU`).
- [ ] Long-run stability verified (no VRAM leak, no OS power throttling, clean restart from checkpoint).
- [ ] Post-baseline parity re-check passes on **strong-policy trajectories** (catches edge-case rule bugs random play never reached).

---

## M3: Scale-Up & Bottleneck-Driven Iteration

**Objective**: Push strength systematically by removing measured bottlenecks one at a time.

**Core Work**:
- **Step 3A — Speed First**: If CPU simulation/encoding limits throughput, port hot loops to compiled Rust/C++ (verified byte-identical against M0 oracle) before concluding training has plateaued.
- **Step 3B — Representation Diagnosis**: When improvement slows despite sufficient wall-clock iterations, run a **Value-Headroom Diagnostic** (rollout ground truth vs network value $R^2$, and frozen-backbone head-only retraining).
- **Step 3C — Architecture & Decoupled Stage Upgrade (Only When Diagnosed)**:
  - Upgrade flat MLP -> **Lossless Atomic Entity-Table Transformer** (with raw `asinh` linear skip, zero handcrafted strategic features) or **KataGo ResNet + Global Pooling** matching the game's natural topology (avoid city-compressed GNNs + bloated flat feature stacks).
  - For heavy imperfect-information Euros, **decouple responsibilities into orthogonal single-purpose stages** rather than cramming everything into one monolithic network: (1) search-free batched PPO (whole-command single clip, pure terminal residuals, non-saturating/mildly convex payoff), (2) offline-cached **Common-Deal Counterfactual Policy Gradient** (never supervised rollout-argmax copying!), and (3) **Root-Only Within-Decision Centered Afterstate Judge + Legal-Follow-Up Menu Correction** (never called inside deep OOD rollouts!).
  - Use **output-preserving (zero-initialized) surgery** whenever adding new features or widening layers on an active checkpoint, and enforce a **Complexity Budget**: delete any feature, plan-pushing prior, CVaR penalty, or heuristic patch that fails a powered paired CI.
- **Step 3D — Multi-Agent / Meta Calibration**:
  - In 3+ player games, check for unintended cooperative feeding or "giving up" behavior; calibrate win-share + relative score-margin utility.
  - In meta-heavy/live games, close the loop with **reality-calibrated opponent libraries** or external holdout checks.

**Hard Exit Gates**:
- [ ] One-change-at-a-time ablations pass paired evaluation gates; negative or neutral experiments are reverted/archived as patches (no dead flags in main code).
- [ ] Once initial baselines saturate (>80–90% win rate), rate milestones against **3–4 Fixed Calibrated Anchors** on fresh seeds (avoid rolling champions' pools that silently ratchet Elo upward via selection bias), and periodically verify monotonic rank agreement between low-sim eval and shipped high-sim play.

---

## M4: Plateau Breaking, Distillation & Production Deployment

**Objective**: Extract final competitive strength without blowing up inference latency, and ship a verified, maintainable artifact.

**Core Work**:
- **Post-Plateau Strength Levers**:
  - **Same-Architecture Ensemble Distillation**: Average multiple late-stage checkpoints on the student's own state distribution and distill into a single smooth network (reliably recovers 2–4+ pp after RL churn plateaus).
  - **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net + Progressive Racing**: For heavy imperfect-info Euros on CPU/WASM, distill a diff-updated accumulator MLP-Mixer hosting 4–5 rival styles in one shared trunk (`<100 µs/eval`) and pair it with root-only afterstate judging, within-turn action pairing, and progressive multi-world racing (`deals 1->32`, expected mean—never CVaR!).
  - **Selective Decision-Time Search**: Add bounded lookahead (PIMC / IS-MCTS / beam search) strictly at critical turns (endgame, boss fights, high-leverage rounds), or distill a microsecond `FastOppNet` if staying on multi-player MCTS.
- **Deployment & Parity**:
  - Export weights to the target runtime (Rust/WASM SIMD for browser zero-server play, ONNX/TorchScript/int16 NNUE for native CPU, or quantized JSON for tiny models).
  - Verify numerical agreement against PyTorch/training runtime (`max abs diff < 1e-5` to `1e-6`) on golden state fixtures.
  - Measure real P50/P95 latency under production concurrency limits and verify end-to-end game completion with zero illegal moves.

**Hard Exit Gates**:
- [ ] Exported runtime matches training model outputs within tolerance on golden fixtures.
- [ ] Full deployment benchmark meets P95 latency & memory ceilings.
- [ ] Live/external evaluation confirms strength transfers outside self-play distribution.
