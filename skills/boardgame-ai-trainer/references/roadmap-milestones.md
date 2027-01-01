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
- **Match Day-1 architecture directly to game scale (`selection-matrix.md §1B`)**: `<30 KB` NNUE for compact 2P tactical games; `~500K` norm-free MLP for compact 3–4P public Euros; **lossless Atomic Entity Table + raw `asinh` skip** (`1–2L`, `~1.5–3M`, zero handcrafted strategic features) directly on Day 1 for heavy multi-entity Euros—do not write throwaway 800-dim flat MLP encoders only to rewrite them in M3, and skip unnecessary `PrivCritic`, aux-head soups, and small-replay SL pipelines (`<5,000` human games).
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
- **Step 3C — Decoupled Stage Upgrade & Complexity Pruning (Only When Diagnosed)**:
  - For heavy imperfect-information Euros, **decouple responsibilities into orthogonal single-purpose stages** rather than cramming everything into one monolithic network: (1) search-free batched PPO (whole-command single clip, pure terminal residuals, non-saturating/mildly convex payoff), (2) offline-cached **Common-Deal Counterfactual Policy Gradient** (never supervised rollout-argmax copying!), and (3) **Root-Only Within-Decision Centered Afterstate Judge + Legal-Follow-Up Action-Table Correction** (never called inside deep OOD rollouts!).
  - Enforce a **Complexity Budget (`<5k–10k LOC`)**: delete any feature, plan-pushing prior, CVaR penalty, or heuristic patch that fails a powered paired CI. When clean retraining takes 3–7 days, prefer clean retrains over Frankenstein zero-init surgery (reserve zero-init surgery strictly for multi-week `T4B` live-patch games).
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
- **Post-Plateau Strength Levers (Match Strictly to Route)**:
  - **Heavy Multi-Entity Euros (`Route 3`)**: Distill an **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** (diff-updated accumulators, sister cloning, 4–5 rival styles in one trunk, `<100 µs/eval`) and pair it with root-only afterstate judging, within-turn action pairing, and progressive multi-world racing (`deals 1->32`, expected mean—never CVaR!).
  - **Massive-Content `T4B` Only**: Optional **Same-Architecture Ensemble Distillation** (if late-stage PPO enters noisy churn) + **Selective Decision-Time Search** strictly at critical high-leverage turns. (Not needed on clean NNUE/AB or 4-role decoupled heavy Euros!)
- **Deployment & Parity**:
  - Export weights to the target runtime (Rust/WASM SIMD for browser zero-server play, ONNX/TorchScript/int16 NNUE for native CPU, or quantized JSON for tiny models).
  - Verify numerical agreement against PyTorch/training runtime (`max abs diff < 1e-5` to `1e-6`) on golden state fixtures.
  - Measure real P50/P95 latency under production concurrency limits and verify end-to-end game completion with zero illegal moves.

**Hard Exit Gates**:
- [ ] Exported runtime matches training model outputs within tolerance on golden fixtures.
- [ ] Full deployment benchmark meets P95 latency & memory ceilings.
- [ ] Live/external evaluation confirms strength transfers outside self-play distribution.
