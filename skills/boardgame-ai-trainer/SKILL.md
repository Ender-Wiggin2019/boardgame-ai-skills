---
name: boardgame-ai-trainer
description: >-
  Guide end-to-end training execution for board game and tabletop AI systems: select the
  concrete algorithm recipe (Alpha-Beta/NNUE, KataGo, Compact AlphaZero, CMA-ES, GBDT+Search,
  CFR/DeepCFR/ReBeL, DMC, or Search-Free / Segmented PPO), generate a gated M0-M4 training roadmap,
  design statistically powered paired evaluations, diagnose plateaus and throughput bottlenecks,
  and plan distillation and lightweight deployment. Use this skill after scoping infrastructure
  (or with an existing ai-blueprint.json), when writing a training loop, evaluating checkpoints,
  or troubleshooting a stalled or overfitting board game AI.
---

# Board Game AI Trainer

Execute a disciplined, evidence-driven training lifecycle—from parity-verified baseline (`M0`) to statistically validated competitive deployment (`M4`).

Respond in the user's language while preserving canonical technical terms (`NNUE`, `KataGo`, `IS-MCTS`, `PUCT`, `PPO`, `GAE`, `CTDE`, `CFR`, `SPRT`, `WASM SIMD`).

> **Cut Before You Start (Do NOT Over-Engineer)**: Skip these legacy patterns unless your blueprint explicitly calls for them—they waste weeks of engineering/GPU without lifting strength in most board games:
> - **Small-replay SL + KL anchors (`<5,000` human games)**: keep them as an untouched OOD benchmark; train cleanly from zero self-play.
> - **2-level BC action proposers + 35/65 CRN-GRPO hybrids**: use Factored Command Grammars + Search-Free Batched PPO instead.
> - **Default CTDE `PrivCritic` & multi-head auxiliary soups**: unnecessary on standard 40–150-step numeric-VP Euros (reserve `PrivCritic` for extreme 400–1,000-step `T4B`/Mahjong; aux heads for binary-outcome spatial Go / sparse AZ).
> - **Zero-init "network surgery" & Ensemble Distillation by default**: when modern CPU NNUE or GPU search-free PPO trains in 3–7 days, retrain cleanly instead of patching legacy weights (reserve both strictly for multi-week `T4B`).
> - **Proven negative-ROI traps**: archetype plan-pushing priors, CVaR/worst-quartile selection, supervised rollout-`argmax` copying, TD self-grading in delayed-scoring Euros, purging old shards ("Pure Elite Data Trap"), saturating `arctan` payoffs, global MAE worship, and uncached multi-pass rollout regeneration.

## Workflow

### Step 1: Load or Reconstruct the Committed Architecture Blueprint

1. If an `ai-blueprint.json` exists in the workspace (produced by `boardgame-ai-architect`), read `architecture_decision` **first** and lock onto these exact fields:
   - `canonical_route` + `selected_recipe_id` — the single committed route and recipe.
   - `archetype_reference` + `selected_recipe_section` — the exact file and heading to execute.
   - `worked_case_reference` — the matching worked execution & diagnostic case in [case-studies.md](./references/case-studies.md).
   - `p0_day1_stack` — **ONLY** what to implement during `M0–M2`.
   - `p1_m3_upgrades` — gated upgrades to add **one at a time** in `M3` after diagnostics confirm.
   - `p2_m4_finishers` — post-plateau / inference-only finishers reserved strictly for `M4`.
   - `pushback_against_common_mistake` + `explicitly_rejected` — do **not** drift back into rejected paradigms unless hardware, data, or strength targets change.
2. If no blueprint exists, run `boardgame-ai-architect` (or its `recommend_stack.py` script) first rather than guessing from a menu of algorithms.

### Step 2: Jump Straight to the Single Committed Recipe Section & Matching Case Study

Follow strict progressive disclosure—open **only** the `archetype_reference` file named in `ai-blueprint.json` and jump directly to `selected_recipe_section` (plus its top `P0 / P1 / P2` priority table), then read the matching `worked_case_reference` section in [case-studies.md](./references/case-studies.md) to anticipate exact failure modes and diagnostic pivots:

- **T0 / Tactical T1** (Chess, Checkers, Othello, Connect Four): [classic-search-and-nnue.md](./references/archetypes/classic-search-and-nnue.md)
- **Spatial T1 / Spatial T2** (Go, Hex, large-board abstracts & transferable KataGo techniques): [katago-and-alphazero.md](./references/archetypes/katago-and-alphazero.md)
- **T2A / T2B Light & Mid Euros** (Azul, Splendor, Cascadia, Ticket to Ride, Catan — including Tiny L1/L2-Cache NNUE + Alpha-Beta, CMA-ES, Compact AlphaZero, Maskable PPO): [light-euro-fast-track.md](./references/archetypes/light-euro-fast-track.md)
- **T3A / T3B Imperfect-Info & Card Games** (Poker, Liar's Dice, Hanabi, Mahjong, Shedding/Trick-Taking): [imperfect-info-and-cards.md](./references/archetypes/imperfect-info-and-cards.md)
- **T4A Heavy Multi-Player Euros** (Economic network builders, card-and-tile engine builders, multi-resource Euros): [heavy-euro-hybrid-rl.md](./references/archetypes/heavy-euro-hybrid-rl.md)
- **T4B Massive-Content TCGs, Roguelike Deck-Builders & Auto-Battlers**: [massive-content-ppo-ctde.md](./references/archetypes/massive-content-ppo-ctde.md)

> **Anti-Scope-Creep Rule**: Do **not** implement `P1` or `P2` components (e.g., LMR/RFP/FP, aux heads, entity transformers, two-pass boundary search, exact endgame proofs, ensemble distillation) on Day 1. Land a clean, verified `P0` closed loop (`M0–M2`) first, then promote `P1`/`P2` levers one at a time via statistically powered equal-time tests.

Cross-cutting reference guides:
- Always keep the cross-game guardrails from [engineering-invariants.md](./references/engineering-invariants.md) active regardless of archetype.
- For **any card-driven game** (deck-builders, card-engine Eurogames, multi-player auto-battlers, TCGs, or combinatorial card play—or whenever the blueprint lists `references/card-driven-training.md`), also read [card-driven-training.md](./references/card-driven-training.md) for entity-set candidate scoring, draw-luck variance control (CTDE + CRN), and two-timescale credit assignment.

### Step 3: Build & Gate the M0–M4 Training Roadmap

Read [roadmap-milestones.md](./references/roadmap-milestones.md) and adapt the five gated milestones to the user's exact game and compute tier:

- **M0 — Fidelity & Boundary Gate**: Rules parity (100% deterministic & byte/command matched), unified legal-action + prompt enumeration, zero-leakage policy test, version fingerprinting.
- **M1 — Evaluation Harness & Baselines**: Compute required paired, seat-rotated sample size BEFORE running any ablation; establish random, heuristic, and (if available) external holdout human test sets.
- **M2 — Minimal Closed Loop (Cold Start + Speed First)**: Wire batched GPU inference (or fast CPU search), simplest working model (small MLP / proposer / heuristic / GBDT), Playout Cap / segmented submission, and resumable checkpointing. Verify throughput before scaling.
- **M3 — Scale-Up & Bottleneck-Driven Iteration**: Profile throughput first; only change architectures (e.g., MLP → Entity Transformer / GNN) after a **value-headroom diagnostic** proves representation saturation. Use output-preserving (zero-initialized) surgery when extending inputs/layers.
- **M4 — Plateau Breaking & Lightweight Deployment**: Apply verified post-plateau levers (same-architecture ensemble distillation, selective test-time search, distilled fast opponent nets) and export bit-aligned CPU/WASM/JSON inference bundles.

### Step 4: Quantify Evaluation Power & Wall-Clock Budgets

Do not guess sample sizes or run durations—run the bundled calculators:

1. **Evaluation sample size, Wilson 95% CI, SPRT, sample reuse, value panel, and training-log audit**:

```bash
# Required paired seat-rotated games to detect +0.03 win-share in a 4-player game
python3 ./scripts/eval_power.py sample-size --players 4 --delta 0.03 --paired

# Analyze WDL results using Wilson Score 95% CI (honest even at 10/10 wins) or paired mean-diff
python3 ./scripts/eval_power.py analyze --players 2 --wins 10 --losses 0
python3 ./scripts/eval_power.py analyze --players 4 --games 1700 --mean-diff 0.045 --std-diff 0.40

# Sequential Probability Ratio Test for fast equal-time promotion gating
python3 ./scripts/eval_power.py sprt --wins 185 --losses 130 --draws 25 --elo0 0 --elo1 25

# Check self-play sample reuse ratio to prevent value-head memorization
python3 ./scripts/eval_power.py reuse-ratio --games-per-gen 3000 --decisions-per-game 56 --steps-per-gen 1000 --batch-size 512

# Unbiased noise-corrected value MSE over an R>=16 reshuffled replay panel
python3 ./scripts/eval_power.py value-panel --input panel.jsonl

# Audit training logs after scaling dataset size (detects premature cosine cutoff & legacy weight_decay drag)
python3 ./scripts/eval_power.py log-audit --dataset-size 2600000 --model-params 15000 --max-epochs 24 --best-epoch 23 --final-val-slope -0.002 --weight-decay 1e-4
```

2. **Throughput & storage budget**:

```bash
python3 ./scripts/throughput_budget.py \
  --games-per-min 600 \
  --decisions-per-game 120 \
  --target-decisions 200000000 \
  --bytes-per-decision 400
```

### Step 5: Diagnose Plateaus, Regressions & Deployment Parity

- When training stalls, metrics diverge from live strength, or an ablation shows unclear results, consult [evaluation-and-diagnostics.md](./references/evaluation-and-diagnostics.md) and follow its diagnostic decision tree (Throughput → Intake/Staleness → Value-Headroom → Evaluation Noise → Distribution Shift) before trying exotic algorithmic tricks.
- When preparing production/browser/edge release, consult [deployment-and-distillation.md](./references/deployment-and-distillation.md).

## Validation Checklist

Before closing any training plan or diagnostic turn, confirm:
- [ ] Only ONE committed recipe (`selected_recipe_id` + `selected_recipe_section`) is active, and `M0–M2` contains strictly `P0` components (no premature `P1`/`P2` scope creep).
- [ ] Every milestone (`M0`–`M4`) has a measurable exit gate—including a **side-to-move perspective symmetry test** for 2P search evaluators—and no open-ended "train until good".
- [ ] Sample sizes for A/B experiments were computed via `eval_power.py`, WDL confidence intervals use **Wilson Score 95% CI**, search-leaf networks are compared under **equal wall-clock time**, and verdicts strictly use `BETTER` / `WORSE` / `INCONCLUSIVE`.
- [ ] Speed/throughput profiling and training-log audits (`log-audit` / `reuse-ratio`) precede architecture widening or algorithmic complexity upgrades.
- [ ] Rejected experiments are documented cleanly and dead feature flags are pruned from the core training loop.
