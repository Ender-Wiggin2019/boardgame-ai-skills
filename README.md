<p align="center">
  <img src="assets/banner.svg" alt="Board Game AI Skills — Tabletop, Reinforcement Learning &amp; Agent Skill Suite" width="100%" />
</p>

# Board Game AI Skills

English | [简体中文](README.zh-CN.md)

An extensible, cross-platform **Agent Skill suite** for scoping, architecting, training, evaluating, and deploying AI players for tabletop and board games across the full complexity spectrum—from classic abstracts (Chess, Go, Othello) and light/mid modern Eurogames (Azul, Splendor, Cascadia, Ticket to Ride, Catan) to imperfect-information card games (Poker, Mahjong, shedding/trick-taking, Hanabi), heavy multi-player Eurogames, collectible card games, roguelike deck-builders, and auto-battlers.

All guidance is distilled into **abstract, reusable engineering methodology**—paired with zero-dependency Python helper scripts and progressive-disclosure reference manuals.

---

## Included Skills

| Skill | Role | Core Capabilities |
|---|---|---|
| **`boardgame-ai-architect`** | Opinionated Infrastructure & Tech-Selection Architect | Probes local hardware (`probe_hardware.py`), audits engine integration & replay quality, enforces policy information boundaries & CTDE, applies the **Opinionated 5-Route Doctrine (`Q1 -> Q5`)** to **push back explicitly** against tempting bad architectures and commit to **ONE unambiguous canonical route & recipe** (`recommend_stack.py`), and emits `ai-blueprint.json` with `P0 / P1 / P2` staging and a matched **Worked Case Study** (`references/case-studies.md`). |
| **`boardgame-ai-trainer`** | Training Methodology, Roadmap & Diagnostic Coach | Consumes `ai-blueprint.json`, jumps directly to the single committed `selected_recipe_section` and matching **M0–M4 Training & Diagnostic Case Study** (`references/case-studies.md`), enforces `P0`-only Day-1 scope, computes paired statistical power, Wilson Score 95% CI, SPRT, `reuse-ratio`, `value-panel`, and `log-audit` (`eval_power.py`), budgets wall-clock/storage (`throughput_budget.py`), diagnoses plateaus, and guides distillation & WASM/edge deployment. |

---

## The Opinionated 5-Route Doctrine (`Q1 -> Q5`)

Instead of presenting an overwhelming 20-algorithm encyclopedia, this suite collapses every board game AI decision into **5 Canonical Routes**—walk `Q1 -> Q5` in strict order and **stop at the first "YES"**:

```text
Q1. Missing a faithful headless simulator (UI-only / unverified rewrite)?
    └─ YES ──► BLOCKED: Build M0 Headless Compiled Engine + Parity Gate FIRST.

Q2. Bluffing/deception equilibrium OR pure cooperative convention-making is core?
    └─ YES ──► Route 4 — Equilibrium & Belief (MCCFR/DeepCFR/ReBeL or OBL/Other-Play)  [Case 6]

Q3. Time budget = hours, OR target = casual/club, OR (heavy game on CPU-only / zero-server browser)?
    └─ YES ──► Route 5 — Pragmatic Zero-GPU Fast Track (Lookahead + CMA-ES / GBDT)     [Case 7]

Q4. 2P, deterministic within each turn/round, branching <= 80 (not a large spatial grid)?
    └─ YES ──► Route 1 — Search + Tiny <30 KB L1/L2 NNUE (Alpha-Beta LMR/RFP/FP)       [Case 1]

Q5. Tree search breaks down OR bottlenecks RL scaling (card pool >100, horizon >200, <100 ms timer, heavy dice/4-8P hidden, combinatorial cards, or multi-entity 3-4P economic Euros)?
    ├─ YES ──► Route 3 — High-Throughput Direct Policy RL (Atomic Entity-Table / Decoupled Batched PPO + CTDE/CRN, or DMC) [Case 4, 5]
    └─ NO  ──► Route 2 — Neural-Guided MCTS / KataGo-Style Search (KataGo / Compact AZ / IS-MCTS)                          [Case 2, 3]
```

### Worked Casebooks (Learn by Studying 7 End-to-End Cases)
- **Architecture Selection & Pushback Casebook**: [skills/boardgame-ai-architect/references/case-studies.md](skills/boardgame-ai-architect/references/case-studies.md) — `Q1 -> Q5` traces, tempting wrong asks we refuse, reproducible CLI commands, and Day-1 `P0` blueprints across all 7 archetypes.
- **M0–M4 Training & Diagnostic Casebook**: [skills/boardgame-ai-trainer/references/case-studies.md](skills/boardgame-ai-trainer/references/case-studies.md) — concrete failure modes (sawtooth perspective bugs, L3 TT DRAM cliffs, 18× reuse memorization, 2.6M-sample `log-audit` false plateaus, 4P 200-game variance mirages, async PPO early-act staleness drops, before-state argmax distillation failures, and plan-pushing/CVaR traps) and measured fixes.

### 4-Pillar Scaling & Architecture Law (When *Not* to Default to a Transformer)

Verified superhuman board-game AIs rarely win by throwing maximum parameter count at the problem—they win by matching **Engine × Scale × Parameter Budget × Training Method** so throughput and signal purity multiply together:

| Game Regime | Parameter Budget | Verified Winning Architecture (Transformer Verdict) | Hardware & Wall-Clock | Fatal Trap Avoided |
|---|---|---|---|---|
| **Compact 2P Tactical / Drafting Euros** (`<=80` branching) | **`10K–50K`** (`<30–100 KB int16`) | **Tiny L1/L2-resident `int16` NNUE** + Alpha-Beta (`LMR/RFP/FP` + `~4 MB` L3 TT + `k!` canonical sorting). **NO Transformer/ResNet.** | Laptop **CPU-only** (`10M+` nodes/s), **3–7 days** | "Go Hammer" / widening leaf nets (`-22–44%` NPS loses equal-time Elo) |
| **Compact 2–4P Public Euros / WASM** (`<=300` inputs) | **`300K–700K`** | **Normalization-Free Residual MLP** (`4×256`) + Compact AZ + Exact Eval Memo. **NO Transformer** unless saturation proven. | **CPU-only** or 1 GPU, **2–7 days** | BatchNorm drift, Python-per-leaf dispatch, rolling-pool Elo inflation |
| **Large 2P Spatial Territory Grids** (Go, Hex) | **`1M–40M`** | **Spatial ResNet + Global Pooling** (KataGo). **NO vanilla Transformer.** | **1–4 GPUs**, **days–weeks** | Binary-only vanilla AZ (`5×–20×` slower) |
| **Heavy Multi-Entity 3–4P Euros** (`50–300` entities, delayed scoring) | **`1.5M–4M` per role** (4 orthogonal nets) | **Compact `1–2L` Atomic Entity-Table Transformer** + raw `asinh` skip (main policy & root-only judge) + **NNUE-Style Incremental Running-Sum Multi-Style Rollout Mixer** (NO attention in rollouts!). | **1 consumer GPU / 32–64 GB MPS**, **4–7 days** | Monolithic 8M nets, search-locked ExIt, TD self-grading, plan-pushing priors, CVaR, argmax copying |
| **Massive-Content TCGs / Deck-Builders / 8P Auto-Battlers** (`250–10,000+` cards) | **`5M–40M`** | **Deep `6–8L` Entity-Set Transformer + Dynamic Candidate Scorer** + Async Segmented PPO + CTDE / Reality-Calibrated Libraries. | **T3 Workstation / T4 Cluster**, **1–3 weeks** | Per-card imperative code, unsegmented async PPO staleness, insular 8P self-play |

### Cut from Modern Practice (What NOT to Build by Default)

To prevent teams from wasting weeks on historical baggage that fails to pay off in modern board-game AI, this suite explicitly **cuts or strictly scopes** eight tempting patterns:
- **Small-dataset human SL + KL anchors (`<5,000` games)**: Keep them as an untouched OOD benchmark; train cleanly from zero self-play (only use SL when zero-GPU or `>=5,000–10,000+` clean expert games exist).
- **2-Level BC Action Proposers + 35/65 CRN-GRPO hybrids**: Replaced by **Factored Command Grammars** + **Search-Free Batched PPO** (`50k–250k+ games/hr`).
- **Default CTDE `PrivCritic` & multi-head auxiliary soups**: Unnecessary on 40–150-step numeric-VP Euros (reserve `PrivCritic` for extreme 400–1,000-step `T4B`/Mahjong; aux heads for binary-outcome Go / sparse AZ).
- **Zero-init "network surgery" & Ensemble Distillation by default**: When modern CPU NNUE or GPU search-free PPO trains cleanly in 3–7 days, retrain clean instead of patching legacy weights (reserve strictly for multi-week `T4B`).
- **Flat-MLP-first-then-rewrite in M3**: Stay on NNUE/MLP forever on compact boards (`<=300` inputs); start directly on a lossless Atomic Entity Table on Day 1 for heavy multi-entity Euros.
- **Proven negative-ROI myths**: Archetype plan-pushing priors, CVaR/worst-quartile rollout selection, supervised rollout-`argmax` copying, TD self-grading in delayed-scoring Euros, purging older replay shards ("Pure Elite Data Trap"), saturating `arctan` utilities, global MAE worship, and uncached multi-pass rollout regeneration.

---

## Coverage Across the Complexity Spectrum

- **T0 — Small Perfect-Info Abstracts** (Tic-Tac-Toe, Connect Four, Othello, Checkers): Bitboards, Alpha-Beta + L3-Fit Transposition Tables, or lightweight AlphaZero.
- **T1 — Large Perfect-Info Classics**:
  - Tactical piece-exchange games (Chess, Xiangqi, Shogi): Alpha-Beta (LMR/RFP/FP + L3-fit TT) + **NNUE** (equal-wall-clock sizing, 50/50 hybrid targets, diverse replay pool).
  - Spatial / large-branching games (Go, Hex, Amazons): **KataGo** paradigm (Global Pooling, Playout Cap Randomization, Auxiliary Ownership/Score Heads, Policy Target Pruning) & **Gumbel AlphaZero**.
- **T2A / T2B — Light & Mid Modern Eurogames** (Azul, Splendor, Cascadia, Ticket to Ride, Catan): **Tiny L1/L2-Cache Quantized NNUE (`<30 KB int16`, 10M+ nodes/s pure CPU) + Alpha-Beta (LMR/RFP/FP + L3-fit ~4 MB TT)** for 2P tactical Euros; Expectimax/MCTS + **CMA-ES** (`hours` budget); **CPU-only or GPU Compact AlphaZero** (compiled Rust/C++ forward pass + normalization-free MLP + pre-deal round-boundary stopping + eval memo + conservative exact endgame proof & two-pass past-boundary refinement); or vectorized **Maskable PPO**.
- **T3A / T3B — Imperfect-Info & Combinatorial Card Games**: **MCCFR / DeepCFR / ReBeL** for bluffing-critical games (Poker, Liar's Dice); **OBL / Other-Play + SPARTA** for cooperative hidden-info games (Hanabi); **DMC** or **Large-SL + Oracle/CTDE + PPO** for combinatorial/multi-player card games.
- **T4A — Heavy Multi-Player Modern Eurogames**: Zero-GPU Domain Lookahead + **GBDT / Tiny-MLP**; **Lossless Atomic Entity-Table + Raw Linear Skip** (zero handcrafted strategic features, 1–2L Attention) + **One-Shot Factored Commands (Whole-Command Single PPO Clip)**; **Orthogonal 4-Role Decoupling** (MCTS/SL bootstrap → search-free massive batched PPO on pure terminal residuals & non-saturating/convex payoff + 50/50 frozen multi-objective league → offline-cached **Common-Deal Counterfactual Policy Gradient** → **Root-Only Within-Decision Centered Afterstate Judge + Legal-Menu Cross-Attention Correction** → **Incremental Running-Sum ("NNUE-Style") Multi-Style Rollout Net** powering Two-Speed Progressive Multi-World Racing, `deals 1→32`, expected mean, within-turn action pairing).
- **T4B — Massive-Content TCGs, Roguelike Deck-Builders & Auto-Battlers**: Presentation-stripped headless host or **Declarative Orthogonal Card IR**; **Entity-Set Transformer + Dynamic Candidate Scoring**; **Async Segmented PPO + Dual-Chain GAE + CTDE**; **Reality-Calibrated Opponent Libraries**; Ensemble Distillation & Selective Decision-Time Search.
- **Cross-Cutting — Card-Driven Games Methodology** (`card-driven-architecture.md` & `card-driven-training.md`): Universal 4-part card tokenization (`CardID + StaticAttrs + DynamicContext [+ RuleText_Emb]`), engine-precomputed public consequences, dynamic candidate scoring, 3-lever draw-luck variance control (leakage probe + CTDE + same-seed CRN), and two-timescale credit assignment (drafting vs tactical play).

---

## Installation

This repository follows the multi-skill plugin publishing standard and works across major coding-agent hosts:

### 1. Universal CLI (`skills.sh` / Vercel Skills)

```bash
# Install the entire skill suite
npx skills add Ender-Wiggin2019/boardgame-ai-skills

# Or install a single self-contained skill
npx skills add Ender-Wiggin2019/boardgame-ai-skills --skill boardgame-ai-architect
npx skills add Ender-Wiggin2019/boardgame-ai-skills --skill boardgame-ai-trainer
```

### 2. Antigravity (Native Plugin)

Clone into your global or workspace plugins directory (Antigravity auto-discovers root `plugin.json` + `skills/*/SKILL.md`):

```bash
git clone https://github.com/Ender-Wiggin2019/boardgame-ai-skills.git \
  "$HOME/.gemini/config/plugins/boardgame-ai-skills"
```

### 3. Claude Code (Plugin Marketplace)

```text
/plugin marketplace add Ender-Wiggin2019/boardgame-ai-skills
/plugin install boardgame-ai-skills
```

### 4. OpenAI Codex / Cursor / OpenCode / Gemini CLI

Copy or symlink the individual skill directories under `skills/` into your host's skills folder:

```bash
git clone https://github.com/Ender-Wiggin2019/boardgame-ai-skills.git /tmp/boardgame-ai-skills
cp -R /tmp/boardgame-ai-skills/skills/* "${CODEX_HOME:-$HOME/.codex}/skills/"
```

---

## Repository Structure

Each skill under `skills/` is **100% self-contained** (no broken cross-directory relative links when installed standalone):

```text
boardgame-ai-skills/
├── plugin.json                              # Antigravity native plugin manifest
├── .claude-plugin/
│   ├── plugin.json                          # Claude Code plugin manifest
│   └── marketplace.json                     # Claude Code marketplace catalog
├── assets/
│   ├── banner.svg                           # Monochrome README banner (generated by generate_banner.py)
│   ├── generate_banner.py                   # Zero-dep programmatic SVG banner generator
│   └── logo.svg                             # Plugin icon
├── schemas/ai-blueprint.schema.json         # Formal Skill 1 -> Skill 2 handoff schema
├── tests/test_skills_repo.py                # Validation tests for scripts, links, & manifests
└── skills/
    ├── boardgame-ai-architect/
    │   ├── SKILL.md
    │   ├── agents/openai.yaml
    │   ├── scripts/
    │   │   ├── probe_hardware.py            # Zero-dep CPU/GPU/MPS/RAM/Disk tier probe
    │   │   └── recommend_stack.py           # Deterministic stack recommender & blueprint generator
    │   └── references/
    │       ├── selection-matrix.md          # 5-Route Doctrine + T0-T4B lookup matrix
    │       ├── case-studies.md              # 7 Worked Selection & Pushback Case Studies
    │       ├── card-driven-architecture.md  # Universal card-pool representation & 4-quadrant split
    │       ├── engine-integration.md
    │       ├── hardware-sizing.md
    │       └── data-and-boundaries.md
    └── boardgame-ai-trainer/
        ├── SKILL.md
        ├── agents/openai.yaml
        ├── scripts/
        │   ├── eval_power.py                # Sample-size, Wilson 95% CI, SPRT, reuse-ratio, value-panel & log-audit
        │   └── throughput_budget.py         # Wall-clock, Playout Cap & disk estimator
        └── references/
            ├── roadmap-milestones.md
            ├── case-studies.md              # 7 Worked M0-M4 Training & Diagnostic Case Studies
            ├── engineering-invariants.md
            ├── card-driven-training.md      # Cross-cutting card-game training, CRN/CTDE & 2-timescale guide
            ├── evaluation-and-diagnostics.md
            ├── deployment-and-distillation.md
            └── archetypes/
                ├── classic-search-and-nnue.md
                ├── katago-and-alphazero.md
                ├── light-euro-fast-track.md
                ├── imperfect-info-and-cards.md
                ├── heavy-euro-hybrid-rl.md
                └── massive-content-ppo-ctde.md
```

---

## Quick Script Usage

All helper scripts require only **Python 3.9+ standard library** (zero `pip install`):

```bash
# 1. Probe local compute tier & operational warnings
python3 skills/boardgame-ai-architect/scripts/probe_hardware.py

# 2. Generate an architecture blueprint
python3 skills/boardgame-ai-architect/scripts/recommend_stack.py \
  --name "My Eurogame" --players 4 --info heavy_hidden --stochasticity moderate \
  --branching large --horizon long --content medium --topology graph \
  --compute-tier T2_CONSUMER_GPU_OR_MPS --replays none --engine headless_script

# 3. Compute statistically powered paired games for a 4-player game
python3 skills/boardgame-ai-trainer/scripts/eval_power.py sample-size --players 4 --delta 0.03 --paired

# 4. Estimate training wall-clock & rolling disk footprint
python3 skills/boardgame-ai-trainer/scripts/throughput_budget.py \
  --games-per-min 500 --decisions-per-game 110 --target-decisions 150000000 --gpu-util-pct 35
```

---

## Extending This Skill Suite

The architecture is designed for zero-friction expansion:

1. **Add a new game archetype**: Drop a new recipe Markdown file into `skills/boardgame-ai-trainer/references/archetypes/` and add one routing bullet in `skills/boardgame-ai-trainer/SKILL.md` plus a branch in `recommend_stack.py`.
2. **Add a new skill to the family** (e.g., `boardgame-ai-evaluator` or `boardgame-ai-deployer`): Create `skills/<new-skill-name>/SKILL.md` with its own self-contained `references/`, `scripts/`, and `agents/openai.yaml`.
3. **Run repository checks**:
   ```bash
   python3 -m unittest discover -s tests -v
   ```

## License

[MIT](LICENSE)
