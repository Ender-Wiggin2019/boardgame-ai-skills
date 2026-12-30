---
name: boardgame-ai-architect
description: >-
  Assess feasibility, probe local training hardware, select game-engine integration patterns,
  audit data and information boundaries, and commit to ONE unambiguous primary AI stack
  (Alpha-Beta/NNUE, KataGo, Compact AlphaZero/Gumbel, CMA-ES, GBDT+Search, CFR/DeepCFR/ReBeL,
  DMC, or PPO/CTDE) with ranked alternatives and P0/P1/P2 rollout priorities for any tabletop
  or board game. Use this skill when starting a new board game AI project, evaluating whether a
  game is feasible to train on available hardware, deciding how to integrate or build a headless
  simulator, or choosing between heuristics, human imitation learning, and zero self-play.
---

# Board Game AI Architect

Design the **infrastructure, feasibility envelope, and ONE committed Day-1 technical stack** for a tabletop or board game AI before writing training code. Produce a concrete, handoff-ready `ai-blueprint.json` (with an exact `selected_recipe_id`, `selected_recipe_section`, and `P0/P1/P2` staging) so `boardgame-ai-trainer` can execute without ambiguity.

Respond in the user's language while preserving canonical technical terms (e.g., `NNUE`, `KataGo`, `IS-MCTS`, `Playout Cap`, `CTDE`, `PPO`, `CFR`).

---

## 4-Layer Decision Priority Funnel (Always Apply in Order)

Never present an unranked menu of "A or B or C". Resolve competing options strictly in this priority order:

1. **Layer 1 — Hard Veto Rules (Non-Negotiable Constraints)**:
   - **No faithful headless engine** (`ui_only` or unverified rewrite) -> **Veto training (`BLOCKED`)** until M0 headless engine + parity gate exist.
   - **Bluffing / deception critical** (`bluffing_critical`) -> **Veto naive PIMC / MCTS**; lock to `CFR / DeepCFR / ReBeL`.
   - **Pure CPU (`T1_CPU_ONLY`) + Heavy/Massive game (`T4A`/`T4B`)** -> **Veto deep RL self-play**; lock to `Lookahead + GBDT/Tiny-MLP` (or scope down / provision GPU).
   - **Strict real-time turn timer (<100 ms) + 4–8P live meta** -> **Veto deep test-time tree search**; lock to pure policy forward pass (`PPO`).
2. **Layer 2 — Target Strength × Time Budget × Structural Match**:
   - `casual_bot` / `strong_club` OR `time_budget == hours` -> Pick the fastest high-ROI path (`Alpha-Beta + Heuristic`, `CMA-ES + Search`, or `Lookahead + GBDT`).
   - `expert_competitive` / `superhuman` on **2P compact games that are deterministic within a round** (`T1` tactical or `T2A` with `round_boundary_chance`) -> Prefer **Tiny L1/L2-Cache NNUE (`<30 KB`) + Alpha-Beta (LMR/RFP/FP)** over heavyweight MCTS/KataGo!
   - `expert_competitive` / `superhuman` on **2P large spatial/territory boards** -> Prefer **KataGo Paradigm**.
3. **Layer 3 — Data Leverage**:
   - Complex branching/hidden-info games (`T3B` / `T4A`) with hundreds+ verified replays -> Cold-start with **BC / 2-Level Proposer + KL-anchored low-variance RL** rather than pure Zero.
   - Simple/compact rules (`T0` / `T1` / `T2A`) -> **Pure search/self-play/distillation** beats human imitation even if replays exist.
4. **Layer 4 — Occam's Razor Default**:
   - When two paradigms both satisfy hardware and strength goals, **commit to the one with fewer moving parts for `P0 (Day 1)`**, and place heavier upgrades in `P1 (M3 diagnostic-triggered)` or `P2 (M4 inference finishers)`!

---

## Workflow

Execute these five phases in order. Do not skip hardware probing or engine fidelity assessment.

### Step 1: Collect the Game & Goal Profile

Gather (or infer from the user's codebase if one is open) the game's structural dimensions:

1. **Players & Payoff**: 1P PvE, 2P zero-sum, or 3–8P free-for-all / team / cooperative.
2. **Information Model**:
   - `perfect`: full board visibility (e.g., Chess, Go, Othello, Hex)
   - `mild_hidden`: public board + random bag/deck/draft (e.g., Azul, Splendor, Cascadia)
   - `heavy_hidden`: private hands/decks/hidden objectives with long-horizon planning (e.g., modern Eurogames, TCGs, deck-builders)
   - `bluffing_critical`: mixed strategies & deception are core to optimality (e.g., Poker, Liar's Dice, Coup)
   - `cooperative_hidden`: shared payoff requiring theory-of-mind conventions (e.g., Hanabi)
3. **Stochasticity & Round Boundary**: `deterministic`, `low`, `moderate`, or `high`; also note **`round_boundary_chance`** (true if each round is deterministic and randomness enters *only* at round refill/deal boundaries).
4. **Action Space & Branching**: `tiny` (<15), `small` (15–60), `medium` (60–250), `large` (250–1,000+ or multi-step prompts), or `combinatorial` (subset/card-combo explosion).
5. **Episode Horizon**: `short` (<40 decisions), `medium` (40–150), `long` (150–400), or `multi_phase_long` (400–1,000+ across distinct tactical & macro phases).
6. **Content Pool Size**: `none` (fixed abstract rules), `small` (<50 unique cards/tiles), `medium` (50–250), or `massive` (250–10,000+ interacting cards/effects).
7. **Spatial / Relational Topology**: `grid`, `graph`, `entity_set`, `tabular_resource`, or `hybrid`.
8. **Target Strength, Time Budget & Deployment**: `casual_bot` / `strong_club` / `expert_competitive` / `superhuman`; `hours` / `days` / `weeks`; `browser_wasm` / `cpu_local` / `gpu_server` / `research_offline`.

### Step 2: Probe the Local Training Environment

Run the bundled hardware probe rather than guessing hardware limits:

```bash
python3 ./scripts/probe_hardware.py --format markdown
```

Read [hardware-sizing.md](./references/hardware-sizing.md) to map the detected compute tier (`T1_CPU_ONLY`, `T2_CONSUMER_GPU_OR_MPS`, `T3_WORKSTATION_GPU`, `T4_MULTI_GPU_CLUSTER`) to realistic parameter caps, throughput targets, memory/disk limits, and OS-specific pitfalls.

If the user plans to rent cloud GPUs instead of training locally, record both local dev hardware and planned cloud tier explicitly.

### Step 3: Audit Engine Integration & Data Availability

1. Inspect what exists today: compiled headless engine, scripted headless engine (TS/Python), closed compiled game binary, rules-only specification, or UI-only client.
2. Consult [engine-integration.md](./references/engine-integration.md) to select an integration pattern:
   - **Prefer reusing an authoritative headless engine** or pairing an authoritative reference engine with a **byte-identical compiled fast engine** (Rust/C++).
   - **Never recommend UI/DOM/browser-plugin automation for online RL/MCTS sampling** — reserve UI bridges strictly for inference deployment and human replay collection.
   - **Never skip parity testing or mutation verification** on rewritten simulators.
3. Consult [data-and-boundaries.md](./references/data-and-boundaries.md) if human replays exist or if hidden information is present.

### Step 4: Run the Deterministic Recommender & Lock ONE Primary Stack

1. Read [selection-matrix.md](./references/selection-matrix.md) to confirm the default pick and switch-to triggers for the game's complexity tier (`T0`–`T4B`).
2. If the game has a non-trivial unique card/tile pool (`content_pool_size != none`) or dynamic card hands/drafts, also read [card-driven-architecture.md](./references/card-driven-architecture.md).
3. Run the deterministic stack recommender—it enforces the 4-layer funnel and outputs **ONE committed primary recipe**, exact `selected_recipe_section`, `P0/P1/P2` staging, ranked alternatives (`switch_if`), and explicitly rejected paths:

```bash
python3 ./scripts/recommend_stack.py \
  --name "<GameName>" \
  --players 2 \
  --info mild_hidden \
  --stochasticity low \
  --round-boundary-chance \
  --branching small \
  --horizon short \
  --content none \
  --topology grid \
  --target-strength superhuman \
  --time-budget days \
  --compute-tier T1_CPU_ONLY \
  --replays none \
  --engine none_rules_only \
  --deployment cpu_local \
  --format markdown
```

(Pass `--format json --out ai-blueprint.json` to emit the machine-readable handoff file.)

4. Review the recommender's `explicitly_rejected` list and verify why simpler or heavier alternatives were ruled out for this exact game + hardware + time budget.

### Step 5: Deliver the Feasibility & Architecture Blueprint

Present a concise Architecture Decision Report containing:
- **Feasibility Verdict**: `GO`, `GO_WITH_SCOPING`, or `BLOCKED`.
- **Committed Primary Stack (Priority #1)**: Exact `selected_recipe_id`, `archetype_reference` + `selected_recipe_section`, engine integration pattern, and `P0` Day-1 minimal loop (explicitly separated from `P1` M3 upgrades and `P2` M4 finishers).
- **Ranked Alternatives (#2/#3) & Rejected Traps**: Exact `switch_if` triggers and why tempting heavier/wrong paradigms were rejected.
- **Hardware & Budget Plan**: Detected tier, expected wall-clock duration, RAM/VRAM/disk budget.
- **Handoff Artifact**: Write `ai-blueprint.json` (when working inside a project workspace) and recommend invoking `boardgame-ai-trainer`.

## Validation Checklist

Before finalizing your blueprint, verify:
- [ ] `probe_hardware.py` was executed (or cloud tier explicitly confirmed by the user).
- [ ] **Exactly ONE** primary stack (`selected_recipe_id`) is committed for M2—no hedging `"A or B"` in the primary decision.
- [ ] `P0 (Day 1)` contains only the minimal viable loop; advanced optimizers/overlays are deferred to `P1` / `P2`.
- [ ] Engine integration has a concrete fidelity/parity verification gate (including mutation check & side-to-move symmetry invariant).
- [ ] Output `ai-blueprint.json` points directly to the exact `archetype_reference` and `selected_recipe_section` for `boardgame-ai-trainer`.
