#!/usr/bin/env python3
"""Deterministic, priority-ranked board game AI stack recommender and blueprint generator.

Enforces the 4-layer decision funnel (Hard Vetoes -> Target Strength x Time Budget ->
Data Leverage -> Occam's Razor) to commit to ONE unambiguous primary recipe
(`selected_recipe_id` + `selected_recipe_section`), concrete P0/P1/P2 rollout staging,
ranked alternatives with explicit `switch_if` triggers, and explicitly rejected traps.

Zero external dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Tuple


ROUTE_NAMES: Dict[str, str] = {
    "ROUTE_1_SEARCH_NNUE": "Route 1 — Search + Tiny Cache-Resident NNUE",
    "ROUTE_2_NEURAL_MCTS": "Route 2 — Neural-Guided MCTS / KataGo-Style Search",
    "ROUTE_3_ENTITY_PPO_RL": "Route 3 — High-Throughput Direct Policy RL (Entity PPO / CTDE / DMC)",
    "ROUTE_4_EQUILIBRIUM_BELIEF": "Route 4 — Game-Theoretic Equilibrium & Belief Learning (CFR / OBL)",
    "ROUTE_5_PRAGMATIC_FAST_TRACK": "Route 5 — Pragmatic Zero-GPU Fast Track (Lookahead + CMA-ES / GBDT)",
}

# Opinionated 5-route doctrine metadata keyed by selected_recipe_id.
# Every `worked_case_reference` MUST match a `## ` heading verbatim in BOTH
# `boardgame-ai-architect/references/case-studies.md` and
# `boardgame-ai-trainer/references/case-studies.md`.
RECIPE_DOCTRINE: Dict[str, Dict[str, str]] = {
    "T0-AB-BITBOARD": {
        "canonical_route": "ROUTE_1_SEARCH_NNUE",
        "opinionated_rationale": (
            "Bitboard Negamax Alpha-Beta evaluates 1M-50M nodes/sec on CPU and solves or masters small "
            "deterministic 2P games in minutes with zero training infrastructure."
        ),
        "pushback_against_common_mistake": (
            "Refuse neural RL or heavyweight MCTS here — writing a PPO or ResNet pipeline for a small "
            "2P perfect-info game adds 100x complexity for strictly worse tactical depth."
        ),
        "worked_case_reference": "Case 1: 2P Deterministic-Within-Round Tactical Euro (Route 1 — Search + Tiny NNUE)",
    },
    "T1-NNUE-AB": {
        "canonical_route": "ROUTE_1_SEARCH_NNUE",
        "opinionated_rationale": (
            "Deep 10-25 ply tactical forcing lines reward microsecond int16 leaf evaluation multiplied by "
            "selective Alpha-Beta pruning (LMR/RFP/FP + L3-fit TT) far more than slower GPU MCTS."
        ),
        "pushback_against_common_mistake": (
            "Refuse widening the NNUE purely on offline val_loss or swapping to pure PPO — on equal "
            "wall-clock time, small-fast-deep beats big-slow-shallow every time."
        ),
        "worked_case_reference": "Case 1: 2P Deterministic-Within-Round Tactical Euro (Route 1 — Search + Tiny NNUE)",
    },
    "T2A-NNUE-AB": {
        "canonical_route": "ROUTE_1_SEARCH_NNUE",
        "opinionated_rationale": (
            "On 2P deterministic-within-round tactical games (<=80 moves), a <30 KB L1/L2-cache-resident "
            "int16 NNUE inside Alpha-Beta reaches 10M+ nodes/sec on a laptop CPU and achieves superhuman "
            "play in ~1 week — beating heavyweight neural MCTS by an order of magnitude in wall-clock ROI."
        ),
        "pushback_against_common_mistake": (
            "Push back firmly against the 'Go Hammer' trap (ResNet + KataGo MCTS + RL). Heavy neural MCTS "
            "runs 1,000x fewer nodes/sec here and routinely stalls for months on compact tactical Euros."
        ),
        "worked_case_reference": "Case 1: 2P Deterministic-Within-Round Tactical Euro (Route 1 — Search + Tiny NNUE)",
    },
    "T2A-CPU-AZ": {
        "canonical_route": "ROUTE_2_NEURAL_MCTS",
        "opinionated_rationale": (
            "Once player count reaches 3-4P or branching exceeds Alpha-Beta's comfort zone on compact "
            "states (<=300 inputs), a compiled Rust normalization-free 4x256 MLP + exact eval memo + "
            "pre-deal boundary stopping makes pure-CPU AlphaZero viable and zero-server WASM deployable."
        ),
        "pushback_against_common_mistake": (
            "Refuse calling Python/PyTorch per MCTS leaf on CPU (10x dispatch overhead) and refuse rolling "
            "champions' pools (2x-3x Elo inflation); cap sample reuse to 2x-4x from Day 1."
        ),
        "worked_case_reference": "Case 2: 2-4P Compact Round-Based Euro on CPU/WASM (Route 2A — Compact AlphaZero)",
    },
    "T2A-GPU-AZ": {
        "canonical_route": "ROUTE_2_NEURAL_MCTS",
        "opinionated_rationale": (
            "With 3-4 players or wider public-board branching plus a consumer GPU, compact neural MCTS "
            "paired with KataGo's Playout Cap Randomization and training-only auxiliary heads delivers "
            "strong multi-seat play without handcrafted heuristics."
        ),
        "pushback_against_common_mistake": (
            "Refuse launching Day 1 with a 10M+ Transformer or using Gumbel search at >=1,000 sims "
            "(PUCT beats Gumbel at high budgets; keep Gumbel strictly for <=200-sim regimes)."
        ),
        "worked_case_reference": "Case 2: 2-4P Compact Round-Based Euro on CPU/WASM (Route 2A — Compact AlphaZero)",
    },
    "T1-KATAGO": {
        "canonical_route": "ROUTE_2_NEURAL_MCTS",
        "opinionated_rationale": (
            "Large-branching 2P spatial territory grids break Alpha-Beta and starve vanilla binary-outcome "
            "AlphaZero; KataGo's Global Pooling + Playout Cap + Ownership/Score heads converge 5x-20x faster."
        ),
        "pushback_against_common_mistake": (
            "Refuse vanilla binary-win/loss AlphaZero (wastes 5x-20x GPU compute) and refuse model-free "
            "PPO (collapses on spatial ladders and tactical territory reading)."
        ),
        "worked_case_reference": "Case 3: 2P Large Spatial Territory Board (Route 2B — Direct KataGo Paradigm)",
    },
    "T4A-ENTITY-DECOUPLED-RL": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "On 4P heavy economic Euros without replays, a lossless Atomic Entity Table + raw linear skip "
            "(zero handcrafted strategic features, 1-2L Attention) + One-Shot Factored Commands (whole-command "
            "single PPO clip) paired with Orthogonal 4-Role Decoupling — search-free batched PPO on pure "
            "terminal residuals & non-saturating/convex payoff (50k-250k+ games/hr), common-deal counterfactual "
            "policy-gradient refinement, root-only within-decision afterstate judge + legal-menu correction, and "
            "an incremental running-sum multi-style rollout net — multiplies both training throughput and CPU strength."
        ),
        "pushback_against_common_mistake": (
            "Push back against monolithic 8M multi-head nets, city-level GNN + 800-dim feature bloat, TD self-grading, "
            "pushing winning archetype plans (confusing effect with cause), CVaR/worst-quartile rollout selection, "
            "supervised rollout-argmax copying, saturating arctan utilities, and heavy-leaf 4-world CPU MCTS."
        ),
        "worked_case_reference": "Case 4: 4P Heavy Economic Euro — Zero Replays vs Verified Replays (Route 2 / Route 3)",
    },
    "T4A-PROPOSER-CRN-PPO": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "When verified human replays already exist on a huge-prompt Eurogame, a whole-game-split "
            "2-Level Action Proposer + Atomic Entity-Table / Same-Seed CRN-GRPO/PPO + decaying KL anchor "
            "bypasses weeks of blind exploration while scaling cleanly past the human ceiling."
        ),
        "pushback_against_common_mistake": (
            "Refuse unanchored RL from random weights when verified replays exist, refuse permanent heavy "
            "SL anchors that cap RL at human play, and refuse splitting main actions (neural) from nested sub-prompts (heuristics)."
        ),
        "worked_case_reference": "Case 4: 4P Heavy Economic Euro — Zero Replays vs Verified Replays (Route 2 / Route 3)",
    },
    "T4A-GRAPH-HYBRID-RL": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "Verified replays on a multi-entity economic/network Euro accelerate Stage-1 cold start on a "
            "lossless Atomic Entity-Table + raw linear skip Transformer with One-Shot Factored Commands, "
            "before breaking past the human ceiling via Orthogonal 4-Role Decoupling: high-throughput search-free "
            "PPO (whole-command clip, pure terminal residuals, non-saturating/convex payoff, 50/50 frozen league) "
            "-> common-deal counterfactual policy gradient -> root-only within-decision afterstate judge + "
            "legal-menu correction -> incremental running-sum multi-style rollout net at CPU/WASM inference."
        ),
        "pushback_against_common_mistake": (
            "Refuse monolithic 8M multi-head nets, city-level GNN + 800-dim feature bloat, slow search-locked "
            "ExIt with >50% human anchors or TD-blended values, archetype plan-pushing priors, CVaR/worst-quartile "
            "selection, chasing global absolute MAE over within-decision ordering, and heavy-leaf 4-world CPU MCTS."
        ),
        "worked_case_reference": "Case 4: 4P Heavy Economic Euro — Zero Replays vs Verified Replays (Route 2 / Route 3)",
    },
    "T2B-MASKABLE-PPO": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "Heavy dice and hidden-goal variance in 3-4P Euros makes deep deterministic trees noisy and "
            "slow; vectorized GIL-free Maskable PPO with a 20-30% historical opponent pool and optional "
            "CTDE critic handles stochasticity directly at high throughput."
        ),
        "pushback_against_common_mistake": (
            "Refuse forcing deep Alpha-Beta or high-sim deterministic MCTS through high-variance dice "
            "rolls and hidden multiplayer objectives."
        ),
        "worked_case_reference": "Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)",
    },
    "T3B-DMC": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "When legal moves are dynamic combinatorial card subsets without human replays, scoring "
            "Q(state, candidate_action) with pure Monte-Carlo returns (DMC) eliminates fixed-head "
            "explosion and tree-search bottlenecks with minimal code complexity."
        ),
        "pushback_against_common_mistake": (
            "Refuse fixed-output-head AlphaZero MCTS over combinatorial card plays — the branching factor "
            "and dynamic subset space starve tree expansion."
        ),
        "worked_case_reference": "Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)",
    },
    "T3B-SL-ORACLE-PPO": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "Thousands of verified high-rank card replays immediately bootstrap tile/card efficiency via "
            "whole-game-split SL, while a training-only CTDE/Oracle critic + KL-anchored PPO refines "
            "endgame rank payoff without catastrophic forgetting."
        ),
        "pushback_against_common_mistake": (
            "Refuse throwing away thousands of verified replays to grind pure zero self-play from scratch, "
            "and refuse step-level random train/val splits that leak game identity."
        ),
        "worked_case_reference": "Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)",
    },
    "T4B-SEG-PPO-CTDE": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "400-1,000 step multi-phase runs with 250-10,000+ cards make per-step MCTS impossible; "
            "Entity-Set Transformer + Dynamic Candidate Scoring + Async Segmented PPO (64-step segments) + "
            "Dual-Chain GAE + CTDE is the only scalable direct-RL backbone."
        ),
        "pushback_against_common_mistake": (
            "Refuse unsegmented full-episode async PPO (staleness silently deletes early-game acts!) and "
            "refuse imperative per-card if/else spaghetti instead of an authoritative host or Card IR."
        ),
        "worked_case_reference": "Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)",
    },
    "T4B-CALIBRATED-META-PPO": {
        "canonical_route": "ROUTE_3_ENTITY_PPO_RL",
        "opinionated_rationale": (
            "4-8P real-time lobbies with strict turn clocks require pure-policy forward passes (<50 ms), "
            "and training against Reality-Calibrated Opponent Libraries prevents insular self-play metas "
            "that crumble against real ladder builds."
        ),
        "pushback_against_common_mistake": (
            "Refuse pure insular self-play on 8P live-meta auto-battlers and veto deep MCTS under "
            "real-time turn timers (<100 ms)."
        ),
        "worked_case_reference": "Case 5: High-Stochasticity & Massive-Content Card/Lobby Games (Route 3 — Entity PPO + CTDE)",
    },
    "T3A-CFR-EQUILIBRIUM": {
        "canonical_route": "ROUTE_4_EQUILIBRIUM_BELIEF",
        "opinionated_rationale": (
            "When deception and mixed strategies are core, regret minimization over information sets "
            "(MCCFR -> DeepCFR -> ReBeL) directly drives exploitability down toward Nash equilibrium."
        ),
        "pushback_against_common_mistake": (
            "HARD VETO on naive determinized MCTS / PIMC — Strategy Fusion and Non-Locality make PIMC "
            "trivially exploitable in bluffing games regardless of simulation count."
        ),
        "worked_case_reference": "Case 6: Bluffing-Critical & Cooperative Hidden-Info Games (Route 4 — Equilibrium & Belief)",
    },
    "T3A-COOP-OBL": {
        "canonical_route": "ROUTE_4_EQUILIBRIUM_BELIEF",
        "opinionated_rationale": (
            "In pure cooperative hidden-info games, Off-Belief Learning / Other-Play breaks arbitrary "
            "symmetry conventions so the agent actually coordinates with humans and unseen partners."
        ),
        "pushback_against_common_mistake": (
            "HARD VETO on naive self-play PPO / AlphaZero — it invents brittle secret conventions that "
            "score high in self-play and collapse to near-zero in zero-shot cross-play."
        ),
        "worked_case_reference": "Case 6: Bluffing-Critical & Cooperative Hidden-Info Games (Route 4 — Equilibrium & Belief)",
    },
    "T1-GRID-MCTS-CMAES": {
        "canonical_route": "ROUTE_5_PRAGMATIC_FAST_TRACK",
        "opinionated_rationale": (
            "Without a GPU (or on an hours budget), a compiled grid engine + 10-30 connectivity/territory "
            "features + CMA-ES ships a credible opponent immediately without stalling on CPU CNN FLOPs."
        ),
        "pushback_against_common_mistake": (
            "Refuse CPU-only deep CNN/KataGo self-play — either ship this pragmatic baseline now or "
            "provision a T2+ GPU before starting KataGo."
        ),
        "worked_case_reference": "Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)",
    },
    "T2A-SEARCH-CMAES": {
        "canonical_route": "ROUTE_5_PRAGMATIC_FAST_TRACK",
        "opinionated_rationale": (
            "When target strength is casual/strong-club or time budget is measured in hours, 10-30 clean "
            "domain features tuned via paired CMA-ES inside a fast compiled search ships in 2-8 hours "
            "at 10x lower engineering risk than neural training."
        ),
        "pushback_against_common_mistake": (
            "Refuse spinning up neural self-play or GPU RL pipelines for a casual bot or same-day deadline."
        ),
        "worked_case_reference": "Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)",
    },
    "T2B-CPU-LOOKAHEAD-GBDT": {
        "canonical_route": "ROUTE_5_PRAGMATIC_FAST_TRACK",
        "opinionated_rationale": (
            "On CPU-only high-stochasticity multiplayer games, shallow 1-2 turn sampled-world lookahead "
            "paired with CMA-ES or an offline GBDT value fit trains in minutes and respects real compute limits."
        ),
        "pushback_against_common_mistake": (
            "Refuse deep deterministic trees over heavy dice variance and refuse CPU-only deep PPO."
        ),
        "worked_case_reference": "Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)",
    },
    "T4A-CPU-LOOKAHEAD-GBDT": {
        "canonical_route": "ROUTE_5_PRAGMATIC_FAST_TRACK",
        "opinionated_rationale": (
            "For heavy 100-300 card Eurogames on CPU-only or zero-server browser WASM, bounded 2-turn/"
            "continuation lookahead + 1-ply opponent forecast + offline GBDT residual value & tiny 48-unit "
            "MLP ranker ships a strong browser bot in days with zero inference servers."
        ),
        "pushback_against_common_mistake": (
            "HARD VETO on CPU-only deep RL / neural self-play for heavy T4A Eurogames — it will never "
            "converge on a laptop, whereas offline GBDT + Rust/WASM lookahead ships reliably in days."
        ),
        "worked_case_reference": "Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)",
    },
    "T4B-SCOPED-LOOKAHEAD": {
        "canonical_route": "ROUTE_5_PRAGMATIC_FAST_TRACK",
        "opinionated_rationale": (
            "Full-content T4B deep RL needs 1B+ decisions and a T3/T4 GPU; on CPU-only, lock down the "
            "Declarative Card IR + scenario suite + curated mini-pool heuristic/lookahead bot first."
        ),
        "pushback_against_common_mistake": (
            "HARD VETO on full-pool deep RL on CPU-only hardware — narrow scope and verify engine parity "
            "until T3+ GPU compute is provisioned."
        ),
        "worked_case_reference": "Case 7: Zero-GPU / Hours-Budget / Browser WASM Fast Track (Route 5 — Lookahead + CMA-ES / GBDT)",
    },
}


def classify_complexity(game: Dict[str, Any]) -> str:
    players = int(game["player_count"])
    info = game["information_model"]
    stoch = game["stochasticity"]
    branch = game["branching_factor"]
    horizon = game["episode_length"]
    content = game["content_pool_size"]

    # Layer 1 structural classifications
    if info in ("bluffing_critical", "cooperative_hidden"):
        return "T3A"

    if content == "massive" or (horizon == "multi_phase_long" and content in ("medium", "massive")):
        return "T4B"

    if branch == "combinatorial" and info in ("heavy_hidden", "mild_hidden") and content in ("none", "small"):
        return "T3B"

    if players == 2 and info == "perfect" and stoch == "deterministic" and content == "none":
        if branch in ("tiny", "small") and horizon in ("short", "medium"):
            return "T0"
        return "T1"

    if (
        content == "medium"
        or horizon in ("long", "multi_phase_long")
        or (branch in ("large", "combinatorial") and info in ("mild_hidden", "heavy_hidden"))
    ):
        return "T4A"

    if stoch == "high" or (players >= 3 and info == "heavy_hidden"):
        return "T2B"
    return "T2A"


def select_engine_pattern(
    existing_engine: str,
    complexity_tier: str,
    content_pool_size: str,
    deployment_target: str,
) -> Tuple[str, List[str]]:
    warnings: List[str] = []

    if existing_engine == "ui_only":
        warnings.append(
            "HARD VETO: UI-only / browser-plugin automation cannot drive RL or tree-search training. "
            "Build a verified headless rules engine first (M0); reserve UI bridges strictly for "
            "live inference deployment and human replay collection."
        )
        if content_pool_size == "massive":
            return (
                "Pattern D: Declarative Orthogonal IR + Compiled Rust/C++ Kernel "
                "(mandatory scenario & live-replay parity gates + mutation check)",
                warnings,
            )
        return (
            "Pattern D: Clean Headless Compiled Engine (Rust/C++) validated against "
            "committed conformance vectors and mutation-tested parity checks",
            warnings,
        )

    if existing_engine == "compiled_game_binary":
        return (
            "Pattern C: Presentation-Stripped Authoritative Host "
            "(load official rules assembly headlessly with binary IPC; avoid unverified rewrites)",
            warnings,
        )

    if existing_engine == "headless_compiled":
        return (
            "Pattern A: Authoritative Headless Compiled Reuse "
            "(thin GIL-free PyO3/nanobind batch API, or embedded compiled forward pass for <1M-param nets)",
            warnings,
        )

    if existing_engine == "headless_script":
        if complexity_tier in ("T1", "T2A", "T4A", "T4B") or deployment_target == "browser_wasm":
            return (
                "Pattern A -> B: Use Authoritative Script Engine as frozen oracle for rulebook & conformance vectors, "
                "and port hot loop to Byte-Identical Rust/C++ Core (differential fuzzer + mutation test; WASM SIMD for browser)",
                warnings,
            )
        return (
            "Pattern A: Authoritative Headless Script Reuse "
            "(batched persistent stdio/JSONL worker with auto-reset; port to Rust only if CPU profiling proves bottleneck)",
            warnings,
        )

    # none_rules_only
    if content_pool_size == "massive":
        warnings.append(
            "Massive card pools (>250 interacting cards) should never hardcode imperative control flow per card. "
            "Define a declarative orthogonal Card IR compiled to binary and verified by automated scenario suites."
        )
        return (
            "Pattern D: Declarative Orthogonal IR + Pure-Rust/C++ Kernel + Scenario Regression Gate",
            warnings,
        )
    if complexity_tier in ("T0", "T2A"):
        return (
            "Pattern D: Compact Compiled Headless Engine (Rust/C++) with deterministic RNG, committed conformance vectors, "
            "and side-to-move symmetry tests",
            warnings,
        )
    return (
        "Pattern B: Fast Reference Engine (TS/Python) for rulebook verification -> "
        "Byte-Identical Compiled Rust/C++ Core for training throughput",
        warnings,
    )


def recommend(profile: Dict[str, Any]) -> Dict[str, Any]:
    game = profile["game_profile"]
    hw = profile["hardware_profile"]
    data = profile["data_profile"]

    tier = classify_complexity(game)
    compute = hw["compute_tier"]
    replays = data["human_replays"]
    players = int(game["player_count"])
    topology = game["topology"]
    branch = game["branching_factor"]
    info = game["information_model"]
    target_strength = game.get("target_strength", "expert_competitive")
    time_budget = game.get("time_budget", "days")
    deployment = game.get("deployment_target", "cpu_local")
    round_boundary = bool(game.get("round_boundary_chance", False))
    has_live_stats = bool(data.get("has_live_opponent_stats", False))

    engine_pattern, warnings = select_engine_pattern(
        data["existing_engine"], tier, game["content_pool_size"], deployment
    )

    if replays != "none" and not data.get("replay_quality_verified", False):
        warnings.append(
            "Human replays have not passed authoritative re-simulation yet. Filter undo events, "
            "reject aborted games from terminal value targets, and split strictly by whole-game / seed-group."
        )

    if players >= 3:
        warnings.append(
            f"{players}-player games have high outcome variance (~0.44 win-share std in 4P). "
            "Use multi-seat value vectors (never 2P sign-flip), include a mild relative score-margin term, "
            "and size paired seat-rotated matches with eval_power.py."
        )

    if info in ("heavy_hidden", "bluffing_critical", "cooperative_hidden"):
        warnings.append(
            "Enforce strict policy information boundary with an automated zero-privileged-input invariance test. "
            "Optional hidden state may feed a training-only CTDE critic, never exported to inference."
        )

    # Committed single-winner decision fields
    recipe_id = ""
    archetype_ref = ""
    recipe_section = ""
    primary = ""
    ceiling = ""
    cold_start = ""
    model_family = ""
    search_strategy = ""
    param_budget = ""
    p0: List[str] = []
    p1: List[str] = []
    p2: List[str] = []
    alternatives: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []

    is_fast_goal = target_strength in ("casual_bot", "strong_club") or time_budget == "hours"

    # ---------------- T0 ----------------
    if tier == "T0":
        recipe_id = "T0-AB-BITBOARD"
        archetype_ref = "references/archetypes/classic-search-and-nnue.md"
        recipe_section = "2. Core Engineering Recipe: Alpha-Beta + NNUE"
        primary = "Bitboard + Iterative-Deepening Alpha-Beta + L3-Fit Transposition Table + Compact Heuristic"
        ceiling = "Exact Endgame Solver / Retrograde Tablebase"
        cold_start = "Pure search & handcrafted heuristic (zero training needed)"
        model_family = "Compact linear heuristic (0 neural params)"
        search_strategy = "Iterative-deepening Negamax Alpha-Beta + Zobrist TT (sized to L3 cache) + Quiescence"
        param_budget = "0 params"
        p0 = [
            "64/128-bit bitboard engine with make/unmake move and O(1) Zobrist hashing",
            "Iterative-deepening Negamax Alpha-Beta + L3-fit Transposition Table + move ordering",
            "Paired opening-book SPRT harness (eval_power.py sprt) + null seat-advantage check",
        ]
        p1 = [
            "Add Quiescence search (if tactical captures exist) and LMR/RFP/FP one tweak at a time via SPRT",
            "Auto-tune heuristic weights with CMA-ES if manual tuning stalls",
        ]
        p2 = [
            "Exact endgame solver / retrograde tablebase for near-terminal states",
        ]
        alternatives = [
            {
                "rank": 2,
                "methodology": "Lightweight AlphaZero (small ResNet + PUCT MCTS)",
                "switch_if": "You explicitly want a zero-domain-knowledge neural demo and have a GPU for 1-4 hours.",
            }
        ]
        rejected = [
            {"methodology": "PPO / Large Transformer", "why": "Bitboard search evaluates 1M-50M nodes/sec on CPU; deep RL is orders of magnitude slower and weaker here."},
        ]

    # ---------------- T1 ----------------
    elif tier == "T1":
        if topology == "grid" and branch in ("medium", "large", "combinatorial"):
            if compute == "T1_CPU_ONLY" or is_fast_goal:
                recipe_id = "T1-GRID-MCTS-CMAES"
                archetype_ref = "references/archetypes/light-euro-fast-track.md"
                recipe_section = "2. Track 1: Expectimax / Determinized MCTS + CMA-ES (Zero GPU)"
                primary = "Compiled MCTS / Alpha-Beta + CMA-ES Heuristic Weight Optimization"
                ceiling = "KataGo Paradigm (requires upgrading to T2+ GPU)"
                cold_start = "Domain pattern/connectivity heuristic tuned via CMA-ES on CPU"
                model_family = "Compact parameterized heuristic (<50 weights)"
                search_strategy = "Compiled UCT/RAVE MCTS (or Alpha-Beta on smaller boards)"
                param_budget = "<50 heuristic weights"
                p0 = [
                    "Fast Rust/C++ grid engine with cycle/superko check and zero-allocation playouts",
                    "10-30 interpretable connectivity/territory features + compiled MCTS",
                    "Paired seat-swapped CMA-ES optimization loop",
                ]
                p1 = [
                    "Provision a T2+ GPU and migrate directly to the KataGo Paradigm (T1-KATAGO)",
                ]
                p2 = [
                    "WASM or native SIMD binary with Theil-Sen latency budgeting",
                ]
                alternatives = [
                    {
                        "rank": 2,
                        "methodology": "KataGo Paradigm (ResNet + Global Pooling + Playout Cap + Aux Heads)",
                        "switch_if": "You provision at least a single consumer GPU (T2+) and want superhuman play.",
                    }
                ]
                rejected = [
                    {"methodology": "CPU-only deep CNN self-play", "why": "Large spatial ResNets are bottlenecked by CPU convolution FLOPs; rent a GPU for KataGo instead."},
                ]
                warnings.append("Large-branching spatial perfect-info games strongly favor KataGo once a T2+ GPU is available.")
            else:
                recipe_id = "T1-KATAGO"
                archetype_ref = "references/archetypes/katago-and-alphazero.md"
                recipe_section = "2. Direct KataGo-Class Architecture & Loop (Spatial 2P Games)"
                primary = "KataGo Paradigm (Spatial ResNet + Global Pooling + Playout Cap Randomization + Auxiliary Ownership/Score Heads)"
                ceiling = "Distributed KataGo (b18c384+ Nested-Bottleneck) + Multi-Stage LR Step-Down"
                cold_start = "Pure Zero self-play with Playout Cap + auxiliary ownership & score heads"
                model_family = "Spatial ResNet + Global Pooling (b6c96 on T2; b18c384+ on T3-T4)"
                search_strategy = "PUCT MCTS with Playout Cap Randomization (25% full / 75% fast value-only) & Forced Playouts"
                param_budget = "1M-3M (T2) / 10M-40M (T3-T4)"
                p0 = [
                    "Compiled Rust/C++ engine + batched GPU inference server + side-to-move symmetry test",
                    "ResNet + Global Pooling with Policy + WDL Value + Ownership + Score-Margin heads",
                    "Playout Cap Randomization + sample-reuse ratio 2x-4x + Fixed Calibrated Anchors (no promotion gate)",
                ]
                p1 = [
                    "Add Forced Playouts & Policy Target Pruning once M2 beats heuristics cleanly",
                    "Apply staged LR step-down (lr/10 -> lr/100) and widen ResNet only after Value-Headroom Diagnostic",
                ]
                p2 = [
                    "Same-architecture ensemble distillation or high-sim production latency budgeting via Theil-Sen",
                ]
                alternatives = [
                    {
                        "rank": 2,
                        "methodology": "Gumbel AlphaZero (Gumbel-Top-k + Sequential Halving)",
                        "switch_if": "Self-play simulation budget is severely capped at <=200 sims/move (keep root candidates m small, e.g., 4-16).",
                    }
                ]
                rejected = [
                    {"methodology": "Vanilla AlphaZero (binary win/loss only, no Playout Cap)", "why": "5x-20x lower sample efficiency than KataGo on identical compute."},
                    {"methodology": "Model-free PPO", "why": "Collapses on deep spatial/tactical reading without tree search."},
                ]
        else:
            recipe_id = "T1-NNUE-AB"
            archetype_ref = "references/archetypes/classic-search-and-nnue.md"
            recipe_section = "2. Core Engineering Recipe: Alpha-Beta + NNUE"
            primary = "Alpha-Beta Pruning (LMR/RFP/FP + L3-Fit TT) + Incrementally Updatable Quantized NNUE (int16)"
            ceiling = "Multi-Generation Deep-Search Bootstrapped Large NNUE + Syzygy/Endgame Tablebases"
            cold_start = "Heuristic Alpha-Beta self-play -> 50% search-eval + 50% terminal-outcome NNUE distillation"
            model_family = "Sparse-feature incrementally updatable NNUE (int16 SIMD, <1-15M sparse weights)"
            search_strategy = "Iterative-deepening Negamax Alpha-Beta + Quiescence + LMR + RFP/FP + L3-cache-sized TT"
            param_budget = "0.5M-15M sparse NNUE weights (microsecond CPU eval)"
            p0 = [
                "Bitboard make/unmake engine + side-to-move leaf encoding symmetry test (zero root-locked bug)",
                "Alpha-Beta + L3-fit Transposition Table + Quiescence + MVV-LVA/killer/history move ordering",
                "Small int16 quantized NNUE distilled on 50% search eval + 50% true outcome (diverse replay pool, Wilson CI / SPRT)",
            ]
            p1 = [
                "Add LMR (exempting forcing tactical moves) + RFP/FP, validating each via equal-time SPRT",
                "Iterative teacher->student self-play generations while keeping older diverse games in pool & auditing best_epoch/weight_decay",
            ]
            p2 = [
                "SIMD AVX2/NEON/WASM zero-input skipping optimization + endgame tablebase/proof overlay",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "KataGo / Gumbel AlphaZero",
                    "switch_if": "You have a multi-GPU cluster and prefer zero domain-engineered search/quiescence rules.",
                }
            ]
            rejected = [
                {"methodology": "Pure PPO / Flat heavy MLP in MCTS", "why": "Cannot match 10-25 ply tactical reading depth of microsecond NNUE Alpha-Beta on equal wall-clock time."},
            ]

    # ---------------- T2A ----------------
    elif tier == "T2A":
        if is_fast_goal:
            recipe_id = "T2A-SEARCH-CMAES"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "2. Track 1: Expectimax / Determinized MCTS + CMA-ES (Zero GPU)"
            primary = "Compiled Expectimax / Determinized MCTS + CMA-ES Auto-Tuned Heuristic (Fastest High-ROI)"
            ceiling = "Tiny Quantized NNUE + Alpha-Beta (2P) or Compact AlphaZero (if later upgrading to superhuman)"
            cold_start = "10-30 interpretable domain heuristic features tuned via paired CMA-ES on CPU (2-8 hours)"
            model_family = "Linear/nonlinear parameterized heuristic (<50 params)"
            search_strategy = "Within-round Alpha-Beta/Expectimax + sampled across-round draws (or Determinized MCTS)"
            param_budget = "<50 weights"
            p0 = [
                "Fast Rust/C++ engine (>10k games/sec random playout) + conformance vectors",
                "10-30 clean scoring/tempo/penalty features + within-round Alpha-Beta or Expectimax",
                "Paired duplicate-deal CMA-ES optimization + Wilson CI evaluation",
            ]
            p1 = [
                "Upgrade to Tiny NNUE + Alpha-Beta (2P) or Compact AlphaZero if target strength increases to superhuman",
            ]
            p2 = [
                "WASM compilation + Theil-Sen latency budget tuning",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Tiny Quantized NNUE (<30 KB) + Alpha-Beta (LMR/RFP/FP)",
                    "switch_if": "Target strength upgrades to expert/superhuman and game is 2P with <=80 branching.",
                },
                {
                    "rank": 3,
                    "methodology": "Compact AlphaZero (CPU-only or 1 GPU)",
                    "switch_if": "You want zero handcrafted heuristics or the game is 3-4 players.",
                },
            ]
            rejected = [
                {"methodology": "Heavy KataGo ResNet / Deep RL", "why": "Massive overkill for a fast hours-budget or casual/club target."},
            ]
        elif players == 2 and (round_boundary or branch in ("tiny", "small")):
            recipe_id = "T2A-NNUE-AB"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "2B. Track 1B: Tiny L1/L2-Cache Quantized NNUE + Alpha-Beta (Default #1 for 2P Tactical T2A)"
            primary = (
                "Tiny Quantized NNUE (3-layer ~10K-20K params, int16 < 30 KB L1/L2-resident) + "
                "Alpha-Beta (LMR/RFP/FP + L3-Fit ~4 MB TT) + Pre-Deal Round-Boundary Stopping"
            )
            ceiling = "Multi-Generation Diverse-Pool NNUE Distillation + Exact Endgame Proof + Two-Pass Past-Boundary Refinement"
            cold_start = "Heuristic Alpha-Beta self-play -> train batch of student NNUEs on 50% search eval + 50% true terminal outcome"
            model_family = "Shallow 3-layer quantized NNUE (e.g., ~192 -> 64 -> 32 -> 1, ~15K params, int16 < 30 KB)"
            search_strategy = "Iterative-deepening Negamax Alpha-Beta (side-to-move encoded!) + LMR/RFP/FP + L3-fit 4 MB TT"
            param_budget = "10K-30K params (<60 KB int16; keep small-fast-deep under equal wall-clock time!)"
            p0 = [
                "Compiled Rust/C++ engine with precomputed deterministic round-end scoring features + side-to-move leaf encoding symmetry test",
                "Alpha-Beta + L3-cache-fit Transposition Table (~4 MB, benchmarked vs 32 MB) + pre-deal round-boundary eval",
                "Tiny int16 NNUE (~15K params) trained on 50% search eval + 50% true outcome (keep diverse older games in replay pool!)",
                "Paired mirrored evaluation (600+ games) with Wilson 95% CI & equal-wall-clock time matching",
            ]
            p1 = [
                "Add LMR (exempting forcing scoring moves) + RFP + FP one by one via equal-time SPRT (+300+ Elo typical)",
                "Audit training logs as pool scales: check best_epoch vs max_epochs, val_loss_slope, and relax legacy weight_decay when samples/param > 100",
                "Build a simple move-by-move win-rate trace GUI to catch perspective/sawtooth ghost bugs",
            ]
            p2 = [
                "Conservative Exact Endgame Proof overlay (zero-leakage BELOW_LOSS/ABOVE_WIN scoring) & Two-Pass Past-Boundary Refinement",
                "WASM SIMD zero-input skipping + Theil-Sen latency budgeting",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Compact AlphaZero (Compiled Rust Forward Pass + Normalization-Free 4x256 MLP)",
                    "switch_if": "Branching factor grows >100, game extends to 3-4 players, or Alpha-Beta move ordering struggles.",
                },
                {
                    "rank": 3,
                    "methodology": "Expectimax / Determinized MCTS + CMA-ES",
                    "switch_if": "You only have a few hours and want a fast strong-club baseline without training neural weights.",
                },
            ]
            rejected = [
                {"methodology": "Heavyweight KataGo ResNet + MCTS + RL", "why": "Orders of magnitude slower per node on compact T2A states; often stalls for months where 10M-node/s NNUE hits superhuman in 1 week on CPU."},
                {"methodology": "Widening NNUE blindly (64x32 -> 128x32)", "why": "Improves offline val_loss but incurs a 20-45% equal-time speed tax that loses search depth and Elo."},
                {"methodology": "Pure elite-only replay pruning", "why": "Forgets how to punish off-beat openings and blunders; retaining diverse historical shards wins consistently."},
            ]
        elif compute == "T1_CPU_ONLY":
            recipe_id = "T2A-CPU-AZ"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "3. Track 2A & 2B: Compact AlphaZero (CPU-Only or Single GPU)"
            primary = (
                "CPU-Only Compact AlphaZero (Compiled Rust/C++ Search + Forward Pass + "
                "Normalization-Free 4x256 MLP + PyTorch CPU Batch SGD + Per-Game Eval Memo)"
            )
            ceiling = "Compact AlphaZero + Training-Only Aux Heads + Step-Down LR + Conservative Exact Endgame Proof + Two-Pass Past-Boundary Refinement"
            cold_start = "Pure Zero self-play on compiled Rust engine (strictly cap sample-reuse ratio to 2x-4x via eval_power.py reuse-ratio)"
            model_family = "Normalization-free Residual MLP (4x256, ~500K-700K params, exported with .parity sidecar)"
            search_strategy = "Pre-Deal Boundary PUCT MCTS + Stateless Tree Layout + Exact Dictionary-Coded Eval Memo"
            param_budget = "400K-700K params (compiled Rust/WASM zero-skip GEMV)"
            p0 = [
                "Dual-engine parity (or compiled Rust engine with committed conformance vectors) + pre_deal_view() boundary eval",
                "Normalization-free 4x256 MLP + compiled Rust forward pass + PyTorch CPU batched SGD + .parity load check",
                "Healthy sample-reuse ratio (2x-4x) + per-round fresh MSE checked vs trivial linear score-difference baseline + Fixed Calibrated Anchors",
            ]
            p1 = [
                "Add Exact Per-Game Eval Memo (55-60% call elimination) & column-major zero-input skipping (+35-49% bit-identical speedup)",
                "Attach Training-Only Auxiliary Heads (final score margin + final board occupancy, stripped on export)",
                "Add Playout Cap Randomization and staged SGD LR step-downs (lr/10 -> lr/100 -> lr/200)",
            ]
            p2 = [
                "Conservative Exact Endgame Proof overlay + Two-Pass Past-Boundary Refinement (validated via noise-corrected value panel)",
                "Dedicated lazy WASM Worker + Theil-Sen latency budgeting",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Tiny Quantized NNUE (<30 KB) + Alpha-Beta (LMR/RFP/FP)",
                    "switch_if": "Game is 2P deterministic-within-round with <=80 branching and you want 10M+ nodes/sec pure CPU speed.",
                },
                {
                    "rank": 3,
                    "methodology": "Expectimax / MCTS + CMA-ES",
                    "switch_if": "Time budget drops to <1 day.",
                },
            ]
            rejected = [
                {"methodology": "Calling PyTorch per MCTS leaf on CPU", "why": "Python/PyTorch dispatch overhead swamps <1M-param forward passes by 10x+."},
                {"methodology": "Rolling Champions' Pool Elo yardstick", "why": "Selection bias ratchets Elo upward 2x-3x; use Fixed Calibrated Anchors instead."},
            ]
        else:
            recipe_id = "T2A-GPU-AZ"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "3. Track 2A & 2B: Compact AlphaZero (CPU-Only or Single GPU)"
            primary = (
                "Compact GPU AlphaZero (Rust Engine + Batched Inference + Normalization-Free MLP + "
                "Playout Cap Randomization + Training-Only Auxiliary Heads)"
            )
            ceiling = "Compact AlphaZero / Entity Net + Step-Down LR + Conservative Endgame Proof + Two-Pass Past-Boundary Refinement"
            cold_start = "Pure Zero self-play on fast Rust/C++ engine (sample-reuse ratio 2x-4x, no promotion gate)"
            model_family = "Normalization-free Residual MLP (4x256, ~600K params) or compact Entity Net (<1M params)"
            search_strategy = "Pre-Deal Boundary PUCT MCTS (or Gumbel ONLY if self-play sims <=200 with small m) + Eval Memo"
            param_budget = "0.3M-1.5M params"
            p0 = [
                "Fast Rust/C++ engine + batched GPU inference (or compiled Rust forward for <=600K MLP) + side-to-move symmetry test",
                "Playout Cap Randomization (25% full / 75% fast value-only) + sample-reuse ratio 2x-4x + Fixed Calibrated Anchors",
                "Multi-seat value vector + score-margin term (if 3-4P) or pre_deal_view() boundary loss (if round-based)",
            ]
            p1 = [
                "Add Training-Only Auxiliary Heads + Exact Per-Game Eval Memo + Staged LR Step-Downs",
                "Run Noise-Corrected Value Panel (`eval_power.py value-panel`) before considering Entity Transformer upgrade",
            ]
            p2 = [
                "Conservative Exact Endgame Proof + Two-Pass Past-Boundary Refinement + WASM SIMD export",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Tiny Quantized NNUE (<30 KB) + Alpha-Beta (LMR/RFP/FP)",
                    "switch_if": "Game is 2P deterministic-within-round with <=80 branching and you want ultra-fast pure-CPU inference.",
                },
                {
                    "rank": 3,
                    "methodology": "Gumbel AlphaZero (m=4-16)",
                    "switch_if": "Self-play simulation budget must stay <=200 sims/move.",
                },
            ]
            rejected = [
                {"methodology": "Gumbel search at >=1,000 simulations", "why": "PUCT outperforms Gumbel by ~50+ Elo once budgets reach 1,000+ sims."},
                {"methodology": "Large 10M+ Transformer on Day 1", "why": "Slows self-play 5x-10x on compact states with no proven ceiling gain."},
            ]

    # ---------------- T2B ----------------
    elif tier == "T2B":
        if compute == "T1_CPU_ONLY" or is_fast_goal:
            recipe_id = "T2B-CPU-LOOKAHEAD-GBDT"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "2. Track 1: Expectimax / Determinized MCTS + CMA-ES (Zero GPU)"
            primary = "Shallow 1-2 Turn Sampled-World Lookahead + CMA-ES / Offline GBDT Value Estimator"
            ceiling = "Maskable PPO + CTDE Critic (requires T2+ GPU)"
            cold_start = "Heuristic rollouts -> offline GBDT residual value fit (or CMA-ES weight tuning)"
            model_family = "GBDT (<=500 trees, max_depth=4) or tuned linear heuristic"
            search_strategy = "Shallow 1-2 turn sampled-world lookahead (high dice/draw variance makes deep search noisy)"
            param_budget = "<50K params"
            p0 = [
                "Compiled Rust/C++ engine with seeded RNG & viewer-safe public_view",
                "Shallow 1-2 turn sampled-world lookahead + 15-30 interpretable score/blocking features",
                "Paired seat-rotated CMA-ES or offline GBDT value fit",
            ]
            p1 = ["Provision a T2 GPU and switch to Vectorized Maskable PPO (T2B-MASKABLE-PPO)"]
            p2 = ["WASM/CPU deployment with latency cap"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Maskable PPO in Vectorized Environment",
                    "switch_if": "A consumer GPU (T2+) is available and target strength is expert/superhuman.",
                }
            ]
            rejected = [
                {"methodology": "Deep Alpha-Beta / deep MCTS", "why": "Heavy dice and hidden-goal variance swamps deep deterministic trees."},
            ]
        else:
            recipe_id = "T2B-MASKABLE-PPO"
            archetype_ref = "references/archetypes/light-euro-fast-track.md"
            recipe_section = "5. Track 3: Maskable PPO (High-Stochasticity / Multiplayer T2B)"
            primary = "Vectorized Maskable PPO + Historical Opponent Pool + Multi-Seat Score-Margin Utility"
            ceiling = "CTDE Privileged-Critic PPO + Selective Shallow IS-MCTS"
            cold_start = "Pure RL self-play in 64-512 concurrent GIL-free batched envs (or brief BC warm-start if verified replays exist)"
            model_family = "Residual MLP (256-512 wide) or compact Entity Net (0.5M-2M params)"
            search_strategy = "Direct greedy policy forward (optional shallow IS-MCTS with public value head)"
            param_budget = "0.5M-2M params"
            p0 = [
                "GIL-free batched environment (64-512 envs) with exact legal action masks & zero-leakage test",
                "Maskable PPO (gamma=0.995-1.0, gae_lambda=0.95, clip=0.2) + 20-30% historical opponent pool",
                "Terminal rank/win-share + mild relative score-margin reward (no permanent dense shaping)",
            ]
            p1 = [
                "Add training-only CTDE Privileged Critic (reads hidden hands/goals to cut gradient variance)",
                "Upgrade MLP to Entity Transformer only after Value-Headroom Diagnostic",
            ]
            p2 = [
                "Same-architecture ensemble distillation + optional shallow endgame lookahead",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Multi-Seat IS-MCTS AlphaZero",
                    "switch_if": "Stochasticity is moderate rather than dice-heavy and latency budget permits 50-200 sims/move.",
                }
            ]
            rejected = [
                {"methodology": "Pure Alpha-Beta", "why": "Cannot handle 3-4 player hidden-goal dice randomness cleanly."},
            ]

    # ---------------- T3A ----------------
    elif tier == "T3A":
        archetype_ref = "references/archetypes/imperfect-info-and-cards.md"
        if info == "cooperative_hidden":
            recipe_id = "T3A-COOP-OBL"
            recipe_section = "2. T3A-Coop: Pure Cooperative Hidden-Info Games (e.g., Hanabi)"
            primary = "Off-Belief Learning (OBL) / Other-Play PPO + Bounded Public-Belief Test-Time Search (SPARTA)"
            ceiling = "Multi-Level Iterated OBL + Particle-Filtered Belief Search"
            cold_start = "Zero self-play with explicit symmetry breaking (never naive self-play)"
            model_family = "Recurrent / Entity Transformer policy + belief head (1M-5M params)"
            search_strategy = "1-ply test-time public-belief search conditioned on partner blueprint"
            param_budget = "1M-5M params"
            p0 = [
                "Headless environment with strict partner-view observability & domain symmetry group definitions",
                "Other-Play or OBL level-1 PPO training loop",
                "Evaluate BOTH self-play AND zero-shot cross-play / human-proxy score",
            ]
            p1 = ["Iterate OBL belief levels (k=1 -> k=2+) and train calibrated belief model"]
            p2 = ["Add bounded SPARTA-style test-time public-belief 1-ply search"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Other-Play Q-Learning / SAD",
                    "switch_if": "Action space is tiny and compute is tight.",
                }
            ]
            rejected = [
                {"methodology": "Naive self-play PPO / AlphaZero", "why": "Invents arbitrary brittle secret conventions that collapse to near-zero with human partners."},
            ]
        else:
            recipe_id = "T3A-CFR-EQUILIBRIUM"
            recipe_section = "1. T3A: Bluffing-Critical Games — Why Naive PIMC Fails"
            primary = (
                "External-Sampling MCCFR / Discounted CFR (small/medium infosets) -> "
                "DeepCFR (large unabstracted infosets)"
                if branch in ("tiny", "small")
                else "DeepCFR (Neural Advantage + Strategy Networks) for Approximate Nash Equilibrium"
            )
            ceiling = "ReBeL (Public Belief State MDP Value Iteration + Depth-Limited Subgame Resolving)"
            cold_start = "Pure game-theoretic regret minimization (zero human data needed)"
            model_family = "Tabular infoset regret tables (small) or DeepCFR Advantage/Strategy MLPs (0.2M-5M params)"
            search_strategy = "Depth-limited subgame resolving over public belief states (PBS)"
            param_budget = "0 (tabular MCCFR) or 0.2M-5M params (DeepCFR/ReBeL)"
            p0 = [
                "Explicit information-set keyed engine (C++/Rust or OpenSpiel) with exact chance probabilities",
                "MCCFR / Discounted CFR (small games) or DeepCFR (large games)",
                "Exploitability / Local Best-Response evaluation harness (not just self-play win-rate!)",
            ]
            p1 = ["Scale neural regret/strategy capacity or migrate to NFSP/PSRO for multi-player equilibrium"]
            p2 = ["Depth-limited PBS subgame resolving (ReBeL) at test time"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "NFSP / PSRO",
                    "switch_if": "Game has 3+ players or huge continuous/combinatorial action space where CFR traversal is intractable.",
                }
            ]
            rejected = [
                {"methodology": "Naive Determinized MCTS / PIMC", "why": "HARD VETO: Suffers fatal Strategy Fusion & Non-Locality flaws and is trivially exploited."},
            ]
            warnings.append(
                "HARD VETO APPLIED: Bluffing-critical games suffer from Strategy Fusion under naive determinized MCTS. "
                "Locked to CFR/DeepCFR/ReBeL."
            )

    # ---------------- T3B ----------------
    elif tier == "T3B":
        archetype_ref = "references/archetypes/imperfect-info-and-cards.md"
        if replays in ("medium_thousands", "large_tens_of_thousands"):
            recipe_id = "T3B-SL-ORACLE-PPO"
            recipe_section = "Path B: Abundant Verified Human Replay Corpus (e.g., Mahjong, Bridge) -> SL + Oracle + RL"
            primary = "Whole-Game-Split Supervised SL/BC Pretraining + CTDE/Oracle Guiding + KL-Anchored PPO"
            ceiling = "Distributed SL+RL + Selective Late-Game Belief Search"
            cold_start = "Verified human replay SL pretraining (strict whole-game split)"
            model_family = "ResNet / Entity Card Encoder (2M-10M params)"
            search_strategy = "Direct policy forward (optional late-game belief rollouts)"
            param_budget = "2M-10M params"
            p0 = [
                "Authoritative card simulator + verified human replay extractor (whole-game split, zero leakage)",
                "Supervised SL/BC pretraining to bootstrap card efficiency",
                "Paired duplicate-deal evaluation harness against SL checkpoint",
            ]
            p1 = ["Add CTDE/Oracle privileged critic + KL-anchored PPO fine-tuning on true match/rank payoff"]
            p2 = ["Selective Monte-Carlo belief rollouts on critical defensive/endgame decisions"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Deep Monte-Carlo (DMC) Self-Play",
                    "switch_if": "Human replays turn out noisy or unverified, or legal actions are massive combinatorial card subsets.",
                }
            ]
            rejected = [
                {"methodology": "Fixed-head AlphaZero MCTS", "why": "Combinatorial card moves explode tree branching and starve search."},
            ]
        else:
            recipe_id = "T3B-DMC"
            recipe_section = "Path A: No Human Data + Combinatorial Action Explosion -> Deep Monte-Carlo (DMC)"
            primary = "Deep Monte-Carlo (DMC) Self-Play with Parallel Actors (Action-in-Input Q-Network)"
            ceiling = "Distributed DMC / IMPALA + Selective Belief Rollouts"
            cold_start = "Pure Zero DMC self-play (bypasses tree search over combinatorial card plays)"
            model_family = "LSTM / Entity Card Encoder scoring Q(state, candidate_action) pairs (1M-5M params)"
            search_strategy = "Direct argmax over legal candidate Q-values (zero tree search needed)"
            param_budget = "1M-5M params"
            p0 = [
                "High-throughput C++/Rust vectorized card simulator enumerating legal card combinations",
                "Action-in-input Q(s, a) network trained with pure Monte-Carlo terminal returns + parallel actors",
                "Paired duplicate-deal evaluation + Wilson 95% CI",
            ]
            p1 = ["Scale actor throughput, add historical opponent pool, and tune epsilon exploration decay"]
            p2 = ["Optional lightweight belief-weighted rollouts on critical late-hand turns"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "SL Pretraining + KL-Anchored PPO",
                    "switch_if": "You acquire >=5,000 verified high-rank human replays.",
                }
            ]
            rejected = [
                {"methodology": "Fixed-output-layer AlphaZero MCTS", "why": "Dynamic combinatorial card subsets break fixed action heads and stall MCTS."},
            ]

    # ---------------- T4A ----------------
    elif tier == "T4A":
        archetype_ref = "references/archetypes/heavy-euro-hybrid-rl.md"
        if compute == "T1_CPU_ONLY" or is_fast_goal:
            recipe_id = "T4A-CPU-LOOKAHEAD-GBDT"
            recipe_section = "Recipe A: Zero-GPU / Pure-Browser Lookahead + Offline Supervised Micro-Models (T1 CPU)"
            primary = (
                "Bounded Domain Lookahead (2-Turn / Continuation / Sampled-World Opponent Forecast) + "
                "Offline GBDT Residual Value Forest & Tiny-MLP Counterfactual Action Ranker"
            )
            ceiling = "Provision T2+ GPU to upgrade to Atomic Entity-Table Decoupled PPO + Orthogonal 4-Role Stack"
            cold_start = "Verified replays or self-play counterfactual exports -> deterministic CPU GBDT/NumPy fit (minutes)"
            model_family = "GBDT (HistGradientBoosting, <=500 trees, depth 4) + tiny 1-hidden-layer MLP (48-64 units, JSON)"
            search_strategy = "Bounded 2-turn + continuation + 1-ply opponent forecast inside Rust/WASM"
            param_budget = "<50K params (zero-server browser deployable)"
            p0 = [
                "Zero-allocation Rust rules engine with strict public_view & deterministic SplitMix64 sampling",
                "Interpretable domain heuristic + bounded 2-turn / continuation lookahead + paired native benchmark",
                "Offline GBDT residual value model (remaining-turns-adjusted target) with whole-game split & embedded verification checks",
            ]
            p1 = [
                "Add tiny 48-64 unit NumPy MLP counterfactual action ranker (same-world listwise cross-entropy)",
                "Enable 1-ply nested opponent forecast inside sampled worlds; promote strictly on native head-to-head benchmarks",
            ]
            p2 = [
                "Compile Rust engine + JSON micro-models into standalone Browser Web Worker WASM bundle",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Proposer + Same-Seed CRN-GRPO / PPO (Recipe B1/B2)",
                    "switch_if": "You provision a T2+ GPU and have hundreds+ verified replays.",
                },
                {
                    "rank": 3,
                    "methodology": "Pure Zero Multi-Seat IS-MCTS AlphaZero (Recipe C)",
                    "switch_if": "You provision a T2+ GPU, have zero replays, and have 2-4 weeks wall-clock budget.",
                },
            ]
            rejected = [
                {"methodology": "Deep RL / Neural Self-Play on CPU-only T4A", "why": "HARD VETO: Complex 100-300 card Eurogames cannot converge via deep RL without GPU throughput."},
            ]
        elif replays in ("small_hundreds", "medium_thousands", "large_tens_of_thousands"):
            if topology == "graph":
                recipe_id = "T4A-GRAPH-HYBRID-RL"
                recipe_section = "B2. Economic / Network Eurogames (With Replays): Atomic Entity-Table Cold Start -> Decoupled High-Throughput PPO"
                primary = (
                    "Atomic Entity-Table Transformer (1 Row per Slot/Edge/Market/Player, 1-2L Attention) + "
                    "Verified-Replay SL Cold Start -> High-Throughput Search-Free CRN-GRPO/PPO (Pure Terminal + "
                    "Margin Objective + 50/50 Multi-Objective Frozen League)"
                )
                ceiling = (
                    "Atomic Entity-Table Evaluator + Distilled Int16 Fast Rollout Net + Two-Speed Progressive "
                    "Multi-World Racing (Deals 1->32, Mid-Horizon Steps 4-8, Within-Turn Pairing, Diverse Opponent Pool)"
                )
                model_family = "Atomic Entity-Table Transformer (d=64-128, 1-2L Attention, ~1.5M-3M params) + One-Shot Factored Command Head"
                search_strategy = "Search-free batched PPO during RL -> Two-Speed Progressive Multi-World Racing (int16 fast rollout + mid-horizon big eval) at test time"
            else:
                recipe_id = "T4A-PROPOSER-CRN-PPO"
                recipe_section = "B1. Large-Branching Prompt Eurogames: Two-Stage Hierarchical Proposer + Same-Seed PPO"
                primary = (
                    "2-Level Hierarchical Action Proposer (BC Cold Start) + "
                    "Same-Seed Group-Relative Hybrid PPO (35% CRN-GRPO + 65% GAE) + Decaying KL Anchor"
                )
                ceiling = "Atomic Entity-Table Transformer + Afterstate Scoring + Two-Speed Progressive Multi-World Racing"
                model_family = "M2: 24-dim Proposer + 256-dim Entity Attention -> M3: Lossless Atomic Entity-Table Transformer (~1.5M-3M params)"
                search_strategy = "Proposer top-K + full action-family coverage during RL -> Two-Speed Progressive Multi-World Racing in M4"
            cold_start = "Verified whole-game/seed-group-split human SL cold start (undo-filtered; anneal KL anchor once RL beats human ceiling)"
            param_budget = "1.5M-3M main net + tiny int16 rollout net (T2) / 3M-10M (T3)"
            p0 = [
                "Authoritative headless engine -> byte-identical zero-alloc Rust/C++ (~1-2 KB fixed struct, >100k-400k steps/s) + undo-filtered whole-game replay split",
                "Lossless Atomic Entity-Table + raw asinh linear skip (zero handcrafted strategic features, 1-2L Attention) + One-Shot Factored Command (dynamic re-masking, whole-command single PPO clip) + zero-leakage probe",
                "100% pure terminal value targets + rules-settled exact score offload (zero TD self-grading!) + non-saturating/mildly convex payoff utility + Fixed Calibrated Anchors",
            ]
            p1 = [
                "Verify capacity with 100-game overfit check & within-decision relative ranking diagnostic (never chase global absolute MAE alone!)",
                "Run 512-1,024-table search-free On-Policy PPO (GAE 0.95 for advantage only, KL-adaptive LR, 50/50 mirror + frozen multi-objective league + behavioral telemetry)",
                "Offline-cached Common-Deal Counterfactual Policy Gradient (never supervised rollout-argmax copying!) + Root-Only Within-Decision Afterstate Judge + Legal-Follow-Up Menu Correction (never inside deep OOD rollouts!)",
            ]
            p2 = [
                "Distill Incremental Running-Sum ('NNUE-Style') Multi-Style Rollout Net (diff-updated accumulators, sister-branch cloning, 4-5 rival styles in 1 trunk) + Two-Speed Progressive Multi-World Racing (deals 1->32, mid-horizon steps 4-8, within-turn pairing, streamed fp16 WASM)",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Pure Zero Two-Stage Decoupled Entity-Table RL (Recipe C)",
                    "switch_if": "Human replays prove too small (<100 games), biased, or incompatible with updated rules.",
                },
                {
                    "rank": 3,
                    "methodology": "Zero-GPU Domain Lookahead + GBDT/Tiny-MLP (Recipe A)",
                    "switch_if": "You need a working zero-server browser bot in days rather than weeks.",
                },
            ]
            rejected = [
                {"methodology": "Monolithic 8M multi-head net + city GNN + 800-dim handcrafted features + heavy-leaf 4-world CPU MCTS", "why": "Causes gradient conflict, adds silent feature bugs, and burns 2-3x more CPU while starving deal count (4 vs 32) and lookahead depth."},
                {"methodology": "Archetype plan-pushing priors / Plan-routing heads or CVaR worst-quartile rollout selection", "why": "Winning plans are the result of favorable openings, not the cause (pushing them hurts strength); expected mean strictly beats CVaR/worst-quartile selection."},
                {"methodology": "Supervised copying of noisy search/rollout argmax or plugging root afterstate judges into deep OOD rollouts", "why": "Before-states explain only ~1-2% of candidate variance (argmax copying loses points), and root judges suffer severe OOD drift at steps 4-8."},
                {"methodology": "Staying in slow search-locked ExIt with TD-blended values, saturating arctan utilities, or >50% permanent human anchors", "why": "Starves RL throughput by 100x-500x, saturates elite score gradients, and caps strength near human play."},
            ]
        else:
            recipe_id = "T4A-ENTITY-DECOUPLED-RL"
            recipe_section = "Recipe C: Two-Stage Decoupled Self-Play (Atomic Entity Table + MCTS Bootstrap -> Search-Free Batched PPO + Two-Speed Racing)"
            primary = (
                "Atomic Entity-Table Transformer (1 Row per Slot/Edge/Market/Player, 1-2L Attention) + "
                "One-Shot Factored Command & Afterstate Scoring + Two-Stage Decoupled RL (MCTS Bootstrap -> "
                "Massive Search-Free Batched On-Policy PPO, Pure Terminal + Margin Objective + 50/50 Multi-Objective Frozen League)"
            )
            ceiling = (
                "Two-Speed Progressive Multi-World Racing at Test Time (Int16/Int8 SIMD Fast Rollout Net + "
                "Selective Mid-Horizon Big Evaluator at Steps 4-8, Staged Deals 1->32, Within-Turn Action Pairing, Diverse Neural Rivals)"
            )
            cold_start = "Stage 1: Zero-start MCTS bootstrap with 100% pure terminal outcomes -> distill 4-5x faster policy for Stage-2 search-free PPO"
            model_family = "Atomic Entity-Table Transformer (d=64-128, 1-2L Self-Attention, ~1.5M-3M params) + Distilled Tiny Int16 Rollout Policy"
            search_strategy = "Stage 1: MCTS bootstrap -> Stage 2: Search-free 512-1,024-table batched PPO -> Inference: Two-Speed Progressive Multi-World Racing (deals 1->32)"
            param_budget = "1.5M-3M main net + tiny int16 rollout net (fits 8 GB VRAM & 55 MB CPU WASM)"
            p0 = [
                "Authoritative oracle -> byte-identical zero-alloc Rust/C++ engine (~1-2 KB fixed struct, >100k-400k steps/s) + zero-JSON binary ABI",
                "Lossless Atomic Entity-Table + raw asinh linear skip (zero handcrafted strategic features, d=64-128, 1-2L Attention) + One-Shot Factored Command (dynamic re-masking, whole-command single PPO clip)",
                "Stage 1 MCTS bootstrap (or direct warm-start) with 100% pure terminal value targets + rules-settled exact score offload + non-saturating/mildly convex payoff utility + 100-game overfit capacity test",
            ]
            p1 = [
                "Drop tree search in RL -> run 512-1,024-table search-free On-Policy PPO (50k-250k+ games/hr; GAE 0.95 for advantage only, KL-adaptive LR, 50/50 mirror + frozen multi-objective league + behavioral telemetry)",
                "Generate an offline-cached counterfactual rollout corpus ONCE -> run Common-Deal Counterfactual Policy-Gradient Refinement (never supervised argmax copying!)",
                "Train Root-Only Within-Decision Centered Afterstate Judge -> freeze judge & add Legal-Follow-Up Menu Cross-Attention Correction (pairwise Smooth-L1; never invoke inside deep OOD rollouts!)",
            ]
            p2 = [
                "Distill Incremental Running-Sum ('NNUE-Style') Multi-Style Rollout Net (diff-updated accumulators, sister-branch cloning, channel mixer, 4-5 rival styles in 1 trunk) + Two-Speed Progressive Multi-World Racing (deals 1->32, mid-horizon main-net checkpoints at steps 4-8, within-turn action pairing, streamed fp16 WASM)",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Pure Multi-Seat IS-MCTS + Playout Cap Randomization (25% full / 75% fast value-only)",
                    "switch_if": "Branching is modest (<=150), deal variance is low, and GPU MCTS already sustains hundreds of games/min without hitting throughput starvation.",
                },
                {
                    "rank": 3,
                    "methodology": "Domain Lookahead + Offline GBDT/Tiny-MLP (Recipe A)",
                    "switch_if": "Time budget is <1 week or GPU is unavailable.",
                },
            ]
            rejected = [
                {"methodology": "Monolithic 8M multi-head net, city-level GNNs + 800-dim handcrafted features, or widening/deepening before lossless atomic tables", "why": "Loses ~25x sample efficiency, adds silent feature bugs, and hurts both training throughput and CPU inference latency."},
                {"methodology": "TD/search-bootstrapped value targets, saturating arctan utilities, or optimizing global absolute MAE over within-decision ordering", "why": "Freezes same-state move discrimination, kills elite score-ceiling gradients, and wastes capacity on cross-game baseline noise."},
                {"methodology": "Pushing winning archetype plans (plan-routing priors) or CVaR/worst-quartile rollout selection", "why": "Plans are the result of favorable openings, not the cause (forcing them hurts strength); expected mean strictly beats CVaR/worst-quartile."},
                {"methodology": "Supervised copying of noisy rollout argmax, plugging root afterstate judges into deep OOD rollouts, or regenerating rollouts online across 10 epochs", "why": "Argmax copying loses strength, root judges drift OOD at steps 4-8, and uncached online regeneration wastes 10x-40x compute."},
            ]

    # ---------------- T4B ----------------
    else:
        archetype_ref = "references/archetypes/massive-content-ppo-ctde.md"
        if compute == "T1_CPU_ONLY":
            recipe_id = "T4B-SCOPED-LOOKAHEAD"
            recipe_section = "1. Engine Architecture Is Half the Battle"
            primary = "HARD VETO ON FULL DEEP RL: Scope to Curated Mini-Pool + Tactical Heuristic / Lookahead Bot (Until T3+ GPU Provisioned)"
            ceiling = "Provision T3/T4 GPU -> Async Segmented PPO + Entity-Set Transformer + CTDE"
            cold_start = "Declarative Card IR + deterministic tactical heuristic bot"
            model_family = "Rule-based / lightweight GBDT evaluator on curated card subset"
            search_strategy = "Bounded 1-turn tactical search / rule bot"
            param_budget = "<50K params (until GPU available)"
            p0 = [
                "Build declarative orthogonal Card IR (or headless binary host) + scenario regression suite",
                "Implement zero-clone tactical heuristic bot strictly honoring viewer observability",
                "Benchmark throughput & provision T3 (24 GB+ GPU) or T4 cluster before launching RL",
            ]
            p1 = ["Migrate to T4B-SEG-PPO-CTDE or T4B-CALIBRATED-META-PPO once T3/T4 GPU is provisioned"]
            p2 = ["Selective test-time search on critical encounters"]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Entity-Set Transformer + Async Segmented PPO (T4B-SEG-PPO-CTDE)",
                    "switch_if": "You provision a T3 workstation GPU (24 GB+ VRAM) or T4 cluster.",
                }
            ]
            rejected = [
                {"methodology": "Full-content deep RL on CPU-only host", "why": "HARD VETO: 1B+ decision requirements take months/years without GPU throughput."},
            ]
            warnings.append("HARD VETO APPLIED: T4B massive-content deep RL is infeasible on T1_CPU_ONLY.")
        elif players >= 4 and has_live_stats:
            recipe_id = "T4B-CALIBRATED-META-PPO"
            recipe_section = "C. Opponent Modeling & Curricula"
            primary = (
                "Entity Transformer (ID + Static + RuleText Embeddings) + "
                "Multi-Stage KL-Anchored PPO against Reality-Calibrated Opponent Libraries"
            )
            ceiling = "Large Entity Transformer (18M-40M params) + Graded Live-Calibrated Opponent Libraries + Continuous Reality Loop"
            cold_start = "Staged curriculum (simplified rules -> full content -> player view -> graded calibrated opponent libraries)"
            model_family = "Entity Transformer + Pointer Head (d=256-384, 6-8L, 8M-20M+ params)"
            search_strategy = "Pure policy forward pass (<50 ms/decision for real-time turn timers)"
            param_budget = "8M-20M (T3) / 18M-50M+ (T4)"
            p0 = [
                "Declarative/Hook-table Rust simulator + GIL-free BatchEnv + live-game fidelity tests",
                "Entity Transformer (CardID + StaticAttrs + RuleText_Emb + precomputed public consequences)",
                "Staged PPO curriculum against human-stat calibrated opponent libraries (hold out exam libraries!)",
            ]
            p1 = [
                "Close the live-game feedback loop: recalibrate opponent libraries turn-by-turn from real lobby opponents",
                "Use stage-to-stage KL anchoring (~100 iters) across balance patches & library upgrades",
            ]
            p2 = [
                "Fast fp16/compiled inference controller (<50 ms) + continuous live-client telemetry monitoring",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Async Segmented PPO + Dual-Chain GAE (T4B-SEG-PPO-CTDE)",
                    "switch_if": "Game is 1P/2P or lacks real-world opponent lobby statistics.",
                }
            ]
            rejected = [
                {"methodology": "Pure insular self-play without live calibration", "why": "Converges to an off-meta equilibrium that loses badly to real human lobby distributions."},
                {"methodology": "Deep MCTS at inference", "why": "HARD VETO under real-time turn clocks (<100 ms/decision)."},
            ]
        else:
            recipe_id = "T4B-SEG-PPO-CTDE"
            recipe_section = "3. Core Training Recipe: Async Segmented PPO"
            primary = (
                "Entity-Set Transformer + Dynamic Legal-Candidate Scoring + "
                "Async Segmented PPO + Dual-Chain GAE (Tactical vs Macro) + CTDE Privileged Critic"
            )
            ceiling = "Entity-Set Transformer (15M-20M params) + Same-Architecture Ensemble Distillation + Selective Decision-Time Search"
            cold_start = "Pure RL with real-run snapshot curriculum (or verified SL warm-start if large replay corpus exists)"
            model_family = "Entity-Set Transformer (d=256, 6L, 5M-20M params; cap <=3M on T2) + precomputed public previews"
            search_strategy = "Greedy policy for bulk turns + selective PIMC / IS-MCTS strictly on critical turns"
            param_budget = "<=3M scoped (T2) / 5M-20M (T3) / 18M-50M+ (T4)"
            p0 = [
                "Authoritative headless binary host (or Declarative Card IR + Rust kernel) + precomputed deterministic public consequences",
                "Entity-Set Transformer + Dynamic Candidate Scorer + zero-privileged-input policy probe + CTDE Critic",
                "Async Segmented PPO (~64-step segments + backpressure queue) + Dual-Chain GAE (per-phase intake monitoring & higher macro entropy)",
            ]
            p1 = [
                "Add real-run snapshot curriculum (sharing one network via mode embedding); remove hand-made shaping rewards early",
                "Use output-preserving (zero-initialized) surgery as observation features & card vocab evolve",
            ]
            p2 = [
                "Same-architecture Ensemble Distillation (breaks post-plateau churn cleanly) + Selective PIMC/IS-MCTS on critical fights/turns",
            ]
            alternatives = [
                {
                    "rank": 2,
                    "methodology": "Reality-Calibrated Opponent Library PPO (T4B-CALIBRATED-META-PPO)",
                    "switch_if": "Game is 4-8P live meta and you collect real opponent board/build statistics.",
                }
            ]
            rejected = [
                {"methodology": "Full-episode MCTS self-play", "why": "Throughput collapses on 400-1,000 step episodes."},
                {"methodology": "Distilling sparse noisy search re-picks directly into policy", "why": "Tiny noisy Q-gaps fail to transfer; smooth same-architecture ensemble distillation is far more reliable."},
            ]

        if compute == "T2_CONSUMER_GPU_OR_MPS":
            warnings.append(
                "Running T4B on a single consumer GPU (T2) requires aggressive scoping: restrict card pool/format first, "
                "cap network to <=3M params, and maximize CPU simulation workers."
            )

    supplementary_refs: List[str] = []
    if game["content_pool_size"] != "none" or topology == "entity_set":
        supplementary_refs.append("references/card-driven-training.md")

    doctrine = RECIPE_DOCTRINE[recipe_id]
    canonical_route = doctrine["canonical_route"]
    route_name = ROUTE_NAMES[canonical_route]

    decision = {
        "canonical_route": canonical_route,
        "route_name": route_name,
        "complexity_tier": tier,
        "selected_recipe_id": recipe_id,
        "archetype_reference": archetype_ref,
        "selected_recipe_section": recipe_section,
        "worked_case_reference": doctrine["worked_case_reference"],
        "opinionated_rationale": doctrine["opinionated_rationale"],
        "pushback_against_common_mistake": doctrine["pushback_against_common_mistake"],
        "supplementary_references": supplementary_refs,
        "engine_integration_pattern": engine_pattern,
        "primary_methodology": primary,
        "p0_day1_stack": p0,
        "p1_m3_upgrades": p1,
        "p2_m4_finishers": p2,
        "ranked_alternatives": alternatives,
        "explicitly_rejected": rejected,
        "ceiling_methodology": ceiling,
        "cold_start_strategy": cold_start,
        "model_family": model_family,
        "search_strategy": search_strategy,
        "max_param_budget": param_budget,
        "warnings": warnings,
    }

    return {
        "schema_version": "1.2",
        "game_profile": game,
        "hardware_profile": hw,
        "data_profile": data,
        "architecture_decision": decision,
    }


def format_markdown(bp: Dict[str, Any]) -> str:
    g = bp["game_profile"]
    h = bp["hardware_profile"]
    d = bp["data_profile"]
    a = bp["architecture_decision"]
    lines = [
        f"# AI Architecture Blueprint: {g['name']}",
        "",
        "## The Call (Opinionated Verdict)",
        f"- **Canonical Route**: `{a['canonical_route']}` — **{a['route_name']}**",
        f"- **Committed Primary Stack (`{a['selected_recipe_id']}`)**: {a['primary_methodology']}",
        f"- **Why This Route Wins**: {a['opinionated_rationale']}",
        f"- **Pushback (Do NOT Fall For This Trap)**: {a['pushback_against_common_mistake']}",
        f"- **Worked Case Study**: `references/case-studies.md` -> **{a['worked_case_reference']}**",
        "",
        "## Input Profile",
        f"- **Game**: {g['player_count']}P | info=`{g['information_model']}` | stoch=`{g['stochasticity']}` | "
        f"round_boundary_chance=`{g.get('round_boundary_chance', False)}` | "
        f"branching=`{g['branching_factor']}` | horizon=`{g['episode_length']}` | content=`{g['content_pool_size']}` | topology=`{g['topology']}`",
        f"- **Goal**: target_strength=`{g.get('target_strength', 'expert_competitive')}` | "
        f"time_budget=`{g.get('time_budget', 'days')}` | deploy=`{g.get('deployment_target', 'cpu_local')}`",
        f"- **Hardware**: `{h['compute_tier']}`",
        f"- **Data & Engine**: existing_engine=`{d['existing_engine']}` | human_replays=`{d['human_replays']}` | live_stats=`{d.get('has_live_opponent_stats', False)}`",
        "",
        "## Technical Spec & Handoff Anchors",
        f"- **Complexity Tier**: `{a['complexity_tier']}`",
        f"- **Trainer File & Exact Section**: `{a['archetype_reference']}` -> **{a['selected_recipe_section']}**",
        *(
            [f"- **Supplementary Guides**: {', '.join(f'`{r}`' for r in a['supplementary_references'])}"]
            if a.get("supplementary_references")
            else []
        ),
        f"- **Engine Integration**: {a['engine_integration_pattern']}",
        f"- **Cold-Start Strategy**: {a['cold_start_strategy']}",
        f"- **Model Family**: {a['model_family']}",
        f"- **Inference Search**: {a['search_strategy']}",
        f"- **Parameter Budget**: {a['max_param_budget']}",
        f"- **Ceiling Methodology**: {a['ceiling_methodology']}",
        "",
        "## Phased Execution Priority (Do NOT Mix P1/P2 Into Day 1)",
        "### P0 — Must-Have Day 1 (M0–M2 Baseline)",
        *[f"- {item}" for item in a["p0_day1_stack"]],
        "",
        "### P1 — M3 Upgrades (Add One at a Time After Diagnostic Confirms)",
        *[f"- {item}" for item in a["p1_m3_upgrades"]],
        "",
        "### P2 — M4 Inference Finishers & Post-Plateau Only",
        *[f"- {item}" for item in a["p2_m4_finishers"]],
    ]
    if a["ranked_alternatives"]:
        lines.append("")
        lines.append("## Ranked Alternatives")
        for alt in a["ranked_alternatives"]:
            lines.append(f"- **Priority #{alt['rank']} — {alt['methodology']}**: Switch only if *{alt['switch_if']}*")
    if a["explicitly_rejected"]:
        lines.append("")
        lines.append("## Explicitly Rejected (Do Not Start Here)")
        for rej in a["explicitly_rejected"]:
            lines.append(f"- **{rej['methodology']}**: {rej['why']}")
    if a["warnings"]:
        lines.append("")
        lines.append("## Guardrails & Warnings")
        for w in a["warnings"]:
            lines.append(f"- {w}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recommend ONE unambiguous primary board game AI stack with P0/P1/P2 priorities."
    )
    parser.add_argument("--input", help="Optional JSON file containing game/hardware/data profiles.")
    parser.add_argument("--name", default="Untitled Board Game")
    parser.add_argument("--players", type=int, default=2)
    parser.add_argument(
        "--info",
        choices=["perfect", "mild_hidden", "heavy_hidden", "bluffing_critical", "cooperative_hidden"],
        default="mild_hidden",
    )
    parser.add_argument(
        "--stochasticity",
        choices=["deterministic", "low", "moderate", "high"],
        default="low",
    )
    parser.add_argument(
        "--round-boundary-chance",
        action="store_true",
        help="Game is deterministic within each round and stochastic only at round refill/deal boundaries.",
    )
    parser.add_argument(
        "--branching",
        choices=["tiny", "small", "medium", "large", "combinatorial"],
        default="medium",
    )
    parser.add_argument(
        "--horizon",
        choices=["short", "medium", "long", "multi_phase_long"],
        default="medium",
    )
    parser.add_argument(
        "--content",
        choices=["none", "small", "medium", "massive"],
        default="small",
    )
    parser.add_argument(
        "--topology",
        choices=["grid", "graph", "entity_set", "tabular_resource", "hybrid"],
        default="hybrid",
    )
    parser.add_argument(
        "--target-strength",
        choices=["casual_bot", "strong_club", "expert_competitive", "superhuman"],
        default="expert_competitive",
    )
    parser.add_argument(
        "--time-budget",
        choices=["hours", "days", "weeks"],
        default="days",
    )
    parser.add_argument(
        "--deployment",
        choices=["browser_wasm", "cpu_local", "gpu_server", "research_offline"],
        default="cpu_local",
    )
    parser.add_argument(
        "--compute-tier",
        choices=["T1_CPU_ONLY", "T2_CONSUMER_GPU_OR_MPS", "T3_WORKSTATION_GPU", "T4_MULTI_GPU_CLUSTER"],
        default="T2_CONSUMER_GPU_OR_MPS",
    )
    parser.add_argument(
        "--replays",
        choices=["none", "small_hundreds", "medium_thousands", "large_tens_of_thousands"],
        default="none",
    )
    parser.add_argument("--replay-verified", action="store_true")
    parser.add_argument(
        "--engine",
        choices=["headless_compiled", "headless_script", "compiled_game_binary", "none_rules_only", "ui_only"],
        default="none_rules_only",
    )
    parser.add_argument("--has-live-stats", action="store_true")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--out", help="Optional output file path.")
    args = parser.parse_args()

    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            profile = json.load(f)
    else:
        profile = {
            "game_profile": {
                "name": args.name,
                "player_count": args.players,
                "information_model": args.info,
                "stochasticity": args.stochasticity,
                "round_boundary_chance": bool(args.round_boundary_chance),
                "branching_factor": args.branching,
                "episode_length": args.horizon,
                "content_pool_size": args.content,
                "topology": args.topology,
                "target_strength": args.target_strength,
                "time_budget": args.time_budget,
                "deployment_target": args.deployment,
            },
            "hardware_profile": {
                "compute_tier": args.compute_tier,
            },
            "data_profile": {
                "human_replays": args.replays,
                "replay_quality_verified": bool(args.replay_verified),
                "existing_engine": args.engine,
                "has_live_opponent_stats": bool(args.has_live_stats),
            },
        }

    blueprint = recommend(profile)
    rendered = (
        json.dumps(blueprint, indent=2)
        if args.format == "json"
        else format_markdown(blueprint)
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
