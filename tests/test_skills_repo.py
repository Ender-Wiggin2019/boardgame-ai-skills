"""Repository integrity, manifest compliance, link hygiene, and script tests."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / "skills"


class TestManifestsAndLinks(unittest.TestCase):
    def test_json_manifests_valid(self) -> None:
        manifest_paths = [
            ROOT / "plugin.json",
            ROOT / ".claude-plugin" / "plugin.json",
            ROOT / ".claude-plugin" / "marketplace.json",
            ROOT / "schemas" / "ai-blueprint.schema.json",
        ]
        for p in manifest_paths:
            self.assertTrue(p.exists(), f"Missing manifest: {p}")
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)

        # Antigravity plugin.json allowed top-level fields check
        allowed_plugin_fields = {
            "name",
            "displayName",
            "version",
            "description",
            "author",
            "homepage",
            "repository",
            "logo",
            "suggestedPrompts",
            "disabled",
        }
        with (ROOT / "plugin.json").open("r", encoding="utf-8") as f:
            plug = json.load(f)
        unknown = set(plug.keys()) - allowed_plugin_fields
        self.assertEqual(unknown, set(), f"Unknown Antigravity plugin.json fields: {unknown}")
        self.assertTrue((ROOT / plug["logo"]).exists(), "plugin.json logo asset missing")
        banner = ROOT / "assets" / "banner.svg"
        self.assertTrue(banner.exists(), "README banner SVG missing")
        import xml.etree.ElementTree as ET
        ET.parse(banner)

    def test_skills_frontmatter_and_self_contained_links(self) -> None:
        skill_dirs = sorted(p for p in SKILLS_DIR.iterdir() if p.is_dir())
        self.assertEqual(
            [p.name for p in skill_dirs],
            ["boardgame-ai-architect", "boardgame-ai-trainer"],
        )
        link_re = re.compile(r"\[[^\]]+\]\((\./[^)#]+)\)")
        for sdir in skill_dirs:
            skill_md = sdir / "SKILL.md"
            self.assertTrue(skill_md.exists(), f"Missing SKILL.md in {sdir}")
            self.assertTrue((sdir / "agents" / "openai.yaml").exists(), f"Missing openai.yaml in {sdir}")
            text = skill_md.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"Missing YAML frontmatter in {skill_md}")
            self.assertIn(f"name: {sdir.name}", text)
            self.assertIn("description:", text)
            # Standalone install safety: no parent-directory traversal inside any skill markdown
            for md_file in sdir.rglob("*.md"):
                md_text = md_file.read_text(encoding="utf-8")
                self.assertNotIn("](../", md_text, f"Parent-directory link in {md_file}")
            for rel in link_re.findall(text):
                target = (sdir / rel).resolve()
                self.assertTrue(target.exists(), f"Broken link {rel} in {skill_md}")


class TestScripts(unittest.TestCase):
    def _run_py(self, script: Path, args: list[str]) -> str:
        proc = subprocess.run(
            [sys.executable, str(script), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Script failed: {script} {args}\nSTDERR: {proc.stderr}")
        return proc.stdout

    def test_probe_hardware_json_and_md(self) -> None:
        script = SKILLS_DIR / "boardgame-ai-architect" / "scripts" / "probe_hardware.py"
        out_json = self._run_py(script, ["--format", "json"])
        data = json.loads(out_json)
        self.assertIn(
            data["compute_tier"],
            {"T1_CPU_ONLY", "T2_CONSUMER_GPU_OR_MPS", "T3_WORKSTATION_GPU", "T4_MULTI_GPU_CLUSTER"},
        )
        self.assertGreaterEqual(data["cpu"]["logical_cores"], 1)
        out_md = self._run_py(script, ["--format", "markdown"])
        self.assertIn("Compute Tier", out_md)

    def test_recommend_stack_all_archetypes_and_katago(self) -> None:
        script = SKILLS_DIR / "boardgame-ai-architect" / "scripts" / "recommend_stack.py"

        cases = [
            # (expected_tier, expected_recipe_id, keyword_in_primary, cli_args)
            (
                "T0",
                "T0-AB-BITBOARD",
                "Alpha-Beta",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "small", "--horizon", "short", "--content", "none", "--topology", "grid"],
            ),
            (
                "T1",
                "T1-GRID-MCTS-CMAES",
                "CMA-ES",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "large", "--horizon", "long", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T1_CPU_ONLY"],
            ),
            (
                "T1",
                "T1-KATAGO",
                "KataGo",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "large", "--horizon", "long", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T1",
                "T1-NNUE-AB",
                "NNUE",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "medium", "--horizon", "long", "--content", "none", "--topology", "hybrid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T2A",
                "T2A-SEARCH-CMAES",
                "CMA-ES",
                ["--players", "2", "--info", "mild_hidden", "--stochasticity", "low",
                 "--branching", "small", "--horizon", "short", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T1_CPU_ONLY", "--time-budget", "hours"],
            ),
            (
                "T2A",
                "T2A-NNUE-AB",
                "Tiny Quantized NNUE",
                ["--players", "2", "--info", "mild_hidden", "--stochasticity", "low",
                 "--round-boundary-chance", "--branching", "small", "--horizon", "short",
                 "--content", "none", "--topology", "grid", "--compute-tier", "T1_CPU_ONLY",
                 "--target-strength", "superhuman", "--time-budget", "days"],
            ),
            (
                "T2A",
                "T2A-CPU-AZ",
                "CPU-Only Compact AlphaZero",
                ["--players", "3", "--info", "mild_hidden", "--stochasticity", "low",
                 "--branching", "medium", "--horizon", "short", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T1_CPU_ONLY", "--target-strength", "expert_competitive", "--time-budget", "days"],
            ),
            (
                "T2A",
                "T2A-GPU-AZ",
                "Compact GPU AlphaZero",
                ["--players", "4", "--info", "mild_hidden", "--stochasticity", "low",
                 "--branching", "medium", "--horizon", "short", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--target-strength", "expert_competitive", "--time-budget", "days"],
            ),
            (
                "T2B",
                "T2B-CPU-LOOKAHEAD-GBDT",
                "GBDT",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "small", "--horizon", "medium", "--content", "small", "--topology", "graph",
                 "--compute-tier", "T1_CPU_ONLY"],
            ),
            (
                "T2B",
                "T2B-MASKABLE-PPO",
                "Maskable PPO",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "small", "--horizon", "medium", "--content", "small", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T3A",
                "T3A-CFR-EQUILIBRIUM",
                "CFR",
                ["--players", "2", "--info", "bluffing_critical", "--stochasticity", "high",
                 "--branching", "medium", "--horizon", "short", "--content", "none", "--topology", "tabular_resource"],
            ),
            (
                "T3A",
                "T3A-COOP-OBL",
                "Off-Belief Learning",
                ["--players", "4", "--info", "cooperative_hidden", "--stochasticity", "moderate",
                 "--branching", "small", "--horizon", "medium", "--content", "none", "--topology", "entity_set"],
            ),
            (
                "T3B",
                "T3B-DMC",
                "Deep Monte-Carlo",
                ["--players", "3", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "combinatorial", "--horizon", "medium", "--content", "none", "--topology", "entity_set",
                 "--replays", "none"],
            ),
            (
                "T3B",
                "T3B-SL-ORACLE-PPO",
                "Supervised SL/BC",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "combinatorial", "--horizon", "medium", "--content", "none", "--topology", "entity_set",
                 "--replays", "large_tens_of_thousands", "--replay-verified"],
            ),
            (
                "T4A",
                "T4A-CPU-LOOKAHEAD-GBDT",
                "GBDT",
                ["--players", "2", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "hybrid",
                 "--compute-tier", "T1_CPU_ONLY", "--deployment", "browser_wasm"],
            ),
            (
                "T4A",
                "T4A-ENTITY-DECOUPLED-RL",
                "Orthogonal 4-Role Decoupled RL",
                ["--players", "2", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "hybrid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--replays", "small_hundreds"],
            ),
            (
                "T4A",
                "T4A-ENTITY-DECOUPLED-RL",
                "Atomic Entity-Table",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--replays", "medium_thousands"],
            ),
            (
                "T4A",
                "T4A-ENTITY-DECOUPLED-RL",
                "Orthogonal 4-Role Decoupled RL",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--replays", "none"],
            ),
            (
                "T4B",
                "T4B-SCOPED-LOOKAHEAD",
                "HARD VETO",
                ["--players", "1", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "medium", "--horizon", "multi_phase_long", "--content", "massive", "--topology", "entity_set",
                 "--compute-tier", "T1_CPU_ONLY"],
            ),
            (
                "T4B",
                "T4B-CALIBRATED-META-PPO",
                "Reality-Calibrated",
                ["--players", "8", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "large", "--horizon", "long", "--content", "massive", "--topology", "entity_set",
                 "--compute-tier", "T4_MULTI_GPU_CLUSTER", "--has-live-stats"],
            ),
            (
                "T4B",
                "T4B-SEG-PPO-CTDE",
                "Dual-Chain GAE",
                ["--players", "1", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "medium", "--horizon", "multi_phase_long", "--content", "massive", "--topology", "entity_set",
                 "--compute-tier", "T3_WORKSTATION_GPU", "--engine", "compiled_game_binary"],
            ),
        ]

        heading_re = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
        arch_cases_path = SKILLS_DIR / "boardgame-ai-architect" / "references" / "case-studies.md"
        trainer_cases_path = SKILLS_DIR / "boardgame-ai-trainer" / "references" / "case-studies.md"
        self.assertTrue(arch_cases_path.exists(), "Missing architect case-studies.md")
        self.assertTrue(trainer_cases_path.exists(), "Missing trainer case-studies.md")
        arch_case_headings = set(heading_re.findall(arch_cases_path.read_text(encoding="utf-8")))
        trainer_case_headings = set(heading_re.findall(trainer_cases_path.read_text(encoding="utf-8")))

        valid_routes = {
            "ROUTE_1_SEARCH_NNUE",
            "ROUTE_2_NEURAL_MCTS",
            "ROUTE_3_ENTITY_PPO_RL",
            "ROUTE_4_EQUILIBRIUM_BELIEF",
            "ROUTE_5_PRAGMATIC_FAST_TRACK",
        }
        seen_routes: set[str] = set()
        seen_cases: set[str] = set()

        for expected_tier, expected_recipe_id, expected_kw, cli_args in cases:
            out = self._run_py(script, [*cli_args, "--format", "json"])
            bp = json.loads(out)
            self.assertEqual(bp["schema_version"], "1.2")
            dec = bp["architecture_decision"]
            self.assertIn(dec["canonical_route"], valid_routes, f"Invalid route for {expected_recipe_id}")
            seen_routes.add(dec["canonical_route"])
            self.assertTrue(dec["route_name"], f"Empty route_name for {expected_recipe_id}")
            self.assertTrue(dec["opinionated_rationale"], f"Empty rationale for {expected_recipe_id}")
            self.assertTrue(dec["pushback_against_common_mistake"], f"Empty pushback for {expected_recipe_id}")
            self.assertEqual(dec["complexity_tier"], expected_tier, f"Failed tier for {cli_args}")
            self.assertEqual(dec["selected_recipe_id"], expected_recipe_id, f"Failed recipe_id for {cli_args}")
            self.assertIn(expected_kw, dec["primary_methodology"], f"Missing {expected_kw} for {cli_args}")
            # Enforce unambiguous single-winner decision (no vague "A OR B" primary stack)
            self.assertNotIn(" OR ", dec["primary_methodology"], f"Ambiguous OR in primary for {expected_recipe_id}")
            self.assertTrue(dec["p0_day1_stack"], f"Empty P0 stack for {expected_recipe_id}")
            self.assertTrue(dec["p1_m3_upgrades"], f"Empty P1 upgrades for {expected_recipe_id}")
            self.assertTrue(dec["p2_m4_finishers"], f"Empty P2 finishers for {expected_recipe_id}")
            self.assertTrue(dec["ranked_alternatives"], f"Empty ranked_alternatives for {expected_recipe_id}")
            self.assertTrue(dec["explicitly_rejected"], f"Empty explicitly_rejected for {expected_recipe_id}")

            # Verify worked_case_reference exists verbatim in BOTH self-contained casebooks
            case_ref = dec["worked_case_reference"]
            seen_cases.add(case_ref)
            self.assertIn(case_ref, arch_case_headings, f"Case {case_ref!r} missing in architect case-studies.md")
            self.assertIn(case_ref, trainer_case_headings, f"Case {case_ref!r} missing in trainer case-studies.md")

            ref_path = SKILLS_DIR / "boardgame-ai-trainer" / dec["archetype_reference"]
            self.assertTrue(ref_path.exists(), f"Missing archetype ref: {ref_path}")
            headings = set(heading_re.findall(ref_path.read_text(encoding="utf-8")))
            self.assertIn(
                dec["selected_recipe_section"],
                headings,
                f"Section {dec['selected_recipe_section']!r} not found verbatim in {ref_path}",
            )
            for supp in dec.get("supplementary_references", []):
                supp_path = SKILLS_DIR / "boardgame-ai-trainer" / supp
                self.assertTrue(supp_path.exists(), f"Missing supplementary ref: {supp_path}")
            if bp["game_profile"]["content_pool_size"] != "none":
                self.assertIn("references/card-driven-training.md", dec.get("supplementary_references", []))

        # Ensure all 5 canonical routes and all 7 worked cases are covered with zero dead entries
        self.assertEqual(seen_routes, valid_routes, f"Missing routes in test coverage: {valid_routes - seen_routes}")
        self.assertEqual(len(seen_cases), 7, f"Expected all 7 worked cases covered, got {len(seen_cases)}")

    def test_eval_power_all_subcommands(self) -> None:
        script = SKILLS_DIR / "boardgame-ai-trainer" / "scripts" / "eval_power.py"

        # sample-size paired should require fewer total games than unpaired
        ss = json.loads(
            self._run_py(script, ["--format", "json", "sample-size", "--players", "4", "--delta", "0.03", "--paired"])
        )
        self.assertGreater(ss["unpaired_games_required"], ss["recommended_total_games"])
        self.assertEqual(ss["recommended_total_games"] % 4, 0)

        # analyze BETTER
        an_good = json.loads(
            self._run_py(script, ["--format", "json", "analyze", "--players", "2", "--wins", "290", "--losses", "210", "--draws", "0"])
        )
        self.assertEqual(an_good["verdict"], "BETTER")
        self.assertEqual(an_good["ci_method"], "wilson_score")
        self.assertGreater(an_good["elo_diff"], 0)

        # analyze Wilson Score 95% CI on 10/10 wins must NOT collapse to [1.0, 1.0]
        an_sweep = json.loads(
            self._run_py(script, ["--format", "json", "analyze", "--players", "2", "--wins", "10", "--losses", "0"])
        )
        self.assertEqual(an_sweep["verdict"], "BETTER")
        self.assertEqual(an_sweep["ci_method"], "wilson_score")
        self.assertAlmostEqual(an_sweep["ci_95"][0], 0.72247, places=3)
        self.assertEqual(an_sweep["ci_95"][1], 1.0)

        # analyze 1/1 win must stay INCONCLUSIVE (fixes Wald zero-variance bug)
        an_one = json.loads(
            self._run_py(script, ["--format", "json", "analyze", "--players", "2", "--wins", "1", "--losses", "0"])
        )
        self.assertEqual(an_one["verdict"], "INCONCLUSIVE")

        # analyze INCONCLUSIVE
        an_inc = json.loads(
            self._run_py(script, ["--format", "json", "analyze", "--players", "4", "--games", "200", "--mean-diff", "0.02", "--std-diff", "0.44"])
        )
        self.assertEqual(an_inc["verdict"], "INCONCLUSIVE")

        # sprt PROMOTE
        sp = json.loads(
            self._run_py(script, ["--format", "json", "sprt", "--wins", "220", "--losses", "140", "--draws", "40", "--elo0", "0", "--elo1", "25"])
        )
        self.assertEqual(sp["decision"], "ACCEPT_H1_PROMOTE")

        # reuse-ratio: high memorization risk vs healthy
        rr_high = json.loads(
            self._run_py(
                script,
                ["--format", "json", "reuse-ratio", "--games-per-gen", "500", "--decisions-per-game", "56", "--steps-per-gen", "1000", "--batch-size", "512"],
            )
        )
        self.assertEqual(rr_high["risk_level"], "HIGH_MEMORIZATION_RISK")
        self.assertGreater(rr_high["lifetime_sample_reuse"], 15.0)

        rr_ok = json.loads(
            self._run_py(
                script,
                ["--format", "json", "reuse-ratio", "--games-per-gen", "3000", "--decisions-per-game", "56", "--steps-per-gen", "1000", "--batch-size", "512"],
            )
        )
        self.assertEqual(rr_ok["risk_level"], "HEALTHY")

        # log-audit: flags premature cosine cutoff + legacy over-regularization, then passes once fixed
        la_bad = json.loads(
            self._run_py(
                script,
                [
                    "--format", "json", "log-audit",
                    "--dataset-size", "2600000", "--model-params", "15000",
                    "--max-epochs", "24", "--best-epoch", "23",
                    "--final-val-slope", "-0.002", "--weight-decay", "1e-4",
                ],
            )
        )
        self.assertEqual(la_bad["status"], "ACTION_REQUIRED")
        self.assertIn("PREMATURE_COSINE_CUTOFF", la_bad["flags"])
        self.assertIn("LEGACY_OVER_REGULARIZATION", la_bad["flags"])

        la_ok = json.loads(
            self._run_py(
                script,
                [
                    "--format", "json", "log-audit",
                    "--dataset-size", "2600000", "--model-params", "15000",
                    "--max-epochs", "48", "--best-epoch", "34",
                    "--final-val-slope", "-0.000001", "--weight-decay", "1e-5",
                ],
            )
        )
        self.assertEqual(la_ok["status"], "HEALTHY")
        self.assertEqual(la_ok["flags"], [])

        # value-panel: verify unbiased noise subtraction and paired bootstrap verdict
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            for i in range(40):
                # True p = 0.5; replays oscillate so s^2/R > 0; candidate predicts 0.5, baseline predicts 0.1
                replays = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0] if i % 2 == 0 else [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
                row = {"v": 0.5, "v_base": 0.1, "replays": replays, "phase": "early" if i < 20 else "late"}
                tmp.write(json.dumps(row) + "\n")
            panel_file = Path(tmp.name)
        try:
            vp = json.loads(self._run_py(script, ["--format", "json", "value-panel", "--input", str(panel_file)]))
            self.assertGreater(vp["overall"]["noise_correction"], 0.0)
            self.assertLess(vp["overall"]["noise_corrected_mse"], vp["overall"]["raw_mse"])
            self.assertEqual(vp["overall"]["verdict"], "BETTER")
            self.assertIn("early", vp["by_phase"])
            self.assertIn("late", vp["by_phase"])
        finally:
            panel_file.unlink(missing_ok=True)

    def test_throughput_budget(self) -> None:
        script = SKILLS_DIR / "boardgame-ai-trainer" / "scripts" / "throughput_budget.py"
        tb = json.loads(
            self._run_py(
                script,
                [
                    "--format", "json",
                    "--games-per-min", "600",
                    "--decisions-per-game", "100",
                    "--target-decisions", "100000000",
                    "--gpu-util-pct", "30",
                ],
            )
        )
        self.assertAlmostEqual(tb["throughput"]["decisions_per_sec"], 1000.0, places=2)
        self.assertEqual(tb["throughput"]["games_per_hour"], 36000.0)
        self.assertEqual(tb["playout_cap"]["compute_speedup_vs_always_full"], 2.29)
        self.assertTrue(any("CPU is the bottleneck" in d for d in tb["diagnostics"]))

        # Verify search-locked RL starvation & offline multi-pass rollout caching diagnostics
        tb_slow = json.loads(
            self._run_py(
                script,
                [
                    "--format", "json",
                    "--games-per-min", "10",
                    "--decisions-per-game", "120",
                    "--target-decisions", "100000000",
                    "--offline-rollout-passes", "10",
                ],
            )
        )
        self.assertTrue(any("Search-locked RL starvation" in d for d in tb_slow["diagnostics"]))
        self.assertTrue(any("10x compute savings" in d for d in tb_slow["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
