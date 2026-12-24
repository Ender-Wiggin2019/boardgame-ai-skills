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
            # (expected_tier, keyword_in_primary, cli_args)
            (
                "T0",
                "Alpha-Beta",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "small", "--horizon", "short", "--content", "none", "--topology", "grid"],
            ),
            (
                "T1",
                "KataGo",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "large", "--horizon", "long", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T1",
                "NNUE",
                ["--players", "2", "--info", "perfect", "--stochasticity", "deterministic",
                 "--branching", "medium", "--horizon", "long", "--content", "none", "--topology", "hybrid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T2A",
                "CMA-ES",
                ["--players", "2", "--info", "mild_hidden", "--stochasticity", "low",
                 "--branching", "small", "--horizon", "short", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T1_CPU_ONLY"],
            ),
            (
                "T2A",
                "AlphaZero",
                ["--players", "2", "--info", "mild_hidden", "--stochasticity", "low",
                 "--branching", "small", "--horizon", "short", "--content", "none", "--topology", "grid",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T2B",
                "Maskable PPO",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "small", "--horizon", "medium", "--content", "small", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS"],
            ),
            (
                "T3A",
                "CFR",
                ["--players", "2", "--info", "bluffing_critical", "--stochasticity", "high",
                 "--branching", "medium", "--horizon", "short", "--content", "none", "--topology", "tabular_resource"],
            ),
            (
                "T3A",
                "Off-Belief Learning",
                ["--players", "4", "--info", "cooperative_hidden", "--stochasticity", "moderate",
                 "--branching", "small", "--horizon", "medium", "--content", "none", "--topology", "entity_set"],
            ),
            (
                "T3B",
                "Deep Monte-Carlo",
                ["--players", "3", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "combinatorial", "--horizon", "medium", "--content", "none", "--topology", "entity_set",
                 "--replays", "none"],
            ),
            (
                "T4A",
                "GBDT",
                ["--players", "2", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "hybrid",
                 "--compute-tier", "T1_CPU_ONLY", "--deployment", "browser_wasm"],
            ),
            (
                "T4A",
                "CRN-GRPO",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--replays", "small_hundreds"],
            ),
            (
                "T4A",
                "Playout Cap",
                ["--players", "4", "--info", "heavy_hidden", "--stochasticity", "moderate",
                 "--branching", "large", "--horizon", "long", "--content", "medium", "--topology", "graph",
                 "--compute-tier", "T2_CONSUMER_GPU_OR_MPS", "--replays", "none"],
            ),
            (
                "T4B",
                "Reality-Calibrated",
                ["--players", "8", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "large", "--horizon", "long", "--content", "massive", "--topology", "entity_set",
                 "--compute-tier", "T4_MULTI_GPU_CLUSTER", "--has-live-stats"],
            ),
            (
                "T4B",
                "Dual-Chain GAE",
                ["--players", "1", "--info", "heavy_hidden", "--stochasticity", "high",
                 "--branching", "medium", "--horizon", "multi_phase_long", "--content", "massive", "--topology", "entity_set",
                 "--compute-tier", "T3_WORKSTATION_GPU", "--engine", "compiled_game_binary"],
            ),
        ]

        for expected_tier, expected_kw, cli_args in cases:
            out = self._run_py(script, [*cli_args, "--format", "json"])
            bp = json.loads(out)
            dec = bp["architecture_decision"]
            self.assertEqual(dec["complexity_tier"], expected_tier, f"Failed for {cli_args}")
            self.assertIn(expected_kw, dec["primary_methodology"], f"Missing {expected_kw} for {cli_args}")
            ref_path = SKILLS_DIR / "boardgame-ai-trainer" / dec["archetype_reference"]
            self.assertTrue(ref_path.exists(), f"Missing archetype ref: {ref_path}")
            for supp in dec.get("supplementary_references", []):
                supp_path = SKILLS_DIR / "boardgame-ai-trainer" / supp
                self.assertTrue(supp_path.exists(), f"Missing supplementary ref: {supp_path}")
            if bp["game_profile"]["content_pool_size"] != "none":
                self.assertIn("references/card-driven-training.md", dec.get("supplementary_references", []))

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
        self.assertGreater(an_good["elo_diff"], 0)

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
        self.assertEqual(tb["playout_cap"]["compute_speedup_vs_always_full"], 2.29)
        self.assertTrue(any("CPU is the bottleneck" in d for d in tb["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
