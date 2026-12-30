#!/usr/bin/env python3
"""Statistical power, paired-match analysis, and SPRT calculator for board game AI.

Zero external dependencies (Python 3.9+ stdlib only). Enforces statistically
sound evaluation with strict three-state verdicts: BETTER, WORSE, INCONCLUSIVE.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any, Dict, List, Optional


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection (accurate to <1e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must be strictly in (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def elo_from_score(score: float) -> float:
    clamped = min(max(score, 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10((1.0 / clamped) - 1.0)


def score_from_elo(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def calc_sample_size(
    players: int,
    delta: float,
    std: float | None,
    alpha: float,
    power: float,
    paired: bool,
    pairing_corr: float,
    rotations: int | None,
) -> Dict[str, Any]:
    if players < 1:
        raise ValueError("players must be >= 1")
    if delta <= 0:
        raise ValueError("delta must be > 0")
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must be in (0, 0.5)")
    if not (0.5 <= power < 1.0):
        raise ValueError("power must be in [0.5, 1.0)")
    if not (0.0 <= pairing_corr < 0.99):
        raise ValueError("pairing_corr must be in [0, 0.99)")

    baseline = 0.5 if players <= 2 else (1.0 / players)
    # Default per-game standard deviation for binary/win-share outcome
    inferred_std = std if std is not None else math.sqrt(baseline * (1.0 - baseline))
    z_alpha = norm_ppf(1.0 - alpha / 2.0)
    z_beta = norm_ppf(power)

    # Unpaired single-seat vs baseline fair-share benchmark
    unpaired_games = math.ceil(((z_alpha + z_beta) * inferred_std / delta) ** 2)

    # Paired seat-rotated evaluation on identical deals/seeds:
    # Seed pairing reduces per-game variance by factor (1 - rho).
    # Round total games up to a clean multiple of seat rotations for exact symmetry.
    rot = rotations if rotations is not None else (2 if players <= 2 else players)
    if paired:
        raw_paired_games = math.ceil(unpaired_games * (1.0 - pairing_corr))
        unique_seeds = math.ceil(raw_paired_games / max(1, rot))
        recommended_total_games = unique_seeds * max(1, rot)
    else:
        unique_seeds = unpaired_games
        recommended_total_games = unpaired_games

    return {
        "mode": "sample-size",
        "players": players,
        "fair_win_share": round(baseline, 4),
        "assumed_per_game_std": round(inferred_std, 4),
        "min_detectable_effect": delta,
        "alpha": alpha,
        "power": power,
        "paired": paired,
        "pairing_correlation": pairing_corr if paired else 0.0,
        "unpaired_games_required": unpaired_games,
        "recommended_seat_rotations": rot,
        "recommended_unique_seeds": unique_seeds,
        "recommended_total_games": recommended_total_games,
        "formula": (
            "paired_games = ceil(unpaired_games * (1 - rho)) rounded up to a multiple of seat rotations"
            if paired
            else "unpaired_games = ceil(((z_alpha/2 + z_beta) * sigma / delta)^2)"
        ),
        "note": (
            "If an experiment runs fewer games than required and yields a non-significant result, "
            "report INCONCLUSIVE — never claim 'no effect'."
        ),
    }


def wilson_interval(score: float, total: int, z_crit: float) -> tuple[float, float]:
    """Wilson Score confidence interval — stays calibrated even at 0% or 100% win rates."""
    p = min(max(score, 0.0), 1.0)
    z2 = z_crit * z_crit
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z_crit * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def analyze_wdl(
    wins: int,
    losses: int,
    draws: int,
    players: int,
    null_rate: float | None,
    alpha: float,
    mde: float | None,
) -> Dict[str, Any]:
    total = wins + losses + draws
    if total <= 0:
        raise ValueError("Total games must be > 0")
    null_p = null_rate if null_rate is not None else (0.5 if players <= 2 else 1.0 / players)
    score = (wins + 0.5 * draws) / total

    # Empirical trinomial SE (for reporting) and exact score-test SE under H0 (dual to Wilson CI)
    mean_sq = (wins * 1.0 + draws * 0.25) / total
    emp_var = max(mean_sq - score * score, 0.0)
    emp_se = math.sqrt(emp_var / total)
    z_crit = norm_ppf(1.0 - alpha / 2.0)

    # Wilson Score CI avoids the Wald collapse to [1.0, 1.0] on 10/10 sweeps or small samples
    ci_lo, ci_hi = wilson_interval(score, total, z_crit)

    # Binomial score test under H0: exact dual to Wilson CI (prevents 1/1 -> false BETTER)
    se_null = math.sqrt(max(null_p * (1.0 - null_p), 1e-12) / total)
    z_stat = (score - null_p) / se_null
    p_val = 2.0 * (1.0 - norm_cdf(abs(z_stat)))

    if p_val < alpha and score > null_p:
        verdict = "BETTER"
    elif p_val < alpha and score < null_p:
        verdict = "WORSE"
    else:
        verdict = "INCONCLUSIVE"

    result: Dict[str, Any] = {
        "mode": "analyze-wdl",
        "games": total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": round(score, 5),
        "null_rate": round(null_p, 5),
        "diff": round(score - null_p, 5),
        "se_empirical": round(emp_se, 5),
        "se_null": round(se_null, 5),
        "ci_method": "wilson_score",
        "ci_95": [round(ci_lo, 5), round(ci_hi, 5)],
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "alpha": alpha,
        "verdict": verdict,
    }
    if players == 2 and abs(null_p - 0.5) < 1e-6:
        result["elo_diff"] = round(elo_from_score(score), 2)
        result["elo_ci_95"] = [
            round(elo_from_score(max(1e-4, ci_lo)), 2),
            round(elo_from_score(min(1.0 - 1e-4, ci_hi)), 2),
        ]
    if mde is not None:
        result["rules_out_mde"] = (ci_hi - null_p) < mde and (null_p - ci_lo) < mde
    return result


def analyze_paired_diff(
    games: int,
    mean_diff: float,
    std_diff: float,
    alpha: float,
    mde: float | None,
) -> Dict[str, Any]:
    if games <= 1:
        raise ValueError("games must be > 1")
    if std_diff <= 0:
        raise ValueError("std_diff must be > 0")
    se = std_diff / math.sqrt(games)
    z_crit = norm_ppf(1.0 - alpha / 2.0)
    ci_lo = mean_diff - z_crit * se
    ci_hi = mean_diff + z_crit * se
    z_stat = mean_diff / se
    p_val = 2.0 * (1.0 - norm_cdf(abs(z_stat)))

    if p_val < alpha and mean_diff > 0:
        verdict = "BETTER"
    elif p_val < alpha and mean_diff < 0:
        verdict = "WORSE"
    else:
        verdict = "INCONCLUSIVE"

    result: Dict[str, Any] = {
        "mode": "analyze-paired-diff",
        "games": games,
        "mean_diff": round(mean_diff, 5),
        "std_diff": round(std_diff, 5),
        "se": round(se, 5),
        "ci_95": [round(ci_lo, 5), round(ci_hi, 5)],
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "alpha": alpha,
        "verdict": verdict,
    }
    if mde is not None:
        result["rules_out_mde"] = abs(ci_lo) < mde and abs(ci_hi) < mde
    return result


def calc_sprt(
    wins: int,
    losses: int,
    draws: int,
    elo0: float,
    elo1: float,
    alpha: float,
    beta: float,
) -> Dict[str, Any]:
    total = wins + losses + draws
    if total <= 0:
        raise ValueError("Total games must be > 0")
    if elo1 <= elo0:
        raise ValueError("elo1 must be strictly greater than elo0")

    s0 = score_from_elo(elo0)
    s1 = score_from_elo(elo1)
    s_obs = (wins + 0.5 * draws) / total

    # Empirical variance of trinomial score
    mean_sq = (wins * 1.0 + draws * 0.25) / total
    var = max(mean_sq - s_obs * s_obs, 1e-6)

    # Normal-approximation SPRT LLR (standard chess/board-game engine formulation)
    llr = total * ((s_obs - s0) ** 2 - (s_obs - s1) ** 2) / (2.0 * var)
    # Sign note: closer to s1 => (s_obs-s0)^2 > (s_obs-s1)^2 => positive LLR
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)

    if llr >= upper:
        decision = "ACCEPT_H1_PROMOTE"
    elif llr <= lower:
        decision = "ACCEPT_H0_REJECT"
    else:
        decision = "CONTINUE"

    return {
        "mode": "sprt",
        "games": total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "observed_score": round(s_obs, 5),
        "observed_elo": round(elo_from_score(s_obs), 2),
        "elo0": elo0,
        "elo1": elo1,
        "llr": round(llr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "decision": decision,
    }


def calc_reuse_ratio(
    games_per_gen: int,
    decisions_per_game: float,
    window_gens: int,
    steps_per_gen: int,
    batch_size: int,
) -> Dict[str, Any]:
    if games_per_gen <= 0 or decisions_per_game <= 0 or window_gens <= 0 or steps_per_gen <= 0 or batch_size <= 0:
        raise ValueError("All inputs must be strictly positive")

    samples_per_gen = games_per_gen * decisions_per_game
    window_samples = samples_per_gen * window_gens
    draws_per_gen = steps_per_gen * batch_size
    # Each generation's samples stay in the window for `window_gens` generations;
    # expected times each sample is drawn across its lifetime = (draws_per_gen * window_gens) / window_samples = draws_per_gen / samples_per_gen
    lifetime_reuse = draws_per_gen / samples_per_gen
    epochs_per_gen_over_window = draws_per_gen / window_samples

    if lifetime_reuse >= 10.0:
        risk = "HIGH_MEMORIZATION_RISK"
        advice = (
            "Severe value-head memorization risk. Increase games_per_gen (or reduce steps_per_gen/batch_size) "
            "to bring lifetime_reuse into 2x-4x, and enable Playout Cap value-only samples. "
            "Symmetry augmentation alone rarely fixes high-reuse memorization."
        )
    elif lifetime_reuse > 5.0:
        risk = "MODERATE_OVERFIT_RISK"
        advice = (
            "Monitor fresh-game vs training value MSE per round against a simple linear score-difference baseline. "
            "Consider increasing games_per_gen if fresh MSE lags."
        )
    elif lifetime_reuse < 1.0:
        risk = "UNDER_TRAINED_PER_SAMPLE"
        advice = "Samples leave the window before being seen once on average; consider increasing steps_per_gen or window_gens."
    else:
        risk = "HEALTHY"
        advice = "Sample reuse is in the healthy ~1.5x-5x band for self-play value generalization."

    return {
        "mode": "reuse-ratio",
        "games_per_gen": games_per_gen,
        "decisions_per_game": decisions_per_game,
        "window_gens": window_gens,
        "window_games": games_per_gen * window_gens,
        "window_samples": int(round(window_samples)),
        "draws_per_gen": draws_per_gen,
        "epochs_per_gen_over_window": round(epochs_per_gen_over_window, 4),
        "lifetime_sample_reuse": round(lifetime_reuse, 2),
        "risk_level": risk,
        "advice": advice,
    }


def analyze_value_panel(
    panel_path: str,
    bootstrap_iters: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Noise-corrected multi-replay value error: mean((v - p_hat)^2) - mean(s^2 / R).

    Input JSONL format (one position per line):
      {"v": 0.42, "replays": [1, -1, 1, ...], "phase": "round_4", "v_base": 0.35}
    where `phase` and `v_base` (for paired comparison) are optional.
    """
    rows: List[Dict[str, Any]] = []
    with open(panel_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("Panel file contains no rows")

    def summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(subset)
        raw_sq: List[float] = []
        noise_var: List[float] = []
        biases: List[float] = []
        paired_diffs: List[float] = []
        has_base = all("v_base" in r for r in subset)

        for r in subset:
            replays = [float(x) for x in r["replays"]]
            k = len(replays)
            if k < 2:
                raise ValueError("Each panel position requires at least 2 replays to estimate sample variance s^2")
            p_hat = sum(replays) / k
            s2 = sum((x - p_hat) ** 2 for x in replays) / (k - 1)
            v = float(r["v"])
            err = (v - p_hat) ** 2
            raw_sq.append(err)
            noise_var.append(s2 / k)
            biases.append(v - p_hat)
            if has_base:
                vb = float(r["v_base"])
                # Candidate error minus baseline error (negative => candidate is better)
                paired_diffs.append(err - (vb - p_hat) ** 2)

        raw_mse = sum(raw_sq) / n
        correction = sum(noise_var) / n
        true_mse = raw_mse - correction
        bias = sum(biases) / n

        res: Dict[str, Any] = {
            "positions": n,
            "raw_mse": round(raw_mse, 6),
            "noise_correction": round(correction, 6),
            "noise_corrected_mse": round(true_mse, 6),
            "mean_bias": round(bias, 6),
        }
        if has_base:
            mean_delta = sum(paired_diffs) / n
            rng = random.Random(seed)
            boots: List[float] = []
            for _ in range(max(100, bootstrap_iters)):
                total = 0.0
                for _i in range(n):
                    total += paired_diffs[rng.randrange(n)]
                boots.append(total / n)
            boots.sort()
            lo = boots[int(0.025 * len(boots))]
            hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
            if hi < 0.0:
                verdict = "BETTER"
            elif lo > 0.0:
                verdict = "WORSE"
            else:
                verdict = "INCONCLUSIVE"
            res["paired_mse_diff_vs_base"] = round(mean_delta, 6)
            res["paired_ci_95"] = [round(lo, 6), round(hi, 6)]
            res["verdict"] = verdict
        return res

    overall = summarize(rows)
    by_phase: Dict[str, Dict[str, Any]] = {}
    if any("phase" in r for r in rows):
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            ph = str(r.get("phase", "unknown"))
            grouped.setdefault(ph, []).append(r)
        for ph in sorted(grouped.keys()):
            by_phase[ph] = summarize(grouped[ph])

    out: Dict[str, Any] = {"mode": "value-panel", "overall": overall}
    if by_phase:
        out["by_phase"] = by_phase
    out["formula"] = "noise_corrected_mse = mean((v - p_hat)^2) - mean(s^2 / R)"
    return out


def audit_training_log(
    dataset_size: int,
    model_params: int,
    max_epochs: int,
    best_epoch: int,
    final_val_slope: float,
    weight_decay: float,
) -> Dict[str, Any]:
    """Audit training logs for false ceilings after scaling dataset size (e.g. 5x-10x)."""
    if dataset_size <= 0 or model_params <= 0 or max_epochs <= 0:
        raise ValueError("dataset_size, model_params, and max_epochs must be > 0")
    if not (1 <= best_epoch <= max_epochs):
        raise ValueError("best_epoch must be in [1, max_epochs]")
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be >= 0")

    samples_per_param = dataset_size / model_params
    best_epoch_ratio = best_epoch / max_epochs
    flags: List[str] = []
    recommendations: List[str] = []

    if best_epoch_ratio >= 0.88 and (final_val_slope < -1e-5 or best_epoch == max_epochs):
        flags.append("PREMATURE_COSINE_CUTOFF")
        recommendations.append(
            f"best_epoch ({best_epoch}/{max_epochs} = {best_epoch_ratio:.0%}) sits at the schedule end while "
            f"val_loss is still falling (slope={final_val_slope}). Double max_epochs (e.g. {max_epochs} -> {max_epochs * 2}) "
            "before concluding the model hit a capacity ceiling."
        )

    if samples_per_param >= 50.0 and weight_decay >= 5e-5:
        flags.append("LEGACY_OVER_REGULARIZATION")
        suggested_wd = round(weight_decay / 10.0, 8)
        recommendations.append(
            f"High data-to-parameter ratio ({samples_per_param:.1f} samples/param) has low overfitting risk, "
            f"so legacy weight_decay={weight_decay:g} is likely strangling a compact model. "
            f"Relax weight_decay by 5x-10x (e.g. to {suggested_wd:g}) and verify via equal-time head-to-head play."
        )

    if samples_per_param < 5.0 and weight_decay < 1e-5:
        flags.append("LOW_DATA_OVERFIT_RISK")
        recommendations.append(
            f"Low data-to-parameter ratio ({samples_per_param:.2f} samples/param) with near-zero weight_decay; "
            "monitor train vs fresh val MSE and expand diverse self-play data before widening the network."
        )

    status = "ACTION_REQUIRED" if flags else "HEALTHY"
    if not recommendations:
        recommendations.append(
            "No schedule-cutoff or weight-decay false ceiling detected; verify playing strength via equal-wall-clock paired matches."
        )

    return {
        "mode": "log-audit",
        "dataset_size": dataset_size,
        "model_params": model_params,
        "samples_per_param": round(samples_per_param, 2),
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "best_epoch_ratio": round(best_epoch_ratio, 4),
        "final_val_slope": final_val_slope,
        "weight_decay": weight_decay,
        "status": status,
        "flags": flags,
        "recommendations": recommendations,
    }


def format_markdown(data: Dict[str, Any]) -> str:
    mode = data["mode"]
    lines = [f"## Evaluation Statistical Report (`{mode}`)", ""]
    for k, v in data.items():
        if k == "mode":
            continue
        if isinstance(v, dict):
            lines.append(f"### {k}")
            for sk, sv in v.items():
                lines.append(f"- **{sk}**: `{sv}`")
        else:
            lines.append(f"- **{k}**: `{v}`")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Statistical power, paired analysis, and SPRT calculator for board game AI."
    )
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ss = sub.add_parser("sample-size", help="Compute required evaluation games for target MDE.")
    p_ss.add_argument("--players", type=int, default=2, help="Number of players (1-8).")
    p_ss.add_argument("--delta", type=float, required=True, help="Minimum detectable effect (e.g., 0.03 win-share or 2.0 VP).")
    p_ss.add_argument("--std", type=float, default=None, help="Per-game std (auto-inferred for win-share if omitted).")
    p_ss.add_argument("--alpha", type=float, default=0.05)
    p_ss.add_argument("--power", type=float, default=0.80)
    p_ss.add_argument("--paired", action="store_true", help="Use paired duplicate-seed / mirrored design.")
    p_ss.add_argument("--pairing-corr", type=float, default=0.30, help="Expected seed correlation in paired design (default 0.30).")
    p_ss.add_argument("--rotations", type=int, default=None, help="Seat rotations per seed.")

    p_an = sub.add_parser("analyze", help="Analyze observed WDL or paired difference results.")
    p_an.add_argument("--players", type=int, default=2)
    p_an.add_argument("--wins", type=int, default=None)
    p_an.add_argument("--losses", type=int, default=None)
    p_an.add_argument("--draws", type=int, default=0)
    p_an.add_argument("--null-rate", type=float, default=None)
    p_an.add_argument("--games", type=int, default=None)
    p_an.add_argument("--mean-diff", type=float, default=None)
    p_an.add_argument("--std-diff", type=float, default=None)
    p_an.add_argument("--alpha", type=float, default=0.05)
    p_an.add_argument("--mde", type=float, default=None, help="Optional MDE to check if CI rules it out.")

    p_sp = sub.add_parser("sprt", help="Compute SPRT stopping decision for 2P promotion gating.")
    p_sp.add_argument("--wins", type=int, required=True)
    p_sp.add_argument("--losses", type=int, required=True)
    p_sp.add_argument("--draws", type=int, default=0)
    p_sp.add_argument("--elo0", type=float, default=0.0)
    p_sp.add_argument("--elo1", type=float, default=25.0)
    p_sp.add_argument("--alpha", type=float, default=0.05)
    p_sp.add_argument("--beta", type=float, default=0.05)

    p_rr = sub.add_parser("reuse-ratio", help="Compute effective self-play sample reuse ratio to diagnose value memorization.")
    p_rr.add_argument("--games-per-gen", type=int, required=True)
    p_rr.add_argument("--decisions-per-game", type=float, required=True)
    p_rr.add_argument("--window-gens", type=int, default=20)
    p_rr.add_argument("--steps-per-gen", type=int, required=True)
    p_rr.add_argument("--batch-size", type=int, required=True)

    p_vp = sub.add_parser("value-panel", help="Compute unbiased noise-corrected value MSE from a multi-replay JSONL panel.")
    p_vp.add_argument("--input", required=True, help="JSONL file with {v, replays, [phase], [v_base]} rows.")
    p_vp.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap iterations for paired CI (default 1000).")
    p_vp.add_argument("--seed", type=int, default=42)

    p_la = sub.add_parser(
        "log-audit",
        help="Audit training logs for premature cosine cutoff and legacy weight_decay drag after scaling data.",
    )
    p_la.add_argument("--dataset-size", type=int, required=True, help="Number of training positions in the active pool.")
    p_la.add_argument("--model-params", type=int, required=True, help="Trainable parameter count of the network.")
    p_la.add_argument("--max-epochs", type=int, required=True, help="Total scheduled training epochs.")
    p_la.add_argument("--best-epoch", type=int, required=True, help="Epoch index (1..max_epochs) with best validation loss.")
    p_la.add_argument(
        "--final-val-slope",
        type=float,
        default=0.0,
        help="Observed change in validation loss per epoch near schedule end (negative = still improving).",
    )
    p_la.add_argument("--weight-decay", type=float, default=0.0, help="Configured L2 weight decay (e.g., 1e-4).")

    args = parser.parse_args()

    if args.cmd == "sample-size":
        out = calc_sample_size(
            players=args.players,
            delta=args.delta,
            std=args.std,
            alpha=args.alpha,
            power=args.power,
            paired=args.paired,
            pairing_corr=args.pairing_corr,
            rotations=args.rotations,
        )
    elif args.cmd == "analyze":
        if args.wins is not None and args.losses is not None:
            out = analyze_wdl(
                wins=args.wins,
                losses=args.losses,
                draws=args.draws,
                players=args.players,
                null_rate=args.null_rate,
                alpha=args.alpha,
                mde=args.mde,
            )
        elif args.games is not None and args.mean_diff is not None and args.std_diff is not None:
            out = analyze_paired_diff(
                games=args.games,
                mean_diff=args.mean_diff,
                std_diff=args.std_diff,
                alpha=args.alpha,
                mde=args.mde,
            )
        else:
            parser.error("Provide either (--wins and --losses) OR (--games, --mean-diff, and --std-diff).")
    elif args.cmd == "sprt":
        out = calc_sprt(
            wins=args.wins,
            losses=args.losses,
            draws=args.draws,
            elo0=args.elo0,
            elo1=args.elo1,
            alpha=args.alpha,
            beta=args.beta,
        )
    elif args.cmd == "reuse-ratio":
        out = calc_reuse_ratio(
            games_per_gen=args.games_per_gen,
            decisions_per_game=args.decisions_per_game,
            window_gens=args.window_gens,
            steps_per_gen=args.steps_per_gen,
            batch_size=args.batch_size,
        )
    elif args.cmd == "value-panel":
        out = analyze_value_panel(
            panel_path=args.input,
            bootstrap_iters=args.bootstrap,
            seed=args.seed,
        )
    else:
        out = audit_training_log(
            dataset_size=args.dataset_size,
            model_params=args.model_params,
            max_epochs=args.max_epochs,
            best_epoch=args.best_epoch,
            final_val_slope=args.final_val_slope,
            weight_decay=args.weight_decay,
        )

    print(json.dumps(out, indent=2) if args.format == "json" else format_markdown(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
