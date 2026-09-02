#!/usr/bin/env python3
"""
Online PPO train dynamics: BC loss log + reward / cache-hit / demand coverage vs step.

Reads optimized_ppo_online_train_c{1,2,5} runs:
  - metrics/online_learn_log.json (when present; written by api-controller after COMPOSE_BUILD)
  - metrics/episodes/episode_*.csv for per-step rollout metrics

Writes under outputs/online_learn/ (default):
  - online_bc_loss_curve.csv
  - online_step_metrics.csv
  - online_episode_summary.csv
  - summary.json
  - plots/*.png (loss, reward, cache_hit, demand_coverage vs global_step)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _default_output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "online_learn"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _parse_json_field(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _collect_runs(runs_dir: Path, experiment_id: str) -> list[Path]:
    base = runs_dir / experiment_id
    if not base.is_dir():
        return []
    return [
        child
        for child in sorted(base.iterdir())
        if child.is_dir() and (child / "configs" / "env.json").is_file()
    ]


def _tier_from_experiment_id(experiment_id: str) -> int | None:
    m = re.search(r"_c(\d+)$", experiment_id.strip())
    return int(m.group(1)) if m else None


def _load_online_loss_rows(run_dir: Path, experiment_id: str) -> list[dict[str, Any]]:
    log_path = run_dir / "metrics" / "online_learn_log.json"
    if not log_path.is_file():
        return []
    try:
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(payload, dict):
        return []
    rows: list[dict[str, Any]] = []
    for item in payload.get("history") or []:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "experiment_id": experiment_id,
                "run_id": run_dir.name,
                "tier": _tier_from_experiment_id(experiment_id),
                "online_update_idx": item.get("online_update_idx"),
                "experience_step": item.get("experience_step"),
                "loss": item.get("loss"),
                "batch_n": item.get("batch_n"),
                "buffer_len": item.get("buffer_len"),
            }
        )
    return rows


def _episode_csv_paths(run_dir: Path) -> list[Path]:
    episodes_dir = run_dir / "metrics" / "episodes"
    if not episodes_dir.is_dir():
        return []
    return sorted(episodes_dir.glob("episode_*.csv"))


def _step_rows_from_episode_csv(
    csv_path: Path,
    *,
    experiment_id: str,
    run_id: str,
    global_step_offset: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    step_groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep_id = str(row.get("episode_id") or "")
            try:
                step = int(row.get("step") or 0)
            except (TypeError, ValueError):
                continue
            metrics = _parse_json_field(row.get("metrics_json"))
            try:
                reward = float(row.get("reward"))
            except (TypeError, ValueError):
                reward = None
            cache_hit = metrics.get("cache_hit")
            demand_ok = metrics.get("selected_is_allowed_by_controller")
            step_groups[(ep_id, step)].append(
                {
                    "reward": reward,
                    "cache_hit": cache_hit,
                    "demand_ok": demand_ok,
                }
            )

    max_step = 0
    for (ep_id, step), items in sorted(step_groups.items(), key=lambda x: (x[0][0], x[0][1])):
        max_step = max(max_step, step)
        rewards = [x["reward"] for x in items if x["reward"] is not None]
        hits = [x["cache_hit"] for x in items if isinstance(x["cache_hit"], bool)]
        demand = [x["demand_ok"] for x in items if isinstance(x["demand_ok"], bool)]
        reward_avg = sum(rewards) / len(rewards) if rewards else None
        cache_hit_rate = sum(1 for h in hits if h) / len(hits) if hits else None
        demand_coverage = sum(1 for d in demand if d) / len(demand) if demand else None
        global_step = global_step_offset + step
        rows.append(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "tier": _tier_from_experiment_id(experiment_id),
                "episode_id": ep_id,
                "step": step,
                "global_step": global_step,
                "reward_avg": reward_avg,
                "cache_hit_rate": cache_hit_rate,
                "demand_coverage": demand_coverage,
                "client_rows": len(items),
            }
        )
    return rows, max_step


def _episode_summary_rows(run_dir: Path, experiment_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted((run_dir / "metrics" / "episodes").glob("episode_*_summary.json")):
        try:
            ep = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(ep, dict):
            continue
        rows.append(
            {
                "experiment_id": experiment_id,
                "run_id": run_dir.name,
                "tier": _tier_from_experiment_id(experiment_id),
                "episode_id": ep.get("episode_id"),
                "phase": ep.get("phase"),
                "trace_id": ep.get("trace_id"),
                "steps": ep.get("steps"),
                "reward_avg": ep.get("reward_avg"),
                "qoe_avg": ep.get("qoe_avg"),
                "cost_avg": ep.get("cost_avg"),
                "cost_raw_sum": ep.get("cost_raw_sum"),
                "total_rebuffer_s": ep.get("total_rebuffer_s"),
            }
        )
    return rows


def build_online_learn_report(runs_dir: Path) -> dict[str, Any]:
    loss_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    runs_without_loss_log: list[str] = []

    for tier in (1, 2, 5):
        experiment_id = f"optimized_ppo_online_train_c{tier}"
        for run_dir in _collect_runs(runs_dir, experiment_id):
            loss_part = _load_online_loss_rows(run_dir, experiment_id)
            if not loss_part:
                runs_without_loss_log.append(f"{experiment_id}/{run_dir.name}")
            loss_rows.extend(loss_part)
            episode_rows.extend(_episode_summary_rows(run_dir, experiment_id))

            offset = 0
            for csv_path in _episode_csv_paths(run_dir):
                part, max_step = _step_rows_from_episode_csv(
                    csv_path,
                    experiment_id=experiment_id,
                    run_id=run_dir.name,
                    global_step_offset=offset,
                )
                step_rows.extend(part)
                offset += max_step

    return {
        "loss_rows": loss_rows,
        "step_rows": step_rows,
        "episode_rows": episode_rows,
        "runs_without_loss_log": runs_without_loss_log,
        "summary": {
            "loss_points": len(loss_rows),
            "step_points": len(step_rows),
            "episode_summaries": len(episode_rows),
            "runs_without_loss_log": len(runs_without_loss_log),
        },
    }


def _mean_by_key(rows: list[dict[str, Any]], key: str, value_key: str) -> list[tuple[Any, float]]:
    buckets: dict[Any, list[float]] = defaultdict(list)
    for row in rows:
        k = row.get(key)
        v = row.get(value_key)
        if k is None or v is None:
            continue
        try:
            buckets[k].append(float(v))
        except (TypeError, ValueError):
            continue
    out: list[tuple[Any, float]] = []
    for k in sorted(buckets.keys()):
        vals = buckets[k]
        out.append((k, sum(vals) / len(vals)))
    return out


def _plot_series(
    out_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[tuple[str, list[tuple[Any, float]], str]],
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, points, color in series:
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.plot(xs, ys, label=label, color=color, linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def materialize_online_learn_curves(
    *,
    runs_dir: Path,
    out_dir: Path,
    warnings: list[str],
    no_plots: bool = False,
) -> dict[str, Any]:
    report = build_online_learn_report(runs_dir)
    loss_rows = report["loss_rows"]
    step_rows = report["step_rows"]
    episode_rows = report["episode_rows"]

    if not step_rows and not loss_rows:
        warnings.append(
            "online_learn: no optimized_ppo_online_train_c* episode CSVs or online_learn_log.json found"
        )

    if report["runs_without_loss_log"]:
        warnings.append(
            "online_learn: missing online_learn_log.json for "
            f"{len(report['runs_without_loss_log'])} runs "
            "(re-run online_train with rebuilt api-controller to capture BC loss)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / "online_bc_loss_curve.csv",
        loss_rows,
        [
            "experiment_id",
            "run_id",
            "tier",
            "online_update_idx",
            "experience_step",
            "loss",
            "batch_n",
            "buffer_len",
        ],
    )
    _write_csv(
        out_dir / "online_step_metrics.csv",
        step_rows,
        [
            "experiment_id",
            "run_id",
            "tier",
            "episode_id",
            "step",
            "global_step",
            "reward_avg",
            "cache_hit_rate",
            "demand_coverage",
            "client_rows",
        ],
    )
    _write_csv(
        out_dir / "online_episode_summary.csv",
        episode_rows,
        [
            "experiment_id",
            "run_id",
            "tier",
            "episode_id",
            "phase",
            "trace_id",
            "steps",
            "reward_avg",
            "qoe_avg",
            "cost_avg",
            "cost_raw_sum",
            "total_rebuffer_s",
        ],
    )

    summary = dict(report["summary"])
    plot_paths: list[str] = []
    if not no_plots:
        plots_dir = out_dir / "plots"
        tier_colors = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c"}
        for tier in (1, 2, 5):
            tier_loss = [r for r in loss_rows if r.get("tier") == tier]
            if tier_loss:
                points = _mean_by_key(tier_loss, "experience_step", "loss")
                p = _plot_series(
                    plots_dir / f"loss_vs_step_c{tier}.png",
                    title=f"Online BC loss vs experience step (c{tier})",
                    xlabel="experience_step",
                    ylabel="loss",
                    series=[(f"c{tier}", points, tier_colors[tier])],
                )
                if p:
                    plot_paths.append(p)

            tier_steps = [r for r in step_rows if r.get("tier") == tier]
            for metric, ylab, fname in (
                ("reward_avg", "reward (mean per step)", "reward_vs_global_step"),
                ("cache_hit_rate", "cache hit rate", "cache_hit_vs_global_step"),
                ("demand_coverage", "demand coverage", "demand_coverage_vs_global_step"),
            ):
                points = _mean_by_key(tier_steps, "global_step", metric)
                if not points:
                    continue
                p = _plot_series(
                    plots_dir / f"{fname}_c{tier}.png",
                    title=f"{ylab} vs global step (c{tier})",
                    xlabel="global_step",
                    ylabel=ylab,
                    series=[(f"c{tier}", points, tier_colors[tier])],
                )
                if p:
                    plot_paths.append(p)

        # Episode-level reward across the 10 train episodes
        ep_by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in episode_rows:
            tier = row.get("tier")
            if tier is not None:
                ep_by_tier[int(tier)].append(row)
        for tier, rows in ep_by_tier.items():
            points = _mean_by_key(rows, "episode_id", "reward_avg")
            p = _plot_series(
                plots_dir / f"reward_vs_episode_c{tier}.png",
                title=f"Episode reward vs episode id (c{tier})",
                xlabel="episode_id",
                ylabel="reward_avg",
                series=[(f"c{tier}", points, tier_colors.get(tier, "#333333"))],
            )
            if p:
                plot_paths.append(p)

    summary["plot_paths"] = plot_paths
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "loss_rows": len(loss_rows),
        "step_rows": len(step_rows),
        "episode_rows": len(episode_rows),
        "plot_paths": plot_paths,
        "summary_path": str(summary_path),
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Online PPO train dynamics from framework runs/.")
    parser.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    parser.add_argument("--output-dir", type=Path, default=_default_output_dir())
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    warnings: list[str] = []
    meta = materialize_online_learn_curves(
        runs_dir=args.runs_dir.resolve(),
        out_dir=args.output_dir.resolve(),
        warnings=warnings,
        no_plots=args.no_plots,
    )
    print(f"OK: online_bc_loss_curve.csv rows={meta['loss_rows']}")
    print(f"OK: online_step_metrics.csv rows={meta['step_rows']}")
    print(f"OK: online_episode_summary.csv rows={meta['episode_rows']}")
    print(f"OK: {meta['summary_path']}")
    for p in meta.get("plot_paths") or []:
        print(f"OK: plot {p}")
    if warnings:
        for w in warnings:
            print(f"WARN: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
