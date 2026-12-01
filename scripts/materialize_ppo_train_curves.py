#!/usr/bin/env python3
"""
PPO update history of the RL runs (optimized_rl_c*, optimized_rl_nogate_c*, scale_/mobility_optimized_rl_*).

Reads <run>/metrics/ppo_train_log.json (written by the api-controller while training in the
emulator, phase=train only) and writes, under outputs/ppo_train/:
  - ppo_update_history.csv: one row per PPO update (mean node reward, policy/value loss, entropy, KL, clip fraction)
  - summary.json: per run, first/last-update means so a flat curve is visible at a glance
  - plots/<metric>_by_update.png (optional)

The curve is a diagnostic of training, not a result: reward rises only if the policy learned, and a
flat reward with entropy near log(C(6,<=K)) means it did not.

Usage (from analytics-experiments repo root):
  python scripts/materialize_ppo_train_curves.py --runs-dir ../mec-streaming-framework/runs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

RL_EXPERIMENT_GLOBS = (
    "optimized_rl_c*",
    "optimized_rl_nogate_c*",
    "scale_optimized_rl_*",
    "mobility_optimized_rl_*",
)
STAT_KEYS = ("mean_node_reward", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
HISTORY_FIELDS = [
    "experiment_id",
    "run_id",
    "update_idx",
    "n_decisions",
    *STAT_KEYS,
]


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _default_out_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs" / "ppo_train"


def load_ppo_history(runs_dir: Path) -> list[dict[str, Any]]:
    """One row per PPO update across every RL run found under runs_dir."""
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for pattern in RL_EXPERIMENT_GLOBS:
        for exp_dir in sorted(runs_dir.glob(pattern)):
            if not exp_dir.is_dir() or exp_dir in seen:
                continue
            seen.add(exp_dir)
            for run_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
                log = run_dir / "metrics" / "ppo_train_log.json"
                if not log.is_file():
                    continue
                try:
                    payload = json.loads(log.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                history = payload.get("history") if isinstance(payload, dict) else None
                if not isinstance(history, list):
                    continue
                for item in history:
                    if not isinstance(item, dict):
                        continue
                    rows.append(
                        {
                            "experiment_id": exp_dir.name,
                            "run_id": run_dir.name,
                            "update_idx": item.get("update_idx"),
                            "n_decisions": item.get("n_decisions"),
                            **{k: item.get(k) for k in STAT_KEYS},
                        }
                    )
    return rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _run_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_run.setdefault((r["experiment_id"], r["run_id"]), []).append(r)
    out: list[dict[str, Any]] = []
    for (exp, run), items in sorted(by_run.items()):
        items = sorted(items, key=lambda r: int(r["update_idx"] or 0))
        k = max(1, len(items) // 4)
        first, last = items[:k], items[-k:]

        def avg(sub: list[dict[str, Any]], key: str) -> float | None:
            return _mean([float(r[key]) for r in sub if r.get(key) is not None])

        out.append(
            {
                "experiment_id": exp,
                "run_id": run,
                "updates": len(items),
                "reward_first_quarter": avg(first, "mean_node_reward"),
                "reward_last_quarter": avg(last, "mean_node_reward"),
                "entropy_first_quarter": avg(first, "entropy"),
                "entropy_last_quarter": avg(last, "entropy"),
            }
        )
    return out


def _plot(rows: list[dict[str, Any]], metric: str, out_path: Path) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    series: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        if r.get(metric) is None or r.get("update_idx") is None:
            continue
        series.setdefault(f"{r['experiment_id']}/{r['run_id'][-8:]}", []).append(
            (int(r["update_idx"]), float(r[metric]))
        )
    if not series:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, pts in sorted(series.items()):
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, linewidth=1.2)
    ax.set_xlabel("Atualização PPO")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} por atualização do PPO (phase=train)")
    ax.grid(True, alpha=0.3)
    if len(series) <= 12:
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def materialize_ppo_train_curves(
    *,
    runs_dir: Path,
    out_dir: Path,
    warnings: list[str],
    no_plots: bool = False,
) -> dict[str, Any]:
    rows = load_ppo_history(runs_dir)
    if not rows:
        warnings.append("ppo_train: no <run>/metrics/ppo_train_log.json found under RL experiments")
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "ppo_update_history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = _run_summary(rows)
    (out_dir / "summary.json").write_text(
        json.dumps({"runs": summary}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_paths: list[str] = []
    if not no_plots:
        for metric in ("mean_node_reward", "entropy", "value_loss"):
            p = _plot(rows, metric, out_dir / "plots" / f"{metric}_by_update.png")
            if p:
                plot_paths.append(p)
    return {"history_rows": len(rows), "runs": len(summary), "plot_paths": plot_paths}


def main() -> int:
    parser = argparse.ArgumentParser(description="PPO update history from RL runs.")
    parser.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    parser.add_argument("--output-dir", type=Path, default=_default_out_dir())
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    warnings: list[str] = []
    meta = materialize_ppo_train_curves(
        runs_dir=args.runs_dir.resolve(),
        out_dir=args.output_dir.resolve(),
        warnings=warnings,
        no_plots=args.no_plots,
    )
    for w in warnings:
        print(f"WARN: {w}", file=sys.stderr)
    if meta:
        print(f"OK: ppo_update_history.csv rows={meta['history_rows']} runs={meta['runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
