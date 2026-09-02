#!/usr/bin/env python3
"""
Materialize QoECost for mobility n1 (1 client, minimal handoff).

Separate panel from n10 SData script — offline control + online opt-in on same route.

Usage (from analytics-experiments/):
  python scripts/materialize_mobility_n1.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --output-dir outputs/mobility_n1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError as e:  # pragma: no cover
    print("pandas is required: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from e

MOBILITY_N1_IDS = frozenset(
    {
        "mobility_optimized_ppo_n1",
        "mobility_optimized_ppo_online_train_n1",
        "mobility_optimized_ppo_online_n1",
    }
)

PHASE_BOUNDS = [
    ("A_baseline", 1, 19),
    ("B_move", 20, 20),
    ("F_post", 21, 10_000_000),
]


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def mode_for_exp(experiment_id: str) -> str:
    if experiment_id.endswith("_online_train_n1") or experiment_id.endswith("_online_n1"):
        return "optimized_ppo_online"
    if experiment_id.endswith("_ppo_n1"):
        return "optimized_ppo"
    return "unknown"


def phase_for_step(step: int) -> str:
    for name, lo, hi in PHASE_BOUNDS:
        if lo <= step <= hi:
            return name
    return "F_post"


def _parse_json_cell(raw: Any) -> dict[str, Any] | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    try:
        obj = json.loads(str(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def rows_from_episode_csv(path: Path) -> list[dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        try:
            step_i = int(row.get("step"))
        except (TypeError, ValueError):
            continue
        metrics = _parse_json_cell(row.get("metrics")) or {}
        reward_terms = _parse_json_cell(row.get("reward_terms")) or {}
        reward = row.get("reward")
        qoe = reward_terms.get("qoe")
        cost = reward_terms.get("cost")
        out.append(
            {
                "step": step_i,
                "phase": phase_for_step(step_i),
                "reward": reward,
                "qoe": qoe,
                "cost": cost,
                "rebuffer_s": metrics.get("rebuffer_s"),
                "run_id": path.parent.parent.parent.name,
            }
        )
    return out


def collect_rows(runs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for exp_id in MOBILITY_N1_IDS:
        exp_dir = runs_dir / exp_id
        if not exp_dir.is_dir():
            continue
        for run_dir in sorted(exp_dir.iterdir()):
            if not run_dir.is_dir() or not (run_dir / "configs" / "env.json").is_file():
                continue
            ep_dir = run_dir / "metrics" / "episodes"
            if not ep_dir.is_dir():
                continue
            for csv_path in sorted(ep_dir.glob("episode_*.csv")):
                for r in rows_from_episode_csv(csv_path):
                    r["experiment_id"] = exp_id
                    r["mode"] = mode_for_exp(exp_id)
                    by_exp[exp_id].append(r)
    return by_exp


def materialize(runs_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_exp = collect_rows(runs_dir)
    by_phase: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    for exp_id in sorted(MOBILITY_N1_IDS):
        rows = by_exp.get(exp_id, [])
        phase_acc: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if r.get("reward") is not None:
                phase_acc[str(r["phase"])].append(float(r["reward"]))
        for phase, vals in sorted(phase_acc.items()):
            by_phase.append(
                {
                    "experiment_id": exp_id,
                    "mode": mode_for_exp(exp_id),
                    "phase": phase,
                    "reward_mean": sum(vals) / len(vals) if vals else "",
                    "reward_n": len(vals),
                }
            )
        agg_path = runs_dir / exp_id / "aggregate.json"
        reward_avg = ""
        if agg_path.is_file():
            try:
                agg = json.loads(agg_path.read_text(encoding="utf-8"))
                m = agg.get("metrics", {}).get("reward_avg", {})
                if isinstance(m, dict):
                    reward_avg = m.get("mean", "")
            except (json.JSONDecodeError, OSError):
                pass
        summary.append(
            {
                "experiment_id": exp_id,
                "mode": mode_for_exp(exp_id),
                "reward_avg_mean": reward_avg,
                "step_rows": len(rows),
            }
        )

    def _write(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write(output_dir / "summary_by_phase.csv", by_phase)
    _write(output_dir / "summary_by_experiment.csv", summary)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "experiments": sorted(by_exp.keys()),
        "phase_bounds": PHASE_BOUNDS,
        "note": "n1 panel separate from mobility_n10 SData phases",
    }
    (output_dir / "materialize_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize mobility n1 QoECost tables.")
    parser.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "mobility_n1",
    )
    args = parser.parse_args(argv)
    meta = materialize(args.runs_dir.resolve(), args.output_dir.resolve())
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
