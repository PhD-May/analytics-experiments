#!/usr/bin/env python3
"""
Materialize QoECost for the mobility campaign (mobility_*_n10).

Reads experiences from Mongo (via docker compose mongosh) and/or optional
episode_*.csv under runs/. Writes summary_by_phase.csv and qoecost_by_step.csv.

Usage (from analytics-experiments/):
  python scripts/materialize_mobility_n10.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --output-dir outputs/mobility_n10 \\
    --framework-dir ../mec-streaming-framework
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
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

MOBILITY_EXP_RE = re.compile(
    r"^mobility_(full_mec|cloud_only|optimized_dummy|optimized_ppo|optimized_ppo_online(?:_train)?)_n10$"
)

PHASE_BOUNDS = [
    ("A_baseline", 1, 19),
    ("B_move", 20, 23),
    ("C_leave", 30, 31),
    ("D_enter", 40, 41),
    ("E_cross_move", 50, 51),
    ("F_post", 52, 10_000_000),
]


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _default_framework_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework").resolve()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return raw if isinstance(raw, dict) else None


def cache_mode_for_exp(experiment_id: str) -> str:
    m = MOBILITY_EXP_RE.match(experiment_id)
    if not m:
        return "unknown"
    label = m.group(1)
    if label.startswith("optimized_ppo_online"):
        return "optimized_ppo_online"
    if label == "optimized_ppo":
        return "optimized_ppo"
    if label == "optimized_dummy":
        return "optimized_dummy"
    return label


def phase_for_step(step: int) -> str:
    for name, lo, hi in PHASE_BOUNDS:
        if lo <= step <= hi:
            return name
    if step < 1:
        return "pre"
    return "F_post"


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if isinstance(f, float) and math.isnan(f):
        return None
    return f


def _safe_get(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _parse_json_cell(raw: Any) -> dict[str, Any] | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    try:
        obj = json.loads(str(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def row_from_mongo_doc(doc: dict[str, Any]) -> dict[str, Any] | None:
    parsed = doc.get("parsed") if isinstance(doc.get("parsed"), dict) else {}
    step = doc.get("step")
    if step is None:
        step = parsed.get("step")
    try:
        step_i = int(step)
    except (TypeError, ValueError):
        return None
    reward = _to_float(_safe_get(parsed, "transition.reward"))
    qoe = _to_float(_safe_get(parsed, "reward_terms.qoe"))
    cost = _to_float(_safe_get(parsed, "reward_terms.cost"))
    cost_raw = _to_float(_safe_get(parsed, "reward_terms.cost_raw"))
    rebuffer = _to_float(_safe_get(parsed, "metrics.rebuffer_s"))
    if rebuffer is None:
        rb_ms = _to_float(_safe_get(parsed, "metrics.rebuffer_ms"))
        if rb_ms is not None:
            rebuffer = rb_ms / 1000.0
    cache_hit = _safe_get(parsed, "metrics.cache_hit")
    latency = _to_float(_safe_get(parsed, "metrics.latency_ms"))
    return {
        "step": step_i,
        "phase": phase_for_step(step_i),
        "reward": reward,
        "qoe": qoe,
        "cost": cost,
        "cost_raw": cost_raw,
        "rebuffer_s": rebuffer,
        "cache_hit": cache_hit,
        "latency_ms": latency,
        "node_id": doc.get("node_id") or parsed.get("node_id"),
        "client_id": doc.get("client_id") or parsed.get("client_id"),
        "run_id": parsed.get("run_id") or doc.get("run_id"),
        "episode_id": parsed.get("episode_id"),
    }


def fetch_mongo_docs_via_docker(framework_dir: Path) -> list[dict[str, Any]]:
    """Dump mobility experiences via mongosh inside the compose mongo service."""
    js = r"""
const cursor = db.experiences.find(
  {experiment_id: /^mobility_.*_n10$/},
  {_id:0, experiment_id:1, run_id:1, node_id:1, client_id:1, step:1, parsed:1}
);
while (cursor.hasNext()) {
  const d = cursor.next();
  if (!d.experiment_id && d.parsed && d.parsed.experiment_id) {
    d.experiment_id = d.parsed.experiment_id;
  }
  if (!d.run_id && d.parsed && d.parsed.run_id) {
    d.run_id = d.parsed.run_id;
  }
  print(EJSON.stringify(d));
}
"""
    cmd = [
        "docker",
        "compose",
        "exec",
        "-T",
        "mongo",
        "mongosh",
        "--quiet",
        "-u",
        os.environ.get("MONGO_USER", "root"),
        "-p",
        os.environ.get("MONGO_PASS", "root"),
        "--authenticationDatabase",
        "admin",
        os.environ.get("MONGO_DB", "framework"),
        "--eval",
        js,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(framework_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        raise RuntimeError(f"mongosh dump failed rc={proc.returncode}")
    out: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def rows_from_episode_csv(path: Path) -> list[dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        step = row.get("step")
        try:
            step_i = int(step)
        except (TypeError, ValueError):
            continue
        metrics = _parse_json_cell(row.get("metrics")) or {}
        reward_terms = _parse_json_cell(row.get("reward_terms")) or {}
        ids = _parse_json_cell(row.get("ids")) or {}
        reward = _to_float(row.get("reward"))
        if reward is None:
            reward = _to_float(metrics.get("reward"))
        qoe = _to_float(reward_terms.get("qoe"))
        if qoe is None:
            qoe = _to_float(metrics.get("qoe"))
        cost = _to_float(reward_terms.get("cost"))
        cost_raw = _to_float(metrics.get("cost_raw"))
        rebuffer = _to_float(metrics.get("rebuffer_s"))
        out.append(
            {
                "step": step_i,
                "phase": phase_for_step(step_i),
                "reward": reward,
                "qoe": qoe,
                "cost": cost,
                "cost_raw": cost_raw,
                "rebuffer_s": rebuffer,
                "cache_hit": metrics.get("cache_hit"),
                "latency_ms": _to_float(metrics.get("latency_ms")),
                "node_id": ids.get("node_id") or row.get("node_id"),
                "client_id": ids.get("client_id") or row.get("client_id"),
                "run_id": path.parent.parent.parent.name,
                "episode_id": path.stem,
            }
        )
    return out


def collect_csv_rows(runs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for exp_dir in sorted(runs_dir.iterdir()):
        if not exp_dir.is_dir() or not MOBILITY_EXP_RE.match(exp_dir.name):
            continue
        for run_dir in sorted(exp_dir.iterdir()):
            if not run_dir.is_dir() or not (run_dir / "configs" / "env.json").is_file():
                continue
            ep_dir = run_dir / "metrics" / "episodes"
            if not ep_dir.is_dir():
                continue
            for csv_path in sorted(ep_dir.glob("episode_*.csv")):
                for r in rows_from_episode_csv(csv_path):
                    r["experiment_id"] = exp_dir.name
                    r["cache_mode"] = cache_mode_for_exp(exp_dir.name)
                    by_exp[exp_dir.name].append(r)
    return by_exp


def collect_mongo_rows(framework_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    docs = fetch_mongo_docs_via_docker(framework_dir)
    for doc in docs:
        exp_id = str(doc.get("experiment_id") or "")
        if not MOBILITY_EXP_RE.match(exp_id):
            parsed = doc.get("parsed") if isinstance(doc.get("parsed"), dict) else {}
            exp_id = str(parsed.get("experiment_id") or "")
        if not MOBILITY_EXP_RE.match(exp_id):
            continue
        row = row_from_mongo_doc(doc)
        if row is None:
            continue
        row["experiment_id"] = exp_id
        row["cache_mode"] = cache_mode_for_exp(exp_id)
        by_exp[exp_id].append(row)
    return by_exp


def materialize(
    runs_dir: Path,
    output_dir: Path,
    *,
    framework_dir: Path,
    prefer_mongo: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source = "none"
    by_exp: dict[str, list[dict[str, Any]]] = {}
    if prefer_mongo:
        try:
            by_exp = collect_mongo_rows(framework_dir)
            if any(by_exp.values()):
                source = "mongo"
        except Exception as exc:
            print(f"[materialize] WARN mongo dump failed: {exc}", file=sys.stderr)
    if not any(by_exp.values()):
        by_exp = collect_csv_rows(runs_dir)
        if any(by_exp.values()):
            source = "episode_csv"

    by_phase_rows: list[dict[str, Any]] = []
    by_step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    exp_dirs = sorted(
        d for d in runs_dir.iterdir() if d.is_dir() and MOBILITY_EXP_RE.match(d.name)
    )
    for exp_dir in exp_dirs:
        experiment_id = exp_dir.name
        cache_mode = cache_mode_for_exp(experiment_id)
        rows = by_exp.get(experiment_id, [])
        phase_acc: dict[str, list[float]] = defaultdict(list)
        total_reward: list[float] = []
        for r in rows:
            by_step_rows.append(dict(r))
            if r.get("reward") is not None:
                phase_acc[str(r["phase"])].append(float(r["reward"]))
                total_reward.append(float(r["reward"]))

        for phase, vals in sorted(phase_acc.items()):
            by_phase_rows.append(
                {
                    "experiment_id": experiment_id,
                    "cache_mode": cache_mode,
                    "phase": phase,
                    "reward_mean": sum(vals) / len(vals) if vals else "",
                    "reward_n": len(vals),
                    "reward_min": min(vals) if vals else "",
                    "reward_max": max(vals) if vals else "",
                }
            )

        agg = _load_json(exp_dir / "aggregate.json") or {}
        metrics = agg.get("metrics") if isinstance(agg.get("metrics"), dict) else {}
        run_count = sum(
            1
            for d in exp_dir.iterdir()
            if d.is_dir() and (d / "configs" / "env.json").is_file()
        )
        summary_rows.append(
            {
                "experiment_id": experiment_id,
                "cache_mode": cache_mode,
                "runs": run_count,
                "repetitions_found": agg.get("repetitions_found", ""),
                "reward_avg_mean": (metrics.get("reward_avg") or {}).get("mean", "")
                if isinstance(metrics.get("reward_avg"), dict)
                else "",
                "qoe_avg_mean": (metrics.get("qoe_avg") or {}).get("mean", "")
                if isinstance(metrics.get("qoe_avg"), dict)
                else "",
                "experiences_count_mean": (metrics.get("experiences_count") or {}).get("mean", "")
                if isinstance(metrics.get("experiences_count"), dict)
                else "",
                "reward_step_mean": (sum(total_reward) / len(total_reward)) if total_reward else "",
                "reward_step_n": len(total_reward),
            }
        )

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        keys = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    by_phase_path = output_dir / "summary_by_phase.csv"
    by_step_path = output_dir / "qoecost_by_step.csv"
    summary_path = output_dir / "summary_by_experiment.csv"
    meta_path = output_dir / "materialize_meta.json"
    _write_csv(by_phase_path, by_phase_rows)
    _write_csv(by_step_path, by_step_rows)
    _write_csv(summary_path, summary_rows)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "source": source,
        "experiments": [d.name for d in exp_dirs],
        "outputs": [str(by_phase_path), str(by_step_path), str(summary_path)],
        "phase_bounds": PHASE_BOUNDS,
        "step_rows": len(by_step_rows),
        "phase_rows": len(by_phase_rows),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize mobility_n10 QoECost tables.")
    parser.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "mobility_n10",
    )
    parser.add_argument("--framework-dir", type=Path, default=_default_framework_dir())
    parser.add_argument("--no-mongo", action="store_true", help="Skip Mongo dump; use episode CSVs only")
    args = parser.parse_args(argv)
    meta = materialize(
        args.runs_dir.resolve(),
        args.output_dir.resolve(),
        framework_dir=args.framework_dir.resolve(),
        prefer_mongo=not bool(args.no_mongo),
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
