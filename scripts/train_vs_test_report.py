#!/usr/bin/env python3
"""
Train collect vs val eval report for optimized PPO pipeline.

Reads optimized_dummy_* / optimized_ppo_* runs, training logs, and trace split manifest.
Writes CSVs + summary.json under outputs/train_vs_test/ (via materialize_experiment_tables.py).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _default_manifest_path(runs_dir: Path | None = None) -> Path:
    base = runs_dir.parent if runs_dir is not None else _default_runs_dir().parent
    return (base / "experiments" / "trace_split_manifest.json").resolve()


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _load_episodes_index(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics" / "episodes_index.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        eps = data.get("episodes") if isinstance(data, dict) else None
        if isinstance(eps, list):
            return [e for e in eps if isinstance(e, dict)]
    episodes_dir = run_dir / "metrics" / "episodes"
    if not episodes_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for summary_path in sorted(episodes_dir.glob("episode_*_summary.json")):
        try:
            row = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(row, dict):
                out.append(row)
        except Exception:
            continue
    return out


def _collect_runs(runs_dir: Path, experiment_prefix: str) -> list[Path]:
    base = runs_dir / experiment_prefix
    if not base.is_dir():
        return []
    return [
        child
        for child in sorted(base.iterdir())
        if child.is_dir() and (child / "configs" / "env.json").is_file()
    ]


def _rows_from_runs(
    *,
    runs: list[Path],
    experiment_id: str,
    default_phase: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in runs:
        for ep in _load_episodes_index(run_dir):
            phase = str(ep.get("phase") or default_phase)
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "run_id": run_dir.name,
                    "episode_id": ep.get("episode_id"),
                    "phase": phase,
                    "trace_id": ep.get("trace_id"),
                    "steps": ep.get("steps"),
                    "reward_avg": ep.get("reward_avg"),
                    "qoe_avg": ep.get("qoe_avg"),
                    "cost_avg": ep.get("cost_avg"),
                    "cost_raw_sum": ep.get("cost_raw_sum"),
                    "bytes_cloud_sum": ep.get("bytes_cloud_sum"),
                    "total_rebuffer_s": ep.get("total_rebuffer_s"),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _load_training_logs(artifacts_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in ("training_log_c*.json", "policy_c*.pt.training_log.json"):
        for path in sorted(artifacts_dir.glob(pattern)):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            policy = str(payload.get("policy_path") or path)
            for item in payload.get("history") or []:
                if not isinstance(item, dict):
                    continue
                rows.append(
                    {
                        "policy_path": policy,
                        "epoch": item.get("epoch"),
                        "loss": item.get("loss"),
                        "n_samples": item.get("n_samples"),
                    }
                )
    return rows


def _load_manifest_trace_ids(manifest_path: Path, *, key: str) -> list[str]:
    if not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    raw = data.get(key) if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return []
    return sorted({str(t).strip() for t in raw if str(t).strip()})


def _trace_id_set(rows: list[dict[str, Any]], *, phase: str) -> set[str]:
    out: set[str] = set()
    for r in rows:
        if str(r.get("phase") or "") != phase:
            continue
        tid = r.get("trace_id")
        if tid is not None and str(tid).strip():
            out.add(str(tid).strip())
    return out


def phase_coverage_rows(
    episode_rows: list[dict[str, Any]],
    *,
    phase: str,
    expected_ids: list[str],
    field_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected_set = set(expected_ids)
    expected_count = len(expected_set)
    prefix = str(field_prefix)

    run_keys = sorted({(str(r.get("experiment_id")), str(r.get("run_id"))) for r in episode_rows})
    coverage_rows: list[dict[str, Any]] = []
    all_seen: set[str] = set()

    for experiment_id, run_id in run_keys:
        run_eps = [
            r
            for r in episode_rows
            if str(r.get("experiment_id")) == experiment_id and str(r.get("run_id")) == run_id
        ]
        seen = _trace_id_set(run_eps, phase=phase)
        if not seen and phase == "val" and not any(str(r.get("phase") or "") == "val" for r in run_eps):
            continue
        if not seen and phase == "train" and not any(str(r.get("phase") or "") == "train" for r in run_eps):
            continue
        all_seen |= seen
        missing = sorted(expected_set - seen) if expected_set else []
        unique_count = len(seen)
        ratio = float(unique_count) / float(expected_count) if expected_count > 0 else None
        coverage_rows.append(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "phase": phase,
                f"expected_{prefix}_traces": expected_count,
                f"unique_{prefix}_traces_seen": unique_count,
                f"{prefix}_coverage_ratio": ratio,
                f"missing_{prefix}_trace_count": len(missing),
                f"missing_{prefix}_trace_ids": ";".join(missing),
            }
        )

    global_missing = sorted(expected_set - all_seen) if expected_set else []
    global_unique = len(all_seen)
    global_ratio = float(global_unique) / float(expected_count) if expected_count > 0 else None
    summary_coverage = {
        f"expected_{prefix}_traces": expected_count,
        f"unique_{prefix}_traces_seen": global_unique,
        f"{prefix}_coverage_ratio": global_ratio,
        f"missing_{prefix}_trace_count": len(global_missing),
        f"missing_{prefix}_trace_ids": global_missing,
    }
    return coverage_rows, summary_coverage


def _coverage_rows(
    episode_rows: list[dict[str, Any]],
    *,
    expected_train_ids: list[str],
    expected_val_ids: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_rows, train_summary = phase_coverage_rows(
        episode_rows,
        phase="train",
        expected_ids=expected_train_ids,
        field_prefix="train",
    )
    val_rows, val_summary = phase_coverage_rows(
        episode_rows,
        phase="val",
        expected_ids=expected_val_ids,
        field_prefix="val",
    )
    return train_rows + val_rows, {**train_summary, **val_summary}


def build_train_vs_test_report(
    *,
    runs_dir: Path,
    artifacts_dir: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    episode_rows: list[dict[str, Any]] = []
    for n in (1, 2, 5):
        dummy_id = f"optimized_dummy_c{n}"
        ppo_id = f"optimized_ppo_c{n}"
        episode_rows.extend(
            _rows_from_runs(
                runs=_collect_runs(runs_dir, dummy_id),
                experiment_id=dummy_id,
                default_phase="train",
            )
        )
        episode_rows.extend(
            _rows_from_runs(
                runs=_collect_runs(runs_dir, ppo_id),
                experiment_id=ppo_id,
                default_phase="val",
            )
        )

    train_qoe = [
        float(r["qoe_avg"])
        for r in episode_rows
        if r.get("phase") == "train" and r.get("qoe_avg") is not None
    ]
    val_qoe = [
        float(r["qoe_avg"])
        for r in episode_rows
        if r.get("phase") == "val" and r.get("qoe_avg") is not None
    ]
    train_cost = [
        float(r["cost_raw_sum"])
        for r in episode_rows
        if r.get("phase") == "train" and r.get("cost_raw_sum") is not None
    ]
    val_cost = [
        float(r["cost_raw_sum"])
        for r in episode_rows
        if r.get("phase") == "val" and r.get("cost_raw_sum") is not None
    ]

    training_rows = _load_training_logs(artifacts_dir)
    expected_train_ids = _load_manifest_trace_ids(manifest_path, key="train_trace_ids")
    expected_val_ids = _load_manifest_trace_ids(manifest_path, key="val_trace_ids")
    coverage_rows, coverage_summary = _coverage_rows(
        episode_rows,
        expected_train_ids=expected_train_ids,
        expected_val_ids=expected_val_ids,
    )
    return {
        "episode_rows": episode_rows,
        "training_rows": training_rows,
        "coverage_rows": coverage_rows,
        "summary": {
            "episodes_total": len(episode_rows),
            "episodes_train": sum(1 for r in episode_rows if r.get("phase") == "train"),
            "episodes_val": sum(1 for r in episode_rows if r.get("phase") == "val"),
            "qoe_avg_train": _mean(train_qoe),
            "qoe_avg_val": _mean(val_qoe),
            "cost_raw_avg_train": _mean(train_cost),
            "cost_raw_avg_val": _mean(val_cost),
            **coverage_summary,
        },
    }


def materialize_train_vs_test(
    *,
    runs_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    warnings: list[str],
) -> dict[str, Any]:
    artifacts_dir = runs_dir / "_artifacts"
    report = build_train_vs_test_report(
        runs_dir=runs_dir,
        artifacts_dir=artifacts_dir,
        manifest_path=manifest_path,
    )
    episode_rows = report["episode_rows"]
    training_rows = report["training_rows"]
    coverage_rows = report["coverage_rows"]

    if not episode_rows and not training_rows:
        warnings.append(
            "train_vs_test: no optimized_dummy_* / optimized_ppo_* episode data or training logs found"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    episode_fields = [
        "experiment_id",
        "run_id",
        "episode_id",
        "phase",
        "trace_id",
        "steps",
        "reward_avg",
        "qoe_avg",
        "cost_avg",
        "cost_raw_sum",
        "bytes_cloud_sum",
        "total_rebuffer_s",
    ]
    _write_csv(out_dir / "episodes_by_phase.csv", episode_rows, episode_fields)
    _write_csv(
        out_dir / "offline_training_curves.csv",
        training_rows,
        ["policy_path", "epoch", "loss", "n_samples"],
    )
    _write_csv(
        out_dir / "trace_coverage.csv",
        coverage_rows,
        [
            "experiment_id",
            "run_id",
            "phase",
            "expected_train_traces",
            "unique_train_traces_seen",
            "train_coverage_ratio",
            "missing_train_trace_count",
            "missing_train_trace_ids",
            "expected_val_traces",
            "unique_val_traces_seen",
            "val_coverage_ratio",
            "missing_val_trace_count",
            "missing_val_trace_ids",
        ],
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report["summary"], ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "episode_rows": len(episode_rows),
        "training_rows": len(training_rows),
        "coverage_rows": len(coverage_rows),
        "summary": report["summary"],
        "summary_path": str(summary_path),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train vs test QoE report from framework runs/.")
    parser.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "train_vs_test",
    )
    parser.add_argument("--manifest-path", type=Path, default=None)
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    manifest_path = (
        args.manifest_path.resolve()
        if args.manifest_path is not None
        else _default_manifest_path(runs_dir)
    )
    warnings: list[str] = []
    meta = materialize_train_vs_test(
        runs_dir=runs_dir,
        out_dir=args.output_dir.resolve(),
        manifest_path=manifest_path,
        warnings=warnings,
    )
    print(f"OK: episodes_by_phase.csv rows={meta['episode_rows']}")
    print(f"OK: offline_training_curves.csv rows={meta['training_rows']}")
    print(f"OK: trace_coverage.csv rows={meta['coverage_rows']}")
    print(f"OK: {meta['summary_path']}")
    if warnings:
        for w in warnings:
            print(f"WARN: {w}", file=__import__("sys").stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
