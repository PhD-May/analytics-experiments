#!/usr/bin/env python3
"""
Materialize CSV tables and plots from mec-streaming-framework runs/ for analytics notebooks.

Reads aggregate.json per experiment and optional episode CSVs under each run.
Writes:
  - outputs/experiment_tables/ — 01–04 CSVs + manifest.json
  - outputs/policy_comparison/ — Full MEC, Cloud Only, Static, Popularity, exhaustive (immediate),
    RL without Gate and RL (PPO) on the validation holdout: comparison CSVs, deltas, plots
  - outputs/train_vs_test/ — optimized collect (train) vs RL train/val episodes + trace coverage
  - outputs/ppo_train/ — PPO update history (reward, entropy, KL, losses) per RL run

Usage (from analytics-experiments repo root):
  python scripts/materialize_experiment_tables.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --output-dir outputs/experiment_tables
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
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

from train_vs_test_report import _default_manifest_path, materialize_train_vs_test
from materialize_ppo_train_curves import materialize_ppo_train_curves
from ingestion_trace_filter import (
    aggregate_metrics_excluding_ingestion,
    excluded_episode_ids,
    skip_episode_csv,
)

CANONICAL_MODES = frozenset({"full_mec", "cloud_only", "optimized"})

F01 = "01_qoe_cost_by_cache_and_clients.csv"
F02 = "02_reward_components_by_cache_and_clients.csv"
F03 = "03_qoe_cost_vs_clients.csv"
F04 = "04_baseline_bitrate_evolution_by_step.csv"
MANIFEST = "manifest.json"

POLICY_COMPARISON_FILE = "comparison.csv"
POLICY_DELTA_FILE = "delta_rl_vs_references.csv"
POLICY_SUMMARY_FILE = "summary.json"

# Series of the validation holdout, in plotting order. `optimized_collect_*` is the training pool
# (no learned policy) and never enters the comparison.
POLICY_GROUP_ORDER = [
    "full_mec",
    "cloud_only",
    "static",
    "popularity",
    "exhaustive",
    "rl_nogate",
    "rl",
]
POLICY_GROUP_COLORS = {
    "full_mec": "#2ca02c",
    "cloud_only": "#ff7f0e",
    "static": "#8c564b",
    "popularity": "#e377c2",
    "exhaustive": "#7f7f7f",
    "rl_nogate": "#9467bd",
    "rl": "#1f77b4",
}

POLICY_COMPARISON_METRICS = [
    ("qoe_avg", "QoE"),
    ("reward_avg", "Reward"),
    ("total_rebuffer_s", "Rebuffer (s)"),
    ("total_cost_term", "Cost term"),
    ("total_transmission_cost_raw", "Tx cost raw"),
    ("total_bytes_cloud", "Bytes cloud"),
    ("latency_ms_p95", "Latency p95 (ms)"),
]

def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _parse_clients_from_id(experiment_id: str) -> int | None:
    m = re.search(r"_c(\d+)$", experiment_id.strip())
    if m:
        return int(m.group(1))
    return None


def _cache_mode_from_experiment_id(experiment_id: str) -> str | None:
    e = experiment_id.lower()
    if "full_mec" in e or "_full_mec_" in e or e.endswith("full_mec"):
        return "full_mec"
    if "cloud_only" in e:
        return "cloud_only"
    if "optimized" in e:
        return "optimized"
    return None


def _load_env_cache_mode(exp_dir: Path) -> str | None:
    """First run dir under exp_dir with configs/env.json -> CACHE_MODE."""
    if not exp_dir.is_dir():
        return None
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        env_path = child / "configs" / "env.json"
        if not env_path.is_file():
            continue
        try:
            env = json.loads(env_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(env, dict):
            cm = env.get("CACHE_MODE")
            if cm is not None:
                s = str(cm).strip().lower()
                if s in CANONICAL_MODES:
                    return s
    return None


def _load_clients_from_env(exp_dir: Path) -> int | None:
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        env_path = child / "configs" / "env.json"
        if not env_path.is_file():
            continue
        try:
            env = json.loads(env_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(env, dict):
            continue
        v = env.get("CLIENTS_PER_NODE")
        if v is not None and str(v).strip() != "":
            try:
                return int(float(v))
            except (TypeError, ValueError):
                pass
    return None


def resolve_cache_mode(experiment_id: str, exp_dir: Path) -> str:
    cm = _cache_mode_from_experiment_id(experiment_id)
    if cm:
        return cm
    cm2 = _load_env_cache_mode(exp_dir)
    if cm2:
        return cm2
    print(f"[warn] cache_mode unknown for experiment_id={experiment_id}", file=sys.stderr)
    return "unknown"


def resolve_clients(experiment_id: str, exp_dir: Path) -> int | None:
    c = _load_clients_from_env(exp_dir)
    if c is not None:
        return c
    return _parse_clients_from_id(experiment_id)


def included_run_id_names(exp_dir: Path, agg: dict[str, Any] | None = None) -> set[str] | None:
    """
    When aggregate.json lists repetition_run_ids, restrict episode CSV scans to those runs.
    """
    if agg is None:
        agg_path = exp_dir / "aggregate.json"
        if not agg_path.is_file():
            return None
        try:
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    if not isinstance(agg, dict):
        return None
    ids = agg.get("repetition_run_ids") or agg.get("repetitions_included")
    if not isinstance(ids, list) or not ids:
        return None
    out = {str(x).strip() for x in ids if str(x).strip()}
    return out or None


def experiment_comparison_group(experiment_id: str) -> str | None:
    """Series of a thesis-campaign experiment id (scale_* and mobility_* have their own materializers)."""
    eid = experiment_id.lower()
    if eid.startswith("baseline_full_mec"):
        return "full_mec"
    if eid.startswith("baseline_cloud_only"):
        return "cloud_only"
    m = re.match(r"optimized_(rl_nogate|rl|static|popularity|exhaustive)_c\d+$", eid)
    return m.group(1) if m else None


def included_run_ids_from_aggregate(exp_dir: Path) -> set[str] | None:
    """Prefer repetition_run_ids from aggregate.json so 02/04 match 01/03."""
    agg_path = exp_dir / "aggregate.json"
    if not agg_path.is_file():
        return None
    try:
        agg = json.loads(agg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(agg, dict):
        return None
    ids = agg.get("repetition_run_ids") or agg.get("repetitions_included")
    if not isinstance(ids, list):
        return None
    out = {str(x).strip() for x in ids if x is not None and str(x).strip()}
    return out or None


def _iter_run_dirs(exp_dir: Path, *, run_ids: set[str] | None) -> list[Path]:
    children: list[Path] = []
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        if run_ids is not None and child.name not in run_ids:
            continue
        children.append(child)
    return children


def discover_experiments(runs_dir: Path, filter_ids: set[str] | None) -> list[Path]:
    out: list[Path] = []
    if not runs_dir.is_dir():
        return out
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir():
            continue
        if not (p / "aggregate.json").is_file():
            continue
        eid = p.name
        if filter_ids is not None and eid not in filter_ids:
            continue
        out.append(p)
    return out


def flatten_aggregate_row(
    experiment_id: str,
    cache_mode: str,
    clients: int | None,
    agg: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "experiment_id": experiment_id,
        "cache_mode": cache_mode,
        "clients": clients if clients is not None else "",
        "repetitions_found": agg.get("repetitions_found", ""),
    }
    metrics = agg.get("metrics")
    if not isinstance(metrics, dict):
        return row
    for key, stats in metrics.items():
        if not isinstance(stats, dict):
            continue
        for sub in ("mean", "std", "n", "ic95_low", "ic95_high"):
            v = stats.get(sub)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                row[f"{key}_{sub}"] = ""
            else:
                row[f"{key}_{sub}"] = v
    return row


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                w.writeheader()
        return 0
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return len(rows)


def build_file_01_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return [
            "experiment_id",
            "cache_mode",
            "clients",
            "repetitions_found",
            "qoe_avg_mean",
            "qoe_avg_std",
            "qoe_avg_n",
            "total_cost_term_mean",
            "total_cost_term_std",
            "total_cost_term_n",
            "reward_avg_mean",
            "reward_avg_std",
            "reward_avg_n",
        ]
    ordered = ["experiment_id", "cache_mode", "clients", "repetitions_found"]
    rest: set[str] = set()
    for r in rows:
        for k in r:
            if k not in ordered:
                rest.add(k)
    metric_keys = sorted(rest, key=lambda x: (x.rsplit("_", 1)[0], x))
    return ordered + metric_keys


def build_file_03_from_01(rows01: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows01:
        eid = r.get("experiment_id", "")
        cm = r.get("cache_mode", "")
        clients = r.get("clients", "")
        for metric in ("qoe_avg", "total_cost_term", "total_transmission_cost_raw", "total_bytes_cloud"):
            mean = r.get(f"{metric}_mean", "")
            std = r.get(f"{metric}_std", "")
            n = r.get(f"{metric}_n", "")
            out.append(
                {
                    "experiment_id": eid,
                    "cache_mode": cm,
                    "clients": clients,
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "n": n,
                }
            )
    return out


def per_run_reward_component_means(
    exp_dir: Path,
    *,
    run_ids: set[str] | None = None,
) -> tuple[list[dict[str, float]], list[str]]:
    """
    For each run under exp_dir, mean of each numeric key in reward_terms_json across all episode rows.
    Returns (list of per-run dicts, sorted union of component keys).
    """
    per_run: list[dict[str, float]] = []
    all_keys: set[str] = set()
    for child in _iter_run_dirs(exp_dir, run_ids=run_ids):
        ep_dir = child / "metrics" / "episodes"
        if not ep_dir.is_dir():
            continue
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        any_row = False
        excluded_ids = excluded_episode_ids(child)
        for csv_path in sorted(ep_dir.glob("episode_*.csv")):
            if skip_episode_csv(csv_path, excluded_ids):
                continue
            try:
                df = pd.read_csv(csv_path, usecols=["reward_terms_json"], dtype=str)
            except (ValueError, OSError):
                continue
            if "reward_terms_json" not in df.columns:
                continue
            for cell in df["reward_terms_json"].dropna():
                any_row = True
                try:
                    terms = json.loads(str(cell))
                except json.JSONDecodeError:
                    continue
                if not isinstance(terms, dict):
                    continue
                for k, v in terms.items():
                    if isinstance(v, bool):
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isnan(fv):
                        continue
                    sums[k] += fv
                    counts[k] += 1
                    all_keys.add(str(k))
        if any_row and counts:
            means = {k: sums[k] / counts[k] for k in sums}
            per_run.append(means)
    return per_run, sorted(all_keys)


def build_file_02_rows(
    experiment_id: str,
    cache_mode: str,
    clients: int | None,
    exp_dir: Path,
    *,
    run_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    per_run, keys = per_run_reward_component_means(exp_dir, run_ids=run_ids)
    if not per_run or not keys:
        return []
    rows: list[dict[str, Any]] = []
    for comp in keys:
        vals = [pr[comp] for pr in per_run if comp in pr]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
            sd = math.sqrt(var)
        else:
            sd = 0.0
        rows.append(
            {
                "experiment_id": experiment_id,
                "cache_mode": cache_mode,
                "clients": clients if clients is not None else "",
                "component": comp,
                "mean": m,
                "std": sd,
                "n": len(vals),
            }
        )
    return rows


def per_run_bitrate_by_step(
    exp_dir: Path,
    *,
    run_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Per run: list of dicts episode_id, step, bitrate_mean (over clients for that step).
    """
    series_per_run: list[dict[tuple[str, int], float]] = []
    for child in _iter_run_dirs(exp_dir, run_ids=run_ids):
        ep_dir = child / "metrics" / "episodes"
        if not ep_dir.is_dir():
            continue
        step_sums: dict[tuple[str, int], float] = defaultdict(float)
        step_counts: dict[tuple[str, int], int] = defaultdict(int)
        excluded_ids = excluded_episode_ids(child)
        for csv_path in sorted(ep_dir.glob("episode_*.csv")):
            if skip_episode_csv(csv_path, excluded_ids):
                continue
            try:
                stem = csv_path.stem  # episode_1
                ep_id = stem.replace("episode_", "") if stem.startswith("episode_") else stem
                df = pd.read_csv(csv_path, usecols=["step", "action_json"], dtype=str)
            except (ValueError, OSError):
                continue
            if "step" not in df.columns or "action_json" not in df.columns:
                continue
            for _, row in df.iterrows():
                try:
                    step = int(row["step"])
                except (TypeError, ValueError):
                    continue
                try:
                    action = json.loads(str(row["action_json"]))
                except json.JSONDecodeError:
                    continue
                if not isinstance(action, dict):
                    continue
                br = action.get("selected_bitrate_kbps")
                if br is None:
                    continue
                try:
                    fv = float(br)
                except (TypeError, ValueError):
                    continue
                key = (str(ep_id), step)
                step_sums[key] += fv
                step_counts[key] += 1
        if not step_counts:
            continue
        run_means: dict[tuple[str, int], float] = {}
        for k, s in step_sums.items():
            run_means[k] = s / max(1, step_counts[k])
        series_per_run.append(run_means)
    return series_per_run


def build_file_04_rows(
    experiment_id: str,
    cache_mode: str,
    clients: int | None,
    exp_dir: Path,
    *,
    run_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    series_list = per_run_bitrate_by_step(exp_dir, run_ids=run_ids)
    if not series_list:
        return []
    all_keys: set[tuple[str, int]] = set()
    for s in series_list:
        all_keys.update(s.keys())
    rows: list[dict[str, Any]] = []
    for ep_id, step in sorted(all_keys, key=lambda x: (x[0], x[1])):
        vals = [s.get((ep_id, step)) for s in series_list if (ep_id, step) in s]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
            sd = math.sqrt(var)
        else:
            sd = 0.0
        rows.append(
            {
                "experiment_id": experiment_id,
                "cache_mode": cache_mode,
                "clients": clients if clients is not None else "",
                "episode_id": ep_id,
                "step": step,
                "bitrate_kbps_mean": m,
                "bitrate_kbps_std": sd,
                "n_runs": len(vals),
            }
        )
    return rows


def build_policy_comparison_rows(rows01: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in rows01:
        experiment_id = str(r.get("experiment_id") or "")
        group = experiment_comparison_group(experiment_id)
        if group is None:
            continue
        base = {
            "group": group,
            "experiment_id": experiment_id,
            "clients": r.get("clients"),
            "repetitions_found": r.get("repetitions_found", ""),
        }
        for key, label in POLICY_COMPARISON_METRICS:
            mean = r.get(f"{key}_mean", "")
            std = r.get(f"{key}_std", "")
            if mean == "" and std == "":
                continue
            rows.append(
                {
                    **base,
                    "metric": key,
                    "metric_label": label,
                    "mean": mean,
                    "std": std,
                    "ic95_low": r.get(f"{key}_ic95_low", ""),
                    "ic95_high": r.get(f"{key}_ic95_high", ""),
                    "n": r.get(f"{key}_n", ""),
                }
            )
    return rows


def _pct(a: float, b: float) -> float | None:
    if b == 0:
        return None
    return 100.0 * (a - b) / b


def build_policy_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """RL (PPO with Gate) against every other series, same clients and metric."""
    by_key: dict[tuple[int, str], dict[str, float]] = {}
    for row in rows:
        clients, metric, group, mean = row.get("clients"), row.get("metric"), row.get("group"), row.get("mean")
        if clients in ("", None) or not metric or not group or mean in ("", None):
            continue
        try:
            by_key.setdefault((int(clients), str(metric)), {})[str(group)] = float(mean)
        except (TypeError, ValueError):
            continue
    out: list[dict[str, Any]] = []
    for (clients, metric), groups in sorted(by_key.items()):
        rl = groups.get("rl")
        if rl is None:
            continue
        for ref in POLICY_GROUP_ORDER:
            if ref == "rl" or ref not in groups:
                continue
            out.append(
                {
                    "clients": clients,
                    "metric": metric,
                    "reference_group": ref,
                    "reference_mean": groups[ref],
                    "rl_mean": rl,
                    "rl_vs_reference_pct": _pct(rl, groups[ref]),
                }
            )
    return out


def _series_for_metric(
    rows: list[dict[str, Any]], metric: str
) -> tuple[list[int], list[str], dict[str, list[float]], dict[str, list[float]]]:
    present = {str(r.get("group")) for r in rows if r.get("metric") == metric}
    groups = [g for g in POLICY_GROUP_ORDER if g in present]
    clients = sorted({int(r["clients"]) for r in rows if r.get("clients") not in ("", None)})
    means: dict[str, list[float]] = {g: [] for g in groups}
    errs: dict[str, list[float]] = {g: [] for g in groups}
    for c in clients:
        for g in groups:
            match = [
                r
                for r in rows
                if r.get("clients") == c and r.get("group") == g and r.get("metric") == metric
            ]
            if not match or match[0].get("mean") in ("", None):
                means[g].append(0.0)
                errs[g].append(0.0)
                continue
            means[g].append(float(match[0]["mean"]))
            try:
                std = match[0].get("std")
                errs[g].append(float(std) if std not in ("", None) else 0.0)
            except (TypeError, ValueError):
                errs[g].append(0.0)
    return clients, groups, means, errs


def _plot_grouped_bars_matplotlib(
    clients: list[int],
    groups: list[str],
    means: dict[str, list[float]],
    errs: dict[str, list[float]],
    *,
    title: str,
    ylabel: str,
    out_path: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None
    if not groups or not any(v for vals in means.values() for v in vals):
        return None

    x = np.arange(len(clients))
    width = 0.8 / len(groups)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, g in enumerate(groups):
        offset = (i - (len(groups) - 1) / 2) * width
        ax.bar(
            x + offset,
            means[g],
            width,
            yerr=errs[g],
            capsize=3,
            label=g,
            color=POLICY_GROUP_COLORS[g],
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in clients])
    ax.set_xlabel("Clientes")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def _plot_grouped_bars_svg(
    clients: list[int],
    groups: list[str],
    means: dict[str, list[float]],
    errs: dict[str, list[float]],
    *,
    title: str,
    ylabel: str,
    out_path: Path,
) -> str | None:
    if not groups or not any(v for vals in means.values() for v in vals):
        return None

    width, height, margin = 760, 420, 56
    plot_w, plot_h = width - 2 * margin, height - 2 * margin
    ymax = max(max(v + e for v, e in zip(means[g], errs[g])) for g in groups)
    ymax = ymax * 1.12 if ymax > 0 else 1.0
    bar_w = plot_w / (len(clients) * (len(groups) + 1))

    def y_scale(v: float) -> float:
        return margin + plot_h * (1.0 - v / ymax)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-size="14" font-family="sans-serif">{title}</text>',
        f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-size="12" font-family="sans-serif">{ylabel}</text>',
    ]
    for tick in range(6):
        frac = tick / 5.0
        y = margin + plot_h * (1.0 - frac)
        lines.append(f'<line x1="{margin}" y1="{y:.1f}" x2="{width-margin}" y2="{y:.1f}" stroke="#ddd"/>')
        lines.append(
            f'<text x="{margin-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" font-family="sans-serif">{ymax*frac:.3g}</text>'
        )
    for ci, c in enumerate(clients):
        cx = margin + (ci + 0.5) * (plot_w / len(clients))
        lines.append(
            f'<text x="{cx:.1f}" y="{height-margin+18}" text-anchor="middle" font-size="11" font-family="sans-serif">{c}</text>'
        )
        for gi, g in enumerate(groups):
            val, err = means[g][ci], errs[g][ci]
            x0 = cx - (len(groups) * bar_w) / 2 + gi * bar_w
            y0 = y_scale(val)
            lines.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bar_w*0.85:.1f}" height="{margin + plot_h - y0:.1f}" fill="{POLICY_GROUP_COLORS[g]}"/>'
            )
            if err > 0:
                x_mid = x0 + bar_w * 0.425
                lines.append(
                    f'<line x1="{x_mid:.1f}" y1="{y_scale(val + err):.1f}" x2="{x_mid:.1f}" y2="{y_scale(max(val - err, 0.0)):.1f}" stroke="#333" stroke-width="1"/>'
                )
    for i, g in enumerate(groups):
        lx = margin + i * 100
        lines.append(f'<rect x="{lx}" y="34" width="12" height="12" fill="{POLICY_GROUP_COLORS[g]}"/>')
        lines.append(f'<text x="{lx+16}" y="44" font-size="11" font-family="sans-serif">{g}</text>')
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


def _plot_grouped_bars(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    title: str,
    ylabel: str,
    out_png: Path,
) -> str | None:
    clients, groups, means, errs = _series_for_metric(rows, metric)
    png = _plot_grouped_bars_matplotlib(
        clients, groups, means, errs, title=title, ylabel=ylabel, out_path=out_png
    )
    if png:
        return png
    return _plot_grouped_bars_svg(
        clients, groups, means, errs, title=title, ylabel=ylabel, out_path=out_png.with_suffix(".svg")
    )


def materialize_policy_comparison(
    rows01: list[dict[str, Any]],
    *,
    out_dir: Path,
    no_plots: bool,
    warnings: list[str],
) -> tuple[list[str], dict[str, Any]]:
    """Write the validation-holdout comparison across placement strategies and policies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = build_policy_comparison_rows(rows01)
    if not comparison_rows:
        warnings.append(
            "policy_comparison: no rows (need baseline_* and optimized_{rl,rl_nogate,static,popularity,exhaustive}_* aggregates)"
        )
        return [], {}
    if not any(r["group"] == "rl" for r in comparison_rows):
        warnings.append("policy_comparison: no optimized_rl_* aggregate; deltas will be empty")

    delta_rows = build_policy_delta_rows(comparison_rows)
    write_csv(
        out_dir / POLICY_COMPARISON_FILE,
        comparison_rows,
        [
            "group",
            "experiment_id",
            "clients",
            "repetitions_found",
            "metric",
            "metric_label",
            "mean",
            "std",
            "ic95_low",
            "ic95_high",
            "n",
        ],
    )
    write_csv(
        out_dir / POLICY_DELTA_FILE,
        delta_rows,
        ["clients", "metric", "reference_group", "reference_mean", "rl_mean", "rl_vs_reference_pct"],
    )
    summary: dict[str, Any] = {
        "experiments_found": sorted({r["experiment_id"] for r in comparison_rows}),
        "groups_found": sorted({r["group"] for r in comparison_rows}),
        "metrics": [m[0] for m in POLICY_COMPARISON_METRICS],
        "evaluation": "validation holdout; training episodes of train+val runs are excluded",
    }
    (out_dir / POLICY_SUMMARY_FILE).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_paths: list[str] = []
    if not no_plots:
        plots_dir = out_dir / "plots"
        for metric, label in [
            ("qoe_avg", "QoE"),
            ("reward_avg", "Reward"),
            ("total_rebuffer_s", "Rebuffer total (s)"),
            ("total_cost_term", "Cost term"),
        ]:
            path = _plot_grouped_bars(
                comparison_rows,
                metric=metric,
                title=f"{label} — val holdout (média ± std entre repetições)",
                ylabel=label,
                out_png=plots_dir / f"{metric}_by_clients.png",
            )
            if path:
                plot_paths.append(path)

    return plot_paths, {
        "comparison_rows": len(comparison_rows),
        "delta_rows": len(delta_rows),
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize experiment tables from framework runs/.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=_default_runs_dir(),
        help="Path to mec-streaming-framework/runs (default: ../mec-streaming-framework/runs from repo root)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write CSVs and manifest (e.g. outputs/experiment_tables)",
    )
    parser.add_argument(
        "--experiment-id",
        action="append",
        dest="experiment_ids",
        default=None,
        help="Restrict to one or more experiment_id (repeatable)",
    )
    parser.add_argument(
        "--bitrate-experiment-regex",
        default=r"^baseline_",
        help="Only experiments matching this regex contribute to file 04 (default: ^baseline_)",
    )
    parser.add_argument(
        "--policy-comparison-dir",
        type=Path,
        default=None,
        help="Directory for the policy/baseline comparison (default: <output-dir>/../policy_comparison)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip bar charts and PPO training plots (SVG/PNG)",
    )
    parser.add_argument(
        "--train-vs-test-dir",
        type=Path,
        default=None,
        help="Directory for optimized train/val report (default: <output-dir>/../train_vs_test)",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Trace split manifest (default: ../mec-streaming-framework/experiments/trace_split_manifest.json)",
    )
    parser.add_argument(
        "--skip-train-vs-test",
        action="store_true",
        help="Skip train_vs_test CSV generation",
    )
    parser.add_argument(
        "--ppo-train-dir",
        type=Path,
        default=None,
        help="Directory for PPO update history (default: <output-dir>/../ppo_train)",
    )
    parser.add_argument(
        "--skip-ppo-train",
        action="store_true",
        help="Skip PPO training curve generation",
    )
    args = parser.parse_args()
    runs_dir: Path = args.runs_dir.resolve()
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pc_dir: Path = (
        args.policy_comparison_dir.resolve()
        if args.policy_comparison_dir is not None
        else (out_dir.parent / "policy_comparison").resolve()
    )
    tvt_dir: Path = (
        args.train_vs_test_dir.resolve()
        if args.train_vs_test_dir is not None
        else (out_dir.parent / "train_vs_test").resolve()
    )
    ppo_train_dir: Path = (
        args.ppo_train_dir.resolve()
        if args.ppo_train_dir is not None
        else (out_dir.parent / "ppo_train").resolve()
    )
    manifest_path: Path = (
        args.manifest_path.resolve()
        if args.manifest_path is not None
        else _default_manifest_path(runs_dir)
    )

    filt: set[str] | None = None
    if args.experiment_ids:
        filt = set(args.experiment_ids)

    exp_paths = discover_experiments(runs_dir, filt)
    warnings: list[str] = []
    if not exp_paths:
        warnings.append(f"No experiments with aggregate.json under {runs_dir}")

    bitrate_pattern = re.compile(args.bitrate_experiment_regex)

    rows01: list[dict[str, Any]] = []
    rows02: list[dict[str, Any]] = []
    rows04: list[dict[str, Any]] = []

    for exp_dir in exp_paths:
        experiment_id = exp_dir.name
        agg_path = exp_dir / "aggregate.json"
        try:
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            warnings.append(f"{experiment_id}: failed to read aggregate.json: {e}")
            continue
        if not isinstance(agg, dict):
            warnings.append(f"{experiment_id}: aggregate.json not an object")
            continue

        cache_mode = resolve_cache_mode(experiment_id, exp_dir)
        clients = resolve_clients(experiment_id, exp_dir)
        included_run_ids = included_run_ids_from_aggregate(exp_dir)

        rebuilt = aggregate_metrics_excluding_ingestion(
            exp_dir, cache_mode=cache_mode, run_ids=included_run_ids
        )
        if rebuilt.get("metrics"):
            agg = {**agg, **rebuilt}
        row = flatten_aggregate_row(experiment_id, cache_mode, clients, agg)
        rows01.append(row)

        r2 = build_file_02_rows(
            experiment_id, cache_mode, clients, exp_dir, run_ids=included_run_ids
        )
        if not r2:
            warnings.append(f"{experiment_id}: no episode reward_terms data for 02")
        rows02.extend(r2)

        if included_run_ids is not None:
            csv_runs = sum(
                1
                for rid in included_run_ids
                if (exp_dir / rid / "metrics" / "episodes").is_dir()
                and any((exp_dir / rid / "metrics" / "episodes").glob("episode_*.csv"))
            )
            if csv_runs != len(included_run_ids):
                warnings.append(
                    f"{experiment_id}: episode CSVs found for {csv_runs}/{len(included_run_ids)} "
                    "included repetition_run_ids (02/04 may be partial)"
                )

        if bitrate_pattern.search(experiment_id):
            r4 = build_file_04_rows(
                experiment_id, cache_mode, clients, exp_dir, run_ids=included_run_ids
            )
            if not r4:
                warnings.append(f"{experiment_id}: no episode bitrate series for 04")
            rows04.extend(r4)

    rows03 = build_file_03_from_01(rows01)

    f01_fields = build_file_01_fieldnames(rows01)
    n01 = len(rows01)
    p01 = out_dir / F01
    write_csv(p01, rows01, f01_fields)

    f03_fields = ["experiment_id", "cache_mode", "clients", "metric", "mean", "std", "n"]
    p03 = out_dir / F03
    write_csv(p03, rows03, f03_fields)

    p02 = out_dir / F02
    write_csv(p02, rows02, ["experiment_id", "cache_mode", "clients", "component", "mean", "std", "n"])

    p04 = out_dir / F04
    write_csv(
        p04,
        rows04,
        [
            "experiment_id",
            "cache_mode",
            "clients",
            "episode_id",
            "step",
            "bitrate_kbps_mean",
            "bitrate_kbps_std",
            "n_runs",
        ],
    )

    plot_paths, pc_meta = materialize_policy_comparison(
        rows01, out_dir=pc_dir, no_plots=args.no_plots, warnings=warnings
    )

    tvt_meta: dict[str, Any] = {}
    if not args.skip_train_vs_test:
        tvt_meta = materialize_train_vs_test(
            runs_dir=runs_dir,
            out_dir=tvt_dir,
            manifest_path=manifest_path,
            warnings=warnings,
        )

    ppo_meta: dict[str, Any] = {}
    if not args.skip_ppo_train:
        ppo_meta = materialize_ppo_train_curves(
            runs_dir=runs_dir,
            out_dir=ppo_train_dir,
            warnings=warnings,
            no_plots=args.no_plots,
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "output_dir": str(out_dir),
        "policy_comparison_dir": str(pc_dir),
        "train_vs_test_dir": str(tvt_dir),
        "ppo_train_dir": str(ppo_train_dir),
        "manifest_path": str(manifest_path),
        "files": [
            {"name": F01, "rows": n01, "description": "QoE/cost and all aggregate metrics per experiment"},
            {"name": F03, "rows": len(rows03), "description": "Long-form qoe_avg and total_cost_term vs clients"},
            {"name": F02, "rows": len(rows02), "description": "Reward term component means with std across runs"},
            {"name": F04, "rows": len(rows04), "description": "Mean bitrate by step; std across runs (baseline regex)"},
        ],
        "policy_comparison": {
            "comparison_csv": POLICY_COMPARISON_FILE,
            "delta_csv": POLICY_DELTA_FILE,
            "summary_json": POLICY_SUMMARY_FILE,
            "comparison_rows": pc_meta.get("comparison_rows", 0),
            "delta_rows": pc_meta.get("delta_rows", 0),
            "plots": plot_paths,
        },
        "train_vs_test": {
            "episodes_csv": "episodes_by_phase.csv",
            "training_curves_csv": "ppo_training_curves.csv",
            "trace_coverage_csv": "trace_coverage.csv",
            "summary_json": "summary.json",
            "episode_rows": tvt_meta.get("episode_rows", 0),
            "training_rows": tvt_meta.get("training_rows", 0),
            "coverage_rows": tvt_meta.get("coverage_rows", 0),
        },
        "ppo_train": {
            "history_csv": "ppo_update_history.csv",
            "summary_json": "summary.json",
            "history_rows": ppo_meta.get("history_rows", 0),
            "plots": ppo_meta.get("plot_paths", []),
        },
        "warnings": warnings,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Wrote {p01} ({n01} rows), {out_dir / F02} ({len(rows02)}), "
        f"{p03} ({len(rows03)}), {p04} ({len(rows04)})"
    )
    if pc_meta:
        print(
            f"Wrote {pc_dir / POLICY_COMPARISON_FILE} ({pc_meta.get('comparison_rows', 0)}), "
            f"{pc_dir / POLICY_DELTA_FILE} ({pc_meta.get('delta_rows', 0)}), "
            f"{pc_dir / POLICY_SUMMARY_FILE}"
        )
        for p in plot_paths:
            print(f"OK: plot {p}")
    if tvt_meta:
        print(
            f"Wrote {tvt_dir / 'episodes_by_phase.csv'} ({tvt_meta.get('episode_rows', 0)}), "
            f"{tvt_dir / 'ppo_training_curves.csv'} ({tvt_meta.get('training_rows', 0)}), "
            f"{tvt_dir / 'trace_coverage.csv'} ({tvt_meta.get('coverage_rows', 0)}), "
            f"{tvt_dir / 'summary.json'}"
        )
    if ppo_meta:
        print(
            f"Wrote {ppo_train_dir / 'ppo_update_history.csv'} ({ppo_meta.get('history_rows', 0)}), "
            f"{ppo_train_dir / 'summary.json'}"
        )
        for p in ppo_meta.get("plot_paths") or []:
            print(f"OK: plot {p}")
    if warnings:
        print(f"{len(warnings)} warning(s); see {out_dir / MANIFEST}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
