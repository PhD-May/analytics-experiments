#!/usr/bin/env python3
"""
Opt-in analytics for the isolated scale validation set (prefix scale_*).

Reads runs/scale_* and runs/_artifacts/scale/gate_tier_*.json only.
Does NOT modify materialize_experiment_tables.py thesis outputs.

Usage (from analytics-experiments repo root):
  CLIENT_COUNTS="1 10 25" python scripts/materialize_scale_study.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --output-dir outputs/scale_study
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingestion_trace_filter import aggregate_metrics_excluding_ingestion

try:
    import pandas as pd
except ImportError as e:  # pragma: no cover
    print("pandas is required: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from e

SCALE_EXP_RE = re.compile(r"^scale_(baseline|optimized)_(.+)_(\d+)$")
GATE_PREFIX = "gate_tier_"

METRICS_FOR_PLOT = [
    ("qoe_avg", "QoE mean"),
    ("total_cost_term", "Cost term mean"),
    ("reward_avg", "Reward mean"),
    ("experiences_count", "Experiences count"),
]


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def parse_scale_experiment_id(experiment_id: str) -> dict[str, Any] | None:
    m = SCALE_EXP_RE.match(experiment_id.strip())
    if not m:
        return None
    kind, label, tier = m.group(1), m.group(2), int(m.group(3))
    cache_mode = "unknown"
    if kind == "baseline":
        cache_mode = label
    elif kind == "optimized":
        cache_mode = "optimized"
    return {
        "experiment_id": experiment_id,
        "kind": kind,
        "label": label,
        "tier": tier,
        "cache_mode": cache_mode,
    }


def parse_client_counts(raw: str | None) -> set[int] | None:
    if raw is None or not str(raw).strip():
        return None
    out: set[int] = set()
    for part in str(raw).split():
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out or None


def load_aggregate(exp_dir: Path) -> dict[str, Any] | None:
    path = exp_dir / "aggregate.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return raw if isinstance(raw, dict) else None


def flatten_row(meta: dict[str, Any], agg: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "experiment_id": meta["experiment_id"],
        "tier": meta["tier"],
        "kind": meta["kind"],
        "label": meta["label"],
        "cache_mode": meta["cache_mode"],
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


def discover_scale_experiments(runs_dir: Path, tiers: set[int] | None) -> list[tuple[dict[str, Any], Path]]:
    out: list[tuple[dict[str, Any], Path]] = []
    if not runs_dir.is_dir():
        return out
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir():
            continue
        meta = parse_scale_experiment_id(p.name)
        if meta is None:
            continue
        if tiers is not None and meta["tier"] not in tiers:
            continue
        if not (p / "aggregate.json").is_file():
            continue
        out.append((meta, p))
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return 0
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def build_tier_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_tier: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        tier = int(r["tier"])
        by_tier.setdefault(tier, []).append(r)
    out: list[dict[str, Any]] = []
    for tier in sorted(by_tier):
        group = by_tier[tier]
        entry: dict[str, Any] = {
            "tier": tier,
            "experiments": len(group),
            "repetitions_min": min(int(r.get("repetitions_found") or 0) for r in group),
        }
        for metric_key, _label in METRICS_FOR_PLOT:
            col = f"{metric_key}_mean"
            vals = []
            for r in group:
                v = r.get(col)
                if v == "" or v is None:
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
            if vals:
                entry[f"{metric_key}_mean_avg"] = sum(vals) / len(vals)
        out.append(entry)
    return out


def load_gates(artifacts_dir: Path, tiers: set[int] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not artifacts_dir.is_dir():
        return out
    for path in sorted(artifacts_dir.glob(f"{GATE_PREFIX}*.json")):
        m = re.search(r"gate_tier_(\d+)\.json$", path.name)
        if not m:
            continue
        tier = int(m.group(1))
        if tiers is not None and tier not in tiers:
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(raw, dict):
            raw["gate_file"] = str(path.name)
            out.append(raw)
    return out


def try_plot_metric_vs_tier(df: pd.DataFrame, metric_key: str, title: str, out_path: Path) -> bool:
    col = f"{metric_key}_mean"
    if col not in df.columns or "tier" not in df.columns:
        return False
    plot_df = df[["tier", "cache_mode", col]].copy()
    plot_df = plot_df[plot_df[col] != ""]
    if plot_df.empty:
        return False
    try:
        plot_df[col] = plot_df[col].astype(float)
    except (TypeError, ValueError):
        return False

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    for cache_mode, grp in plot_df.groupby("cache_mode"):
        grp = grp.sort_values("tier")
        ax.plot(grp["tier"], grp[col], marker="o", label=str(cache_mode))
    ax.set_xlabel("Clients (tier)")
    ax.set_ylabel(title)
    ax.set_title(f"Scale study: {title} vs clients")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def write_svg_fallback(rows: list[dict[str, Any]], metric_key: str, title: str, out_path: Path) -> None:
    col = f"{metric_key}_mean"
    points: list[tuple[int, float, str]] = []
    for r in rows:
        v = r.get(col)
        if v == "" or v is None:
            continue
        try:
            points.append((int(r["tier"]), float(v), str(r.get("cache_mode", ""))))
        except (TypeError, ValueError):
            continue
    if not points:
        return
    tiers = sorted({p[0] for p in points})
    vals = [p[1] for p in points]
    vmin, vmax = min(vals), max(vals)
    span = vmax - vmin if vmax > vmin else 1.0
    w, h = 640, 360
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        f'<text x="20" y="24" font-size="14">{title} vs clients (scale study)</text>',
    ]
    for tier, val, cm in points:
        x = 60 + (tier / max(tiers)) * (w - 100)
        y = h - 40 - ((val - vmin) / span) * (h - 80)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#2563eb"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{y - 8:.1f}" font-size="10" text-anchor="middle">{cm}:{val:.3g}</text>'
        )
    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def materialize_scale_study(
    *,
    runs_dir: Path,
    output_dir: Path,
    tiers: set[int] | None,
) -> dict[str, Any]:
    experiments = discover_scale_experiments(runs_dir, tiers)
    rows: list[dict[str, Any]] = []
    for meta, exp_dir in experiments:
        agg = load_aggregate(exp_dir)
        if agg is None:
            continue
        rebuilt = aggregate_metrics_excluding_ingestion(
            exp_dir, cache_mode=str(meta.get("cache_mode") or "")
        )
        if rebuilt.get("metrics"):
            agg = {**agg, **rebuilt}
        rows.append(flatten_row(meta, agg))
    rows.sort(key=lambda r: (int(r["tier"]), str(r["experiment_id"])))

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = runs_dir / "_artifacts" / "scale"
    gates = load_gates(artifacts_dir, tiers)

    f_all = output_dir / "scale_experiments_aggregate.csv"
    f_tier = output_dir / "scale_tier_summary.csv"
    f_gates = output_dir / "scale_gates.json"
    write_csv(f_all, rows)
    write_csv(f_tier, build_tier_summary(rows))
    f_gates.write_text(json.dumps(gates, ensure_ascii=False, indent=2), encoding="utf-8")

    plots_written: list[str] = []
    if rows:
        df = pd.DataFrame(rows)
        plots_dir = output_dir / "plots"
        for metric_key, title in METRICS_FOR_PLOT:
            png_path = plots_dir / f"{metric_key}_vs_tier.png"
            if try_plot_metric_vs_tier(df, metric_key, title, png_path):
                plots_written.append(str(png_path.name))
            else:
                svg_path = plots_dir / f"{metric_key}_vs_tier.svg"
                write_svg_fallback(rows, metric_key, title, svg_path)
                plots_written.append(str(svg_path.name))

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "client_tiers_filter": sorted(tiers) if tiers else None,
        "experiments_found": len(rows),
        "gates_found": len(gates),
        "files": {
            "aggregate_csv": f_all.name,
            "tier_summary_csv": f_tier.name,
            "gates_json": f_gates.name,
            "plots": plots_written,
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize scale validation study outputs.")
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--client-counts",
        default=os.environ.get("CLIENT_COUNTS"),
        help="Space-separated tiers to include (default: all scale_* with aggregate.json)",
    )
    args = parser.parse_args(argv)

    runs_dir = (args.runs_dir or _default_runs_dir()).resolve()
    output_dir = (
        args.output_dir
        or (Path(__file__).resolve().parents[1] / "outputs" / "scale_study")
    ).resolve()
    tiers = parse_client_counts(args.client_counts)

    manifest = materialize_scale_study(runs_dir=runs_dir, output_dir=output_dir, tiers=tiers)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
