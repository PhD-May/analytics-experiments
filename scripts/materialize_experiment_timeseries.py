#!/usr/bin/env python3
"""
Opt-in per-experiment timeseries: bitrate and buffer vs step.

Reads episode_*.csv under runs/<experiment_id>/ and writes CSVs + PNGs.

Usage (from analytics-experiments repo root):
  python scripts/materialize_experiment_timeseries.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --experiment-id baseline_full_mec_c1 \\
    --output-dir outputs/timeseries/baseline_full_mec_c1

  # Plot more episodes:
  python scripts/materialize_experiment_timeseries.py \\
    --experiment-id baseline_full_mec_c1 --episodes 1,2,3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Headless-safe plotting (CI / sandboxes without a display)
os.environ.setdefault("MPLBACKEND", "Agg")

try:
    import pandas as pd
except ImportError as e:  # pragma: no cover
    print("pandas is required: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from e


def _default_runs_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / ".." / "mec-streaming-framework" / "runs").resolve()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return raw if isinstance(raw, dict) else None


def included_run_ids(exp_dir: Path) -> set[str] | None:
    agg = _load_json(exp_dir / "aggregate.json")
    if agg is None:
        return None
    ids = agg.get("repetition_run_ids") or agg.get("repetitions_included")
    if not isinstance(ids, list) or not ids:
        return None
    out = {str(x).strip() for x in ids if str(x).strip()}
    return out or None


def iter_run_dirs(exp_dir: Path, *, run_ids: set[str] | None) -> list[Path]:
    children: list[Path] = []
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith("_"):
            continue
        if run_ids is not None and child.name not in run_ids:
            continue
        if not (child / "metrics" / "episodes").is_dir():
            continue
        children.append(child)
    return children


def _parse_json_cell(raw: Any) -> dict[str, Any] | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    try:
        obj = json.loads(str(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def extract_bitrate(action: dict[str, Any] | None) -> float | None:
    if not action:
        return None
    return _to_float(action.get("selected_bitrate_kbps"))


def extract_buffer(
    metrics: dict[str, Any] | None,
    next_state: dict[str, Any] | None,
) -> float | None:
    if metrics:
        b = _to_float(metrics.get("buffer"))
        if b is not None:
            return b
    if next_state:
        return _to_float(next_state.get("buffer"))
    return None


def collect_per_run_series(
    exp_dir: Path,
    experiment_id: str,
    *,
    run_ids: set[str] | None,
    episode_filter: set[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (bitrate_rows, buffer_rows) with one mean per run/episode/step."""
    bitrate_rows: list[dict[str, Any]] = []
    buffer_rows: list[dict[str, Any]] = []

    for run_dir in iter_run_dirs(exp_dir, run_ids=run_ids):
        ep_dir = run_dir / "metrics" / "episodes"
        # (episode_id, step) -> sum, count
        br_sums: dict[tuple[str, int], float] = defaultdict(float)
        br_counts: dict[tuple[str, int], int] = defaultdict(int)
        buf_sums: dict[tuple[str, int], float] = defaultdict(float)
        buf_counts: dict[tuple[str, int], int] = defaultdict(int)

        for csv_path in sorted(ep_dir.glob("episode_*.csv")):
            stem = csv_path.stem
            ep_id = stem.replace("episode_", "") if stem.startswith("episode_") else stem
            if episode_filter is not None and ep_id not in episode_filter:
                continue
            try:
                df = pd.read_csv(
                    csv_path,
                    usecols=["step", "action_json", "metrics_json", "next_state_json"],
                    dtype=str,
                )
            except (ValueError, OSError):
                # older/partial CSVs may lack columns; try subset
                try:
                    df = pd.read_csv(csv_path, dtype=str)
                except (ValueError, OSError):
                    continue
            if "step" not in df.columns:
                continue
            for _, row in df.iterrows():
                try:
                    step = int(row["step"])
                except (TypeError, ValueError):
                    continue
                key = (str(ep_id), step)
                action = _parse_json_cell(row.get("action_json"))
                br = extract_bitrate(action)
                if br is not None:
                    br_sums[key] += br
                    br_counts[key] += 1
                metrics = _parse_json_cell(row.get("metrics_json"))
                next_state = _parse_json_cell(row.get("next_state_json"))
                buf = extract_buffer(metrics, next_state)
                if buf is not None:
                    buf_sums[key] += buf
                    buf_counts[key] += 1

        for key, total in br_sums.items():
            ep_id, step = key
            n = max(1, br_counts[key])
            bitrate_rows.append(
                {
                    "experiment_id": experiment_id,
                    "run_id": run_dir.name,
                    "episode_id": ep_id,
                    "step": step,
                    "bitrate_kbps_mean": total / n,
                    "n_clients": n,
                }
            )
        for key, total in buf_sums.items():
            ep_id, step = key
            n = max(1, buf_counts[key])
            buffer_rows.append(
                {
                    "experiment_id": experiment_id,
                    "run_id": run_dir.name,
                    "episode_id": ep_id,
                    "step": step,
                    "buffer_s_mean": total / n,
                    "n_clients": n,
                }
            )

    bitrate_rows.sort(key=lambda r: (r["episode_id"], int(r["step"]), r["run_id"]))
    buffer_rows.sort(key=lambda r: (r["episode_id"], int(r["step"]), r["run_id"]))
    return bitrate_rows, buffer_rows


def aggregate_across_runs(
    rows: list[dict[str, Any]],
    *,
    value_key: str,
    out_mean: str,
    out_std: str,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    exp_id = ""
    for r in rows:
        exp_id = str(r.get("experiment_id") or exp_id)
        ep = str(r["episode_id"])
        step = int(r["step"])
        v = r.get(value_key)
        if v is None or v == "":
            continue
        try:
            groups[(exp_id, ep, step)].append(float(v))
        except (TypeError, ValueError):
            continue

    out: list[dict[str, Any]] = []
    for (eid, ep, step), vals in sorted(groups.items(), key=lambda x: (x[0][1], x[0][2])):
        m = sum(vals) / len(vals)
        if len(vals) > 1:
            var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
            sd = math.sqrt(var)
        else:
            sd = 0.0
        out.append(
            {
                "experiment_id": eid,
                "episode_id": ep,
                "step": step,
                out_mean: m,
                out_std: sd,
                "n_runs": len(vals),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return len(rows)


def parse_episodes(raw: str | None) -> set[str] | None:
    if raw is None or not str(raw).strip():
        return {"1"}
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return set(parts) if parts else {"1"}


def try_plot_series(
    agg_rows: list[dict[str, Any]],
    *,
    episode_id: str,
    mean_key: str,
    std_key: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    sub = [r for r in agg_rows if str(r["episode_id"]) == str(episode_id)]
    if not sub:
        return False
    sub = sorted(sub, key=lambda r: int(r["step"]))
    steps = [int(r["step"]) for r in sub]
    means = [float(r[mean_key]) for r in sub]
    stds = [float(r.get(std_key) or 0) for r in sub]

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, means, color="#2563eb", linewidth=1.5, label="mean")
    if any(s > 0 for s in stds):
        low = [m - s for m, s in zip(means, stds)]
        high = [m + s for m, s in zip(means, stds)]
        ax.fill_between(steps, low, high, color="#2563eb", alpha=0.2, label="±1 std")
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def materialize(
    *,
    runs_dir: Path,
    experiment_id: str,
    output_dir: Path,
    episodes: set[str] | None,
    no_plots: bool,
) -> dict[str, Any]:
    exp_dir = runs_dir / experiment_id
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"experiment dir not found: {exp_dir}")

    run_ids = included_run_ids(exp_dir)
    bitrate_rows, buffer_rows = collect_per_run_series(
        exp_dir,
        experiment_id,
        run_ids=run_ids,
        episode_filter=episodes,
    )
    bitrate_agg = aggregate_across_runs(
        bitrate_rows,
        value_key="bitrate_kbps_mean",
        out_mean="bitrate_kbps_mean",
        out_std="bitrate_kbps_std",
    )
    buffer_agg = aggregate_across_runs(
        buffer_rows,
        value_key="buffer_s_mean",
        out_mean="buffer_s_mean",
        out_std="buffer_s_std",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "bitrate_by_step.csv",
        bitrate_rows,
        ["experiment_id", "run_id", "episode_id", "step", "bitrate_kbps_mean", "n_clients"],
    )
    write_csv(
        output_dir / "bitrate_by_step_agg.csv",
        bitrate_agg,
        ["experiment_id", "episode_id", "step", "bitrate_kbps_mean", "bitrate_kbps_std", "n_runs"],
    )
    write_csv(
        output_dir / "buffer_by_step.csv",
        buffer_rows,
        ["experiment_id", "run_id", "episode_id", "step", "buffer_s_mean", "n_clients"],
    )
    write_csv(
        output_dir / "buffer_by_step_agg.csv",
        buffer_agg,
        ["experiment_id", "episode_id", "step", "buffer_s_mean", "buffer_s_std", "n_runs"],
    )

    plots_written: list[str] = []
    if not no_plots:
        plot_eps = sorted(episodes) if episodes else sorted({str(r["episode_id"]) for r in bitrate_agg})
        plots_dir = output_dir / "plots"
        for ep in plot_eps:
            br_path = plots_dir / f"bitrate_episode_{ep}.png"
            if try_plot_series(
                bitrate_agg,
                episode_id=ep,
                mean_key="bitrate_kbps_mean",
                std_key="bitrate_kbps_std",
                ylabel="bitrate (kbps)",
                title=f"{experiment_id} — episode {ep} bitrate vs step",
                out_path=br_path,
            ):
                plots_written.append(br_path.name)
            buf_path = plots_dir / f"buffer_episode_{ep}.png"
            if try_plot_series(
                buffer_agg,
                episode_id=ep,
                mean_key="buffer_s_mean",
                std_key="buffer_s_std",
                ylabel="buffer (s)",
                title=f"{experiment_id} — episode {ep} buffer vs step",
                out_path=buf_path,
            ):
                plots_written.append(buf_path.name)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "runs_dir": str(runs_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "run_ids_filter": sorted(run_ids) if run_ids else None,
        "episodes": sorted(episodes) if episodes else None,
        "bitrate_rows": len(bitrate_rows),
        "buffer_rows": len(buffer_rows),
        "plots": plots_written,
        "files": {
            "bitrate_by_step": "bitrate_by_step.csv",
            "bitrate_by_step_agg": "bitrate_by_step_agg.csv",
            "buffer_by_step": "buffer_by_step.csv",
            "buffer_by_step_agg": "buffer_by_step_agg.csv",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize bitrate/buffer timeseries for one experiment.")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--episodes",
        default="1",
        help="Comma-separated episode ids to include (default: 1). Use '' for all episodes (slow).",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    experiment_id = str(args.experiment_id).strip()
    runs_dir = (args.runs_dir or _default_runs_dir()).resolve()
    output_dir = (
        args.output_dir
        or (Path(__file__).resolve().parents[1] / "outputs" / "timeseries" / experiment_id)
    ).resolve()

    ep_raw = args.episodes
    if ep_raw is not None and str(ep_raw).strip() == "":
        episodes: set[str] | None = None  # all
    else:
        episodes = parse_episodes(ep_raw)

    try:
        manifest = materialize(
            runs_dir=runs_dir,
            experiment_id=experiment_id,
            output_dir=output_dir,
            episodes=episodes,
            no_plots=bool(args.no_plots),
        )
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
