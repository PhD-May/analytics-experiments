#!/usr/bin/env python3
"""
Materialize one video session: ABR choices vs qualities present in the MEC cache.

Picks one episode and writes per-step CSV, cache-presence intervals, and a Gantt
plot under outputs/session_abr_edge/<experiment_id>/.

Intended for optimized_* experiments: full_mec keeps the full ladder cached after
bootstrap, so presence looks flat. Cache presence uses available_mask (not the
controller allow mask).

Selection (when --episode-id is omitted):
  --select cache_presence  (default) diversify reps + cache-set changes
  --select edge_dynamics   alias of cache_presence
  --select qoe_avg|reward_avg  absolute best score

Usage (from analytics-experiments repo root):
  python scripts/materialize_session_abr_edge.py \\
    --runs-dir ../mec-streaming-framework/runs \\
    --experiment-id optimized_ppo_c1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

BITRATE_LADDER_KBPS = (300, 750, 1200, 1850, 2850, 4300)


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


def _parse_json_cell(raw: Any) -> dict[str, Any] | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    try:
        obj = json.loads(str(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v: Any) -> int | None:
    f = _to_float(v)
    if f is None:
        return None
    return int(f)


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
        if not child.is_dir() or child.name.startswith("_"):
            continue
        if run_ids is not None and child.name not in run_ids:
            continue
        if (child / "metrics" / "episodes").is_dir():
            children.append(child)
    return children


def mask_to_bitrates(mask: Any) -> list[int]:
    if not isinstance(mask, list):
        return []
    out: list[int] = []
    for i, flag in enumerate(mask):
        try:
            on = int(flag) == 1
        except (TypeError, ValueError):
            on = bool(flag)
        if on and i < len(BITRATE_LADDER_KBPS):
            out.append(int(BITRATE_LADDER_KBPS[i]))
    return out


def controller_allowed_bitrates(metrics: dict[str, Any]) -> list[int]:
    raw = metrics.get("controller_allowed_bitrates_kbps")
    if isinstance(raw, list) and raw:
        vals: list[int] = []
        for x in raw:
            f = _to_float(x)
            if f is not None:
                vals.append(int(f))
        if vals:
            return vals
    return mask_to_bitrates(metrics.get("controller_allowed_mask"))


def cache_present_bitrates(metrics: dict[str, Any], action: dict[str, Any]) -> list[int]:
    """Qualities actually present in the MEC segment cache (borda)."""
    avail = metrics.get("available_mask")
    if not isinstance(avail, list):
        avail = action.get("available_mask")
    present = mask_to_bitrates(avail)
    if present:
        return present
    # Fallback: map cached_reps indices when mask missing
    cached = metrics.get("cached_reps") or action.get("cached_reps") or []
    if isinstance(cached, list) and cached:
        out: list[int] = []
        for name in cached:
            s = str(name)
            # baseline-rep-0 .. baseline-rep-5
            if "rep-" in s:
                try:
                    idx = int(s.rsplit("-", 1)[-1])
                except ValueError:
                    continue
                if 0 <= idx < len(BITRATE_LADDER_KBPS):
                    out.append(int(BITRATE_LADDER_KBPS[idx]))
        return sorted(set(out))
    return []


def presence_intervals(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    """Contiguous spans where each ladder bitrate is present in `field` (; -separated)."""
    # bitrate -> list of steps where present
    by_br: dict[int, list[int]] = {b: [] for b in BITRATE_LADDER_KBPS}
    for r in rows:
        step = r.get("step")
        if step is None:
            continue
        raw = str(r.get(field) or "")
        if not raw:
            continue
        for part in raw.split(";"):
            if not part.strip():
                continue
            b = int(float(part))
            if b in by_br:
                by_br[b].append(int(step))
    intervals: list[dict[str, Any]] = []
    for b in BITRATE_LADDER_KBPS:
        steps = sorted(by_br[b])
        if not steps:
            continue
        start = prev = steps[0]
        for s in steps[1:]:
            if s == prev + 1:
                prev = s
                continue
            intervals.append(
                {
                    "bitrate_kbps": b,
                    "start_step": start,
                    "end_step": prev,
                    "n_steps": prev - start + 1,
                }
            )
            start = prev = s
        intervals.append(
            {
                "bitrate_kbps": b,
                "start_step": start,
                "end_step": prev,
                "n_steps": prev - start + 1,
            }
        )
    return intervals


def _episode_cache_presence_stats(episode_csv: Path) -> tuple[float, int, int, float]:
    """Score cache-presence dynamics: (score_components...).

    Returns (nunique_bitrates, n_set_changes, mean_present_count, qoe_placeholder unused).
    """
    sets: list[tuple[int, ...]] = []
    counts: list[float] = []
    with episode_csv.open(encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            metrics = _parse_json_cell(raw.get("metrics_json")) or {}
            action = _parse_json_cell(raw.get("action_json")) or {}
            present = tuple(cache_present_bitrates(metrics, action))
            sets.append(present)
            counts.append(float(len(present)))
    if not sets:
        return 0.0, 0, 0, 0.0
    uniq_br = len({b for s in sets for b in s})
    changes = sum(1 for i in range(1, len(sets)) if sets[i] != sets[i - 1])
    mean_count = sum(counts) / len(counts)
    return float(uniq_br), changes, int(round(mean_count)), mean_count


def find_best_episode(
    exp_dir: Path,
    *,
    select: str,
    episode_id: str | None,
    run_id: str | None,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """Return (run_dir, episode_csv, summary_dict, selection_info)."""
    run_ids = included_run_ids(exp_dir)
    run_dirs = iter_run_dirs(exp_dir, run_ids=run_ids)
    if run_id:
        run_dirs = [d for d in run_dirs if d.name == run_id]
    if not run_dirs:
        raise FileNotFoundError(f"No eligible run dirs under {exp_dir}")

    if episode_id is not None:
        for rd in run_dirs:
            csv_path = rd / "metrics" / "episodes" / f"episode_{episode_id}.csv"
            summary_path = rd / "metrics" / "episodes" / f"episode_{episode_id}_summary.json"
            if csv_path.is_file():
                summary = _load_json(summary_path) or {"episode_id": episode_id}
                return rd, csv_path, summary, {"mode": "pinned", "episode_id": episode_id}
        raise FileNotFoundError(
            f"episode_{episode_id}.csv not found in eligible runs of {exp_dir.name}"
        )

    best: tuple[float, Path, Path, dict[str, Any], dict[str, Any]] | None = None
    for rd in run_dirs:
        ep_dir = rd / "metrics" / "episodes"
        for summary_path in sorted(ep_dir.glob("episode_*_summary.json")):
            summary = _load_json(summary_path)
            if not summary:
                continue
            eid = str(summary.get("episode_id") or "").strip()
            if not eid:
                stem = summary_path.stem
                eid = stem.replace("episode_", "").replace("_summary", "")
            csv_path = ep_dir / f"episode_{eid}.csv"
            if not csv_path.is_file():
                continue

            qoe = _to_float(summary.get("qoe_avg")) or 0.0
            reward = _to_float(summary.get("reward_avg")) or 0.0
            info: dict[str, Any] = {"mode": select, "qoe_avg": qoe, "reward_avg": reward}

            if select in ("qoe_avg", "reward_avg"):
                score = qoe if select == "qoe_avg" else reward
            elif select == "cache_presence":
                uniq_br, changes, _mean_i, mean_count = _episode_cache_presence_stats(csv_path)
                # Prefer sessions where several reps appear and the cache set changes.
                score = uniq_br * 1000.0 + changes + 10.0 * qoe
                info.update(
                    {
                        "cache_nunique_bitrates": uniq_br,
                        "cache_set_changes": changes,
                        "cache_present_count_mean": mean_count,
                    }
                )
            elif select == "edge_dynamics":
                # Legacy alias: controller-allow max variation (not cache presence).
                uniq_br, changes, _mean_i, mean_count = _episode_cache_presence_stats(csv_path)
                score = uniq_br * 1000.0 + changes + 10.0 * qoe
                info.update(
                    {
                        "note": "edge_dynamics aliased to cache_presence",
                        "cache_nunique_bitrates": uniq_br,
                        "cache_set_changes": changes,
                        "cache_present_count_mean": mean_count,
                    }
                )
            else:
                raise ValueError(f"Unknown select mode: {select}")

            if best is None or score > best[0]:
                best = (score, rd, csv_path, summary, info)
    if best is None:
        raise FileNotFoundError(f"No episode summaries under {exp_dir}")
    return best[1], best[2], best[3], best[4]


def _default_traces_roots() -> list[Path]:
    fw = Path(__file__).resolve().parents[2] / "mec-streaming-framework"
    return [
        fw / "docker-data" / "api-has-uploads",
        fw / "docker-data" / "api-has-uploads" / "traces",
        fw / "traces",
    ]


def resolve_trace_path(trace_file: str, *, extra_roots: list[Path] | None = None) -> Path | None:
    if not trace_file:
        return None
    tf = Path(str(trace_file))
    if tf.is_file():
        return tf
    roots = list(extra_roots or []) + _default_traces_roots()
    candidates: list[Path] = []
    for root in roots:
        candidates.append(root / trace_file)
        candidates.append(root / tf.name)
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_trace_series_kbps(trace_path: Path) -> list[float]:
    raw = json.loads(trace_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        out: list[float] = []
        for v in raw:
            f = _to_float(v)
            if f is not None:
                out.append(f)
        return out
    if isinstance(raw, dict):
        parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else raw
        series = parsed.get("series") if isinstance(parsed, dict) else None
        if isinstance(series, list):
            out = []
            for v in series:
                f = _to_float(v)
                if f is not None:
                    out.append(f)
            return out
    return []


def _integrate_trace_download(
    series: list[float],
    *,
    ptr: int,
    intra_s: float,
    segment_bytes: int,
    payload_portion: float = 0.95,
) -> tuple[float, int, float, float]:
    """Replay TraceDrivenPlayerAdapter._download_time_s.

    Returns (time_weighted_mean_kbps, new_ptr, new_intra_s, measured_kbps).
    """
    if segment_bytes <= 0 or not series:
        return 0.0, ptr, intra_s, 0.0
    n = len(series)
    sent = 0.0
    t = 0.0
    weighted = 0.0
    ptr_i = int(ptr)
    intra = float(intra_s)
    for _ in range(1_000_000):
        kbps = max(1.0, float(series[ptr_i % n]))
        bps = (kbps * 1000.0) / 8.0 * float(payload_portion)
        time_left = max(0.0, 1.0 - float(intra))
        remaining = float(segment_bytes) - sent
        if remaining <= 0:
            break
        need = remaining / max(1.0, bps)
        dt = min(need, time_left)
        sent += bps * dt
        t += dt
        weighted += kbps * dt
        intra += dt
        if need <= time_left + 1e-12:
            break
        ptr_i = (ptr_i + 1) % n
        intra = 0.0
    mean_kbps = (weighted / t) if t > 1e-12 else float(series[ptr % n])
    measured = (float(segment_bytes) * 8.0 / 1000.0) / t if t > 1e-12 else 0.0
    return mean_kbps, ptr_i, intra, measured


def attach_trace_bandwidth(
    rows: list[dict[str, Any]],
    *,
    episode_csv: Path,
    traces_roots: list[Path] | None = None,
) -> None:
    """Mutate rows in step order: fill trace_bandwidth_* from the network trace series."""
    if not rows:
        return
    by_step: dict[int, dict[str, Any]] = {}
    with episode_csv.open(encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            step = _to_int(raw.get("step"))
            if step is None:
                continue
            by_step[step] = {"metrics": _parse_json_cell(raw.get("metrics_json")) or {}}

    if not by_step:
        return
    first_step = min(by_step)
    first_metrics = by_step[first_step]["metrics"]
    trace_file = str(first_metrics.get("trace_file") or "")
    trace_path = resolve_trace_path(trace_file, extra_roots=traces_roots)
    series = load_trace_series_kbps(trace_path) if trace_path else []
    start_idx = _to_int(first_metrics.get("trace_start_idx")) or 0
    ptr = int(start_idx)
    intra = 0.0

    for r in sorted(rows, key=lambda x: (x["step"] is None, x["step"] or 0)):
        step = r.get("step")
        meta = by_step.get(int(step)) if step is not None else None
        metrics = (meta or {}).get("metrics") or {}
        r["trace_file"] = trace_file or metrics.get("trace_file") or ""
        r["trace_start_idx"] = start_idx

        if not series:
            thr = _to_float(r.get("throughput_kbps"))
            r["trace_bandwidth_kbps"] = thr
            r["trace_bandwidth_start_kbps"] = thr
            continue

        start_kbps = float(series[ptr % len(series)])
        attempts = _to_int(metrics.get("attempts")) or 1
        seg_bytes = _to_int(metrics.get("segment_bytes")) or 0
        mean_kbps = start_kbps
        for _ in range(max(1, attempts)):
            mean_kbps, ptr, intra, _meas = _integrate_trace_download(
                series, ptr=ptr, intra_s=intra, segment_bytes=int(seg_bytes)
            )
        r["trace_bandwidth_kbps"] = mean_kbps
        r["trace_bandwidth_start_kbps"] = start_kbps


def materialize_session_rows(
    episode_csv: Path,
    *,
    traces_roots: list[Path] | None = None,
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    with episode_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            metrics = _parse_json_cell(raw.get("metrics_json")) or {}
            action = _parse_json_cell(raw.get("action_json")) or {}
            state = _parse_json_cell(raw.get("state_json")) or {}
            next_state = _parse_json_cell(raw.get("next_state_json")) or {}
            terms = _parse_json_cell(raw.get("reward_terms_json")) or {}

            selected = _to_float(action.get("selected_bitrate_kbps"))
            if selected is None:
                selected = _to_float(metrics.get("selected_bitrate_kbps"))

            cache_kbps = cache_present_bitrates(metrics, action)
            ctrl_kbps = controller_allowed_bitrates(metrics)
            avail_mask = metrics.get("available_mask")
            if not isinstance(avail_mask, list):
                avail_mask = action.get("available_mask")
            ctrl_mask = metrics.get("controller_allowed_mask")

            cache_hit = metrics.get("cache_hit")
            if cache_hit is None:
                cache_hit = action.get("cache_hit")

            buffer_s = _to_float(metrics.get("buffer"))
            if buffer_s is None:
                buffer_s = _to_float(next_state.get("buffer"))

            rows_out.append(
                {
                    "experiment_id": raw.get("experiment_id") or "",
                    "run_id": episode_csv.parents[2].name,
                    "node_id": raw.get("node_id") or "",
                    "episode_id": raw.get("episode_id") or "",
                    "step": _to_int(raw.get("step")),
                    "selected_bitrate_kbps": selected,
                    "selected_quality_idx": _to_int(
                        action.get("selected_quality_idx")
                        if action.get("selected_quality_idx") is not None
                        else metrics.get("selected_quality_idx")
                    ),
                    "cache_hit": bool(cache_hit) if cache_hit is not None else "",
                    "cache_present_bitrates_kbps": ";".join(str(x) for x in cache_kbps),
                    "cache_present_count": len(cache_kbps),
                    "controller_allowed_bitrates_kbps": ";".join(str(x) for x in ctrl_kbps),
                    "controller_allowed_count": len(ctrl_kbps),
                    "edge_allowed_bitrates_kbps": ";".join(str(x) for x in cache_kbps),
                    "edge_max_allowed_kbps": max(cache_kbps) if cache_kbps else "",
                    "edge_allowed_count": len(cache_kbps),
                    "controller_allowed_mask": json.dumps(ctrl_mask) if ctrl_mask is not None else "",
                    "available_mask": json.dumps(avail_mask) if avail_mask is not None else "",
                    # Measured download throughput (bytes / payload_s) — not raw trace BW.
                    "throughput_kbps": _to_float(metrics.get("throughput_kbps"))
                    or _to_float(state.get("throughput_kbps")),
                    "trace_bandwidth_kbps": "",
                    "trace_bandwidth_start_kbps": "",
                    "trace_file": metrics.get("trace_file") or "",
                    "trace_start_idx": _to_int(metrics.get("trace_start_idx")),
                    "buffer_s": buffer_s,
                    "latency_ms": _to_float(metrics.get("latency_ms")),
                    "reward": _to_float(raw.get("reward")),
                    "qoe": _to_float(terms.get("qoe")),
                    "cost": _to_float(terms.get("cost")),
                    "trace_id": metrics.get("trace_id") or "",
                }
            )
    rows_out.sort(key=lambda r: (r["step"] is None, r["step"] or 0))
    attach_trace_bandwidth(rows_out, episode_csv=episode_csv, traces_roots=traces_roots)
    return rows_out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def plot_session(rows: list[dict[str, Any]], out_path: Path, *, title: str) -> bool:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("matplotlib missing; skip plot", file=sys.stderr)
        return False

    steps = [r["step"] for r in rows if r["step"] is not None]
    selected = [r["selected_bitrate_kbps"] for r in rows if r["step"] is not None]
    hits = [1.0 if r["cache_hit"] is True else 0.0 for r in rows if r["step"] is not None]

    # Presence matrix: step × ladder index
    present_by_step: dict[int, set[int]] = {}
    for r in rows:
        if r["step"] is None:
            continue
        raw = str(r.get("cache_present_bitrates_kbps") or r.get("edge_allowed_bitrates_kbps") or "")
        present: set[int] = set()
        if raw:
            for part in raw.split(";"):
                if part.strip():
                    present.add(int(float(part)))
        present_by_step[int(r["step"])] = present

    intervals = presence_intervals(rows, "cache_present_bitrates_kbps")
    if not intervals:
        intervals = presence_intervals(rows, "edge_allowed_bitrates_kbps")

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11, 9.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 2.0, 1.15, 0.85]},
    )

    # --- Panel 1: Gantt — how long each representation stayed in the edge cache
    ax_g = axes[0]
    y_pos = {b: i for i, b in enumerate(BITRATE_LADDER_KBPS)}
    colors = plt.cm.tab10.colors  # type: ignore[attr-defined]
    for iv in intervals:
        b = int(iv["bitrate_kbps"])
        y = y_pos[b]
        start = float(iv["start_step"]) - 0.5
        width = float(iv["end_step"]) - float(iv["start_step"]) + 1.0
        ax_g.barh(
            y,
            width,
            left=start,
            height=0.65,
            color=colors[y % len(colors)],
            alpha=0.85,
            edgecolor="none",
        )
    ax_g.set_yticks(list(range(len(BITRATE_LADDER_KBPS))))
    ax_g.set_yticklabels([str(b) for b in BITRATE_LADDER_KBPS])
    ax_g.set_ylabel("Representation (kbps)")
    ax_g.set_title(title + "\nCache presence on the edge (duration per representation)")
    ax_g.grid(True, axis="x", alpha=0.3)
    ax_g.set_ylim(-0.7, len(BITRATE_LADDER_KBPS) - 0.3)

    # --- Panel 2: ABR selection vs ladder + trace bandwidth + measured throughput
    ax = axes[1]
    bw = [
        _to_float(r.get("trace_bandwidth_kbps"))
        for r in rows
        if r["step"] is not None
    ]
    thr = [
        _to_float(r.get("throughput_kbps"))
        for r in rows
        if r["step"] is not None
    ]
    if any(v is not None for v in bw):
        ax.plot(
            steps,
            [v if v is not None else float("nan") for v in bw],
            color="#7f7f7f",
            linewidth=1.35,
            alpha=0.95,
            label="Trace bandwidth",
            zorder=3,
        )
    if any(v is not None for v in thr):
        ax.plot(
            steps,
            [v if v is not None else float("nan") for v in thr],
            color="#ff7f0e",
            linewidth=1.2,
            alpha=0.9,
            linestyle="--",
            label="Measured throughput",
            zorder=3,
        )
    ax.plot(
        steps,
        selected,
        color="#1f77b4",
        linewidth=1.6,
        marker="o",
        markersize=2.2,
        label="ABR selected bitrate",
        zorder=4,
    )
    # Mark whether selected was present in cache
    for r in rows:
        if r["step"] is None or r["selected_bitrate_kbps"] is None:
            continue
        sel = float(r["selected_bitrate_kbps"])
        present = present_by_step.get(int(r["step"]), set())
        if sel in present:
            ax.scatter([r["step"]], [sel], s=10, c="#2ca02c", zorder=5)
        else:
            ax.scatter([r["step"]], [sel], s=14, c="#d62728", marker="x", zorder=5)
    ax.set_ylabel("Bitrate / BW (kbps)")
    y_vals = [float(v) for v in selected if v is not None]
    y_vals.extend(float(v) for v in bw if v is not None)
    y_vals.extend(float(v) for v in thr if v is not None)
    y_max = max([float(max(BITRATE_LADDER_KBPS))] + y_vals) if y_vals else float(max(BITRATE_LADDER_KBPS))
    ax.set_ylim(0, y_max * 1.08)
    ladder_ticks = list(BITRATE_LADDER_KBPS)
    ax.set_yticks(ladder_ticks)
    ax.grid(True, alpha=0.3)
    ax.legend(
        handles=[
            plt.Line2D([0], [0], color="#7f7f7f", label="Trace bandwidth"),
            plt.Line2D([0], [0], color="#ff7f0e", linestyle="--", label="Measured throughput"),
            plt.Line2D([0], [0], color="#1f77b4", marker="o", label="ABR selected"),
            plt.Line2D([0], [0], color="#2ca02c", marker="o", linestyle="None", label="Selected ∈ cache"),
            plt.Line2D([0], [0], color="#d62728", marker="x", linestyle="None", label="Selected ∉ cache"),
            Patch(facecolor=colors[0], alpha=0.85, label="Cache presence (panel above)"),
        ],
        loc="upper right",
        fontsize=7,
    )

    # --- Panel 3: buffer occupancy
    ax_b = axes[2]
    buffer = [
        _to_float(r.get("buffer_s"))
        for r in rows
        if r["step"] is not None
    ]
    if any(v is not None for v in buffer):
        ax_b.plot(
            steps,
            [v if v is not None else float("nan") for v in buffer],
            color="#9467bd",
            linewidth=1.4,
            label="Buffer",
        )
    ax_b.set_ylabel("Buffer (s)")
    buf_vals = [float(v) for v in buffer if v is not None]
    if buf_vals:
        ax_b.set_ylim(0, max(buf_vals) * 1.08)
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper right", fontsize=7)

    # --- Panel 4: segment cache hit/miss for the chosen quality
    ax2 = axes[3]
    ax2.step(steps, hits, where="post", color="#d62728", linewidth=1.2)
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["miss", "hit"])
    ax2.set_xlabel("Step (segment)")
    ax2.set_ylabel("Cache hit\n(selected)")
    ax2.grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=_default_runs_dir())
    ap.add_argument(
        "--experiment-id",
        default="optimized_ppo_c1",
        help="Experiment folder under runs/ (default: optimized_ppo_c1 — placement varies).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: outputs/session_abr_edge/<experiment_id>",
    )
    ap.add_argument("--episode-id", default=None, help="Pin a specific episode; else auto-select.")
    ap.add_argument("--run-id", default=None, help="Restrict search to one run directory name.")
    ap.add_argument(
        "--select",
        default="cache_presence",
        choices=("cache_presence", "edge_dynamics", "qoe_avg", "reward_avg"),
        help="How to pick the session when --episode-id is omitted. "
        "cache_presence (default) maximizes diversity/changes of qualities actually "
        "in the MEC cache; qoe_avg/reward_avg pick peak score.",
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument(
        "--tag",
        default="",
        help="Optional filename suffix (e.g. dynamic → session_by_step_dynamic.csv). "
        "Empty keeps default names (overwrites).",
    )
    args = ap.parse_args()

    if not str(args.experiment_id).startswith("optimized"):
        print(
            f"Warning: this materializer is intended for optimized mode "
            f"(got experiment_id={args.experiment_id!r}).",
            file=sys.stderr,
        )

    exp_dir = args.runs_dir / args.experiment_id
    if not exp_dir.is_dir():
        print(f"Experiment dir not found: {exp_dir}", file=sys.stderr)
        return 1

    out_dir = args.output_dir
    if out_dir is None:
        root = Path(__file__).resolve().parents[1]
        out_dir = root / "outputs" / "session_abr_edge" / args.experiment_id

    run_dir, episode_csv, summary, selection = find_best_episode(
        exp_dir,
        select=args.select,
        episode_id=args.episode_id,
        run_id=args.run_id,
    )
    rows = materialize_session_rows(episode_csv)
    if not rows:
        print(f"No steps in {episode_csv}", file=sys.stderr)
        return 1

    fields = [
        "experiment_id",
        "run_id",
        "node_id",
        "episode_id",
        "step",
        "selected_bitrate_kbps",
        "selected_quality_idx",
        "cache_hit",
        "cache_present_bitrates_kbps",
        "cache_present_count",
        "controller_allowed_bitrates_kbps",
        "controller_allowed_count",
        "edge_allowed_bitrates_kbps",
        "edge_max_allowed_kbps",
        "edge_allowed_count",
        "controller_allowed_mask",
        "available_mask",
        "throughput_kbps",
        "trace_bandwidth_kbps",
        "trace_bandwidth_start_kbps",
        "trace_file",
        "trace_start_idx",
        "buffer_s",
        "latency_ms",
        "reward",
        "qoe",
        "cost",
        "trace_id",
    ]
    tag = str(args.tag or "").strip().strip("_")
    suffix = f"_{tag}" if tag else ""

    csv_path = out_dir / f"session_by_step{suffix}.csv"
    write_csv(csv_path, rows, fields)

    intervals = presence_intervals(rows, "cache_present_bitrates_kbps")
    intervals_path = out_dir / f"cache_presence_intervals{suffix}.csv"
    write_csv(
        intervals_path,
        intervals,
        ["bitrate_kbps", "start_step", "end_step", "n_steps"],
    )

    eid = str(summary.get("episode_id") or rows[0]["episode_id"])
    title = (
        f"{args.experiment_id} — episode {eid} "
        f"(select={args.select}; qoe_avg={summary.get('qoe_avg')}; "
        f"trace={summary.get('trace_id', '')})"
    )
    plot_path = out_dir / "plots" / f"abr_vs_edge_allocation{suffix}.png"
    plotted = False
    if not args.no_plots:
        plotted = plot_session(rows, plot_path, title=title)

    # Per-bitrate total dwell time
    dwell: dict[int, int] = {b: 0 for b in BITRATE_LADDER_KBPS}
    for iv in intervals:
        dwell[int(iv["bitrate_kbps"])] += int(iv["n_steps"])

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": args.experiment_id,
        "run_id": run_dir.name,
        "episode_id": eid,
        "selection": selection,
        "summary": summary,
        "source_csv": str(episode_csv),
        "n_steps": len(rows),
        "cache_dwell_steps_by_bitrate_kbps": {str(k): v for k, v in dwell.items() if v > 0},
        "tag": tag or None,
        "outputs": {
            f"session_by_step{suffix}.csv": str(csv_path),
            f"cache_presence_intervals{suffix}.csv": str(intervals_path),
            "plot": str(plot_path) if plotted else None,
        },
        "notes": [
            "cache_present_bitrates_kbps = qualities actually in the MEC segment cache "
            "(available_mask) — use this for 'how long each rep stayed on the edge'.",
            "controller_allowed_bitrates_kbps = placement policy allow mask (may differ "
            "from what is currently cached).",
            "edge_allowed_* columns are aliases of cache presence for back-compat.",
            "throughput_kbps = measured download throughput (segment_bytes / payload_s).",
            "trace_bandwidth_kbps = time-weighted mean of the network trace samples "
            "consumed while downloading each segment (replay of TraceDrivenPlayerAdapter).",
            "trace_bandwidth_start_kbps = instantaneous trace sample at the start of the step.",
            "full_mec bootstraps the full ladder after a few steps; optimized typically "
            "keeps a sparse, time-varying subset — prefer optimized_* experiments.",
        ],
    }
    meta_path = out_dir / f"session_meta{suffix}.json"
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {csv_path} ({len(rows)} steps)")
    print(f"Wrote {intervals_path} ({len(intervals)} intervals)")
    if plotted:
        print(f"Wrote {plot_path}")
    print(f"Wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
