"""Episode selection shared by the analysis scripts.

Drops non-session HAS ingestion artefacts that were executed as val episodes and,
for a run that trains and evaluates in the same process (phase=train followed by
phase=val), drops the training episodes so every headline metric describes the
evaluation (holdout) episodes only. Raw `episode_*.csv` dumps still contain them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXCLUDED_TRACE_IDS = frozenset(
    {
        "train__original_traces_train_merged_throughput_kbps",
        "train__original_traces_train_merged_throughput_kbps.meta",
    }
)

# Two-tailed Student t critical values for 95% CI, df = n-1 (same as runner).
_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    15: 2.131,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def is_excluded_trace_id(trace_id: Any) -> bool:
    return str(trace_id or "").strip() in EXCLUDED_TRACE_IDS


def load_episodes_index(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics" / "episodes_index.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    eps = data.get("episodes") if isinstance(data, dict) else None
    if not isinstance(eps, list):
        return []
    return [e for e in eps if isinstance(e, dict)]


def _is_training_episode_of_eval_run(ep: dict[str, Any], *, run_has_val: bool) -> bool:
    return run_has_val and str(ep.get("phase") or "") == "train"


def _run_has_val(episodes: list[dict[str, Any]]) -> bool:
    return any(str(e.get("phase") or "") == "val" for e in episodes)


def kept_episodes(run_dir: Path) -> list[dict[str, Any]]:
    """Evaluation episodes of a run (ingestion artefacts out; phase=train out when the run has val)."""
    eps = load_episodes_index(run_dir)
    has_val = _run_has_val(eps)
    return [
        e
        for e in eps
        if not is_excluded_trace_id(e.get("trace_id"))
        and not _is_training_episode_of_eval_run(e, run_has_val=has_val)
    ]


def excluded_episode_ids(run_dir: Path) -> set[str]:
    """Episode ids to ignore in analysis: ingestion artefacts and, in a train+val run, the training episodes."""
    eps = load_episodes_index(run_dir)
    has_val = _run_has_val(eps)
    out: set[str] = set()
    for e in eps:
        if is_excluded_trace_id(e.get("trace_id")) or _is_training_episode_of_eval_run(e, run_has_val=has_val):
            out.add(str(e.get("episode_id")).strip())
    return out


def skip_episode_csv(csv_path: Path, excluded_ids: set[str]) -> bool:
    stem = csv_path.stem  # episode_31
    if not stem.startswith("episode_"):
        return False
    ep_id = stem.replace("episode_", "", 1)
    return ep_id in excluded_ids or stem in excluded_ids


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    keys = sorted(_T_CRIT_95.keys())
    prev = keys[0]
    for k in keys:
        if k >= df:
            return _T_CRIT_95[k]
        prev = k
    return _T_CRIT_95[prev]


def summarize(values: list[float]) -> dict[str, Any]:
    import math

    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "variance": None,
            "std": None,
            "ic95_low": None,
            "ic95_high": None,
        }
    mean = sum(values) / n
    if n == 1:
        return {
            "n": 1,
            "mean": float(mean),
            "variance": 0.0,
            "std": 0.0,
            "ic95_low": float(mean),
            "ic95_high": float(mean),
        }
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    se = std / math.sqrt(n)
    half = _t_crit_95(n - 1) * se
    return {
        "n": int(n),
        "mean": float(mean),
        "variance": float(var),
        "std": float(std),
        "ic95_low": float(mean - half),
        "ic95_high": float(mean + half),
    }


def _num(ep: dict[str, Any], key: str) -> float | None:
    v = ep.get(key)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def run_metrics_excluding_ingestion(run_dir: Path, *, cache_mode: str) -> dict[str, float] | None:
    """Experience-weighted run metrics after dropping ingestion artefacts."""
    eps = kept_episodes(run_dir)
    if not eps:
        return None

    def steps_of(ep: dict[str, Any]) -> int:
        s = _num(ep, "steps")
        return int(s) if s is not None else 0

    total_steps = sum(steps_of(e) for e in eps)
    if total_steps <= 0:
        return None

    def wavg(key: str) -> float:
        acc = 0.0
        w = 0
        for e in eps:
            st = steps_of(e)
            v = _num(e, key)
            if v is None or st <= 0:
                continue
            acc += v * st
            w += st
        return acc / w if w else 0.0

    rebuf_s = sum((_num(e, "total_rebuffer_s") or 0.0) for e in eps)
    bytes_cloud = sum((_num(e, "bytes_cloud_sum") or 0.0) for e in eps)
    cost_raw = sum((_num(e, "cost_raw_sum") or 0.0) for e in eps)
    cost_term = sum((_num(e, "cost_avg") or 0.0) * steps_of(e) for e in eps)

    sg_path = run_dir / "metrics" / "summary_global.json"
    latency = None
    if sg_path.is_file():
        try:
            sg = json.loads(sg_path.read_text(encoding="utf-8"))
            if isinstance(sg, dict) and sg.get("latency_ms_p95") is not None:
                latency = float(sg["latency_ms_p95"])
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            latency = None

    cm = (cache_mode or "").lower()
    if "cloud" in cm:
        commits = 0.0
    elif "full_mec" in cm:
        commits = float(len(eps))
    else:
        commits = float(total_steps)

    out: dict[str, float] = {
        "cache_commits": commits,
        "experiences_count": float(total_steps),
        "qoe_avg": wavg("qoe_avg"),
        "reward_avg": wavg("reward_avg"),
        "total_bytes_cloud": bytes_cloud,
        "total_cost_term": cost_term,
        "total_rebuffer_s": rebuf_s,
        "total_rebuffer_ms": rebuf_s * 1000.0,
        "total_transmission_cost_raw": cost_raw,
    }
    if latency is not None:
        out["latency_ms_p95"] = latency
    return out


def aggregate_metrics_excluding_ingestion(
    exp_dir: Path,
    *,
    cache_mode: str,
    run_ids: set[str] | None = None,
) -> dict[str, Any]:
    per_run: list[dict[str, float]] = []
    for child in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        if run_ids is not None and child.name not in run_ids:
            continue
        if not (child / "metrics" / "episodes_index.json").is_file():
            continue
        m = run_metrics_excluding_ingestion(child, cache_mode=cache_mode)
        if m:
            per_run.append(m)
    metrics: dict[str, Any] = {}
    if not per_run:
        return {"repetitions_found": 0, "metrics": metrics}
    keys = sorted({k for row in per_run for k in row})
    for key in keys:
        vals = [row[key] for row in per_run if key in row]
        metrics[key] = summarize(vals)
    return {"repetitions_found": len(per_run), "metrics": metrics}
