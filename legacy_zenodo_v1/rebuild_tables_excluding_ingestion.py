#!/usr/bin/env python3
"""Rebuild Zenodo analysis tables excluding HAS ingestion artefacts. No pandas."""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingestion_trace_filter import aggregate_metrics_excluding_ingestion  # noqa: E402
from train_vs_test_report import materialize_train_vs_test  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = (ROOT / ".." / "mec-streaming-framework" / "runs").resolve()
ZEN = (ROOT / ".." / "artigos" / "nature-sdata" / "zenodo_package" / "mec-abr-mec-dataset-v1").resolve()
MANIFEST = ZEN / "metadata" / "trace_split_manifest.json"

C1 = [
    "baseline_full_mec_c1",
    "baseline_full_mec_c2",
    "baseline_full_mec_c5",
    "baseline_cloud_only_c1",
    "baseline_cloud_only_c2",
    "baseline_cloud_only_c5",
    "optimized_dummy_c1",
    "optimized_dummy_c2",
    "optimized_dummy_c5",
    "optimized_ppo_c1",
    "optimized_ppo_c2",
    "optimized_ppo_c5",
]

BVP_METRICS = [
    ("qoe_avg", "QoE"),
    ("reward_avg", "Reward"),
    ("total_rebuffer_s", "Rebuffer (s)"),
    ("total_cost_term", "Cost term"),
    ("total_transmission_cost_raw", "Tx cost raw"),
    ("total_bytes_cloud", "Bytes cloud"),
    ("latency_ms_p95", "Latency p95 (ms)"),
]
SCALE_EXP_RE = re.compile(r"^scale_(baseline|optimized)_(.+)_(\d+)$")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = []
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
            w.writerow({k: r.get(k, "") for k in fieldnames})


def flatten_agg(experiment_id: str, cache_mode: str, clients: int | None, agg: dict[str, Any]) -> dict[str, Any]:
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


def cache_mode(eid: str) -> str:
    e = eid.lower()
    if "full_mec" in e:
        return "full_mec"
    if "cloud_only" in e:
        return "cloud_only"
    if "optimized" in e:
        return "optimized"
    return "unknown"


def clients_of(eid: str, exp: Path) -> int | None:
    m = re.search(r"_c(\d+)$", eid)
    if m:
        return int(m.group(1))
    env = None
    for child in sorted(p for p in exp.iterdir() if p.is_dir()):
        p = child / "configs" / "env.json"
        if p.is_file():
            env = json.loads(p.read_text())
            break
    if isinstance(env, dict) and env.get("CLIENTS_PER_NODE") is not None:
        return int(float(env["CLIENTS_PER_NODE"]))
    return None


def included_ids(exp: Path) -> set[str] | None:
    agg_path = exp / "aggregate.json"
    if not agg_path.is_file():
        return None
    agg = json.loads(agg_path.read_text())
    ids = agg.get("repetition_run_ids") or agg.get("repetitions_included")
    if not isinstance(ids, list) or not ids:
        return None
    return {str(x).strip() for x in ids if str(x).strip()}


def fieldnames_01(rows: list[dict[str, Any]]) -> list[str]:
    ordered = ["experiment_id", "cache_mode", "clients", "repetitions_found"]
    rest: set[str] = set()
    for r in rows:
        rest.update(k for k in r if k not in ordered)
    return ordered + sorted(rest, key=lambda x: (x.rsplit("_", 1)[0], x))


def group_of(eid: str) -> str | None:
    e = eid.lower()
    if e.startswith("baseline_full_mec"):
        return "full_mec"
    if e.startswith("baseline_cloud_only"):
        return "cloud_only"
    if "online_train" in e:
        return "optimized_ppo_online_train"
    if e.startswith("optimized_ppo_online"):
        return "optimized_ppo_online"
    if e.startswith("optimized_ppo"):
        return "optimized_ppo"
    return None


def main() -> int:
    warn: list[str] = []
    meta = materialize_train_vs_test(
        runs_dir=RUNS,
        out_dir=ZEN / "tables" / "train_vs_test",
        manifest_path=MANIFEST,
        warnings=warn,
    )
    print("train_vs_test episodes", meta["episode_rows"], "qoe_val", meta["summary"].get("qoe_avg_val"))
    extras = 0
    with (ZEN / "tables" / "train_vs_test" / "episodes_by_phase.csv").open() as f:
        for row in csv.DictReader(f):
            if "merged" in (row.get("trace_id") or ""):
                extras += 1
    print("extras remaining", extras)
    for w in warn:
        print("WARN", w)

    rows01: list[dict[str, Any]] = []
    for eid in C1:
        exp = RUNS / eid
        agg = json.loads((exp / "aggregate.json").read_text())
        cm = cache_mode(eid)
        rebuilt = aggregate_metrics_excluding_ingestion(exp, cache_mode=cm, run_ids=included_ids(exp))
        if rebuilt.get("metrics"):
            agg = {**agg, **rebuilt}
        rows01.append(flatten_agg(eid, cm, clients_of(eid, exp), agg))
        print(
            eid,
            "exp",
            rows01[-1].get("experiences_count_mean"),
            "qoe",
            rows01[-1].get("qoe_avg_mean"),
            "commits",
            rows01[-1].get("cache_commits_mean"),
        )

    write_csv(ZEN / "tables" / "01_qoe_cost_by_cache_and_clients.csv", rows01, fieldnames_01(rows01))
    rows03 = []
    for r in rows01:
        for metric in ("qoe_avg", "total_cost_term", "total_transmission_cost_raw", "total_bytes_cloud"):
            rows03.append(
                {
                    "experiment_id": r.get("experiment_id", ""),
                    "cache_mode": r.get("cache_mode", ""),
                    "clients": r.get("clients", ""),
                    "metric": metric,
                    "mean": r.get(f"{metric}_mean", ""),
                    "std": r.get(f"{metric}_std", ""),
                    "n": r.get(f"{metric}_n", ""),
                }
            )
    write_csv(
        ZEN / "tables" / "03_qoe_cost_vs_clients.csv",
        rows03,
        ["experiment_id", "cache_mode", "clients", "metric", "mean", "std", "n"],
    )

    comp: list[dict[str, Any]] = []
    for r in rows01:
        g = group_of(str(r.get("experiment_id") or ""))
        if g is None:
            continue
        for key, label in BVP_METRICS:
            if r.get(f"{key}_mean", "") == "" and r.get(f"{key}_std", "") == "":
                continue
            comp.append(
                {
                    "group": g,
                    "experiment_id": r.get("experiment_id"),
                    "clients": r.get("clients"),
                    "repetitions_found": r.get("repetitions_found", ""),
                    "metric": key,
                    "metric_label": label,
                    "mean": r.get(f"{key}_mean", ""),
                    "std": r.get(f"{key}_std", ""),
                    "ic95_low": r.get(f"{key}_ic95_low", ""),
                    "ic95_high": r.get(f"{key}_ic95_high", ""),
                    "n": r.get(f"{key}_n", ""),
                }
            )
    by_key: dict[tuple[int, str], dict[str, float]] = {}
    for row in comp:
        try:
            clients_i = int(row["clients"])
            mean_f = float(row["mean"])
        except (TypeError, ValueError, KeyError):
            continue
        by_key.setdefault((clients_i, str(row["metric"])), {})[str(row["group"])] = mean_f
    delta = []
    for (clients, metric), groups in sorted(by_key.items()):
        fm, ppo, cloud = groups.get("full_mec"), groups.get("optimized_ppo"), groups.get("cloud_only")
        if fm is None or ppo is None:
            continue

        def pct(a: float, b: float) -> float | None:
            return None if b == 0 else 100.0 * (a - b) / b

        delta.append(
            {
                "clients": clients,
                "metric": metric,
                "full_mec_mean": fm,
                "optimized_ppo_mean": ppo,
                "cloud_only_mean": cloud,
                "ppo_vs_full_mec_pct": pct(ppo, fm),
                "ppo_vs_cloud_only_pct": pct(ppo, cloud) if cloud is not None else None,
            }
        )
    bvp = ZEN / "tables" / "baseline_vs_ppo"
    write_csv(bvp / "comparison.csv", comp)
    write_csv(bvp / "delta_ppo_vs_baselines.csv", delta)
    summary_path = bvp / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary["n_comparison_rows"] = len(comp)
    summary["n_delta_rows"] = len(delta)
    summary["excluded_ingestion_traces"] = True
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    srows: list[dict[str, Any]] = []
    for p in sorted(RUNS.iterdir()):
        if not p.is_dir():
            continue
        m = SCALE_EXP_RE.match(p.name)
        if not m:
            continue
        kind, label, tier = m.group(1), m.group(2), int(m.group(3))
        if tier not in {1, 10, 25}:
            continue
        agg_path = p / "aggregate.json"
        if not agg_path.is_file():
            continue
        cm = label if kind == "baseline" else "optimized"
        meta = {
            "experiment_id": p.name,
            "kind": kind,
            "label": label,
            "tier": tier,
            "cache_mode": cm,
        }
        agg = json.loads(agg_path.read_text())
        rebuilt = aggregate_metrics_excluding_ingestion(p, cache_mode=cm)
        if rebuilt.get("metrics"):
            agg = {**agg, **rebuilt}
        row = {
            "experiment_id": meta["experiment_id"],
            "tier": meta["tier"],
            "kind": meta["kind"],
            "label": meta["label"],
            "cache_mode": meta["cache_mode"],
            "repetitions_found": agg.get("repetitions_found", ""),
        }
        metrics = agg.get("metrics") or {}
        if isinstance(metrics, dict):
            for key, stats in metrics.items():
                if not isinstance(stats, dict):
                    continue
                for sub in ("mean", "std", "n", "ic95_low", "ic95_high"):
                    v = stats.get(sub)
                    row[f"{key}_{sub}"] = "" if v is None else v
        srows.append(row)
    srows.sort(key=lambda r: (int(r["tier"]), str(r["experiment_id"])))
    write_csv(ZEN / "tables" / "scale_study" / "scale_experiments_aggregate.csv", srows)
    by_tier: dict[int, list[dict[str, Any]]] = {}
    for r in srows:
        by_tier.setdefault(int(r["tier"]), []).append(r)
    tier_rows = []
    for tier in sorted(by_tier):
        group = by_tier[tier]
        entry: dict[str, Any] = {
            "tier": tier,
            "experiments": len(group),
            "repetitions_min": min(int(r.get("repetitions_found") or 0) for r in group),
        }
        for metric_key in ("qoe_avg", "total_cost_term", "reward_avg", "experiences_count"):
            vals = []
            for r in group:
                v = r.get(f"{metric_key}_mean")
                if v in ("", None):
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
            if vals:
                entry[f"{metric_key}_mean_avg"] = sum(vals) / len(vals)
        tier_rows.append(entry)
    write_csv(ZEN / "tables" / "scale_study" / "scale_tier_summary.csv", tier_rows)
    print("scale rows", len(srows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
