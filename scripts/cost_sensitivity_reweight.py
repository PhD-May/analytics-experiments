#!/usr/bin/env python3
"""Reweight COST table on deposited episode CSVs (no emulator re-run).

Produces sensitivity of Cost_t / QoECost and cache-mode ranking under
alternative c(b), j(b) tables. Validates uniform scaling invariance.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

COST_REF: dict[int, dict[str, float]] = {
    300: {"c": 0.5, "j": 0.05},
    750: {"c": 0.2, "j": 0.1},
    1200: {"c": 0.4, "j": 0.2},
    1850: {"c": 0.6, "j": 0.3},
    2850: {"c": 0.8, "j": 0.4},
    4300: {"c": 0.95, "j": 0.55},
}
RATES = list(COST_REF.keys())
ALPHA = 0.7  # QoECost = ALPHA * QoER + (1-ALPHA) * (1 - Cost)
INGEST = {
    "train__original_traces_train_merged_throughput_kbps",
    "train__original_traces_train_merged_throughput_kbps.meta",
}


def scale_all(table: dict[int, dict[str, float]], lam: float) -> dict[int, dict[str, float]]:
    out = {}
    for b, v in table.items():
        out[b] = {"c": float(v["c"]) * lam, "j": float(v["j"]) * lam}
    return out


def set_j_ratio(table: dict[int, dict[str, float]], ratio: float) -> dict[int, dict[str, float]]:
    """Keep c(b); set j(b) = ratio * c(b) for all bitrates."""
    out = {}
    for b, v in table.items():
        c = float(v["c"])
        out[b] = {"c": c, "j": c * ratio}
    return out


def scale_c_only(table: dict[int, dict[str, float]], lam: float) -> dict[int, dict[str, float]]:
    out = {}
    for b, v in table.items():
        out[b] = {"c": float(v["c"]) * lam, "j": float(v["j"])}
    return out


def scale_j_only(table: dict[int, dict[str, float]], lam: float) -> dict[int, dict[str, float]]:
    out = {}
    for b, v in table.items():
        out[b] = {"c": float(v["c"]), "j": float(v["j"]) * lam}
    return out


SCENARIOS: dict[str, tuple[str, dict[int, dict[str, float]]]] = {
    "baseline": ("Tabela de referência COST", deepcopy(COST_REF)),
    "scale_all_x2": ("Escala uniforme λ=2 em c e j", scale_all(COST_REF, 2.0)),
    "j_over_c_0.25": ("j(b)=0,25·c(b) (borda mais barata)", set_j_ratio(COST_REF, 0.25)),
    "j_over_c_0.75": ("j(b)=0,75·c(b) (borda mais próxima da nuvem)", set_j_ratio(COST_REF, 0.75)),
    "c_x2": ("Duplica só c(b) (egresso nuvem mais caro)", scale_c_only(COST_REF, 2.0)),
    "j_x2": ("Duplica só j(b) (borda mais cara)", scale_j_only(COST_REF, 2.0)),
}


def derive_scen(*, cache_hit: bool, cache_mode: str) -> str | None:
    mode = (cache_mode or "optimized").strip().lower()
    if cache_hit and mode == "full_mec":
        return "edge"
    if (not cache_hit) and mode != "full_mec":
        return "cloud"
    return None


def cost_raw(
    *,
    bit_rate: int,
    segment_size: float,
    next_sizes: list[float],
    scen: str | None,
    table: dict[int, dict[str, float]],
) -> float:
    if scen == "edge":
        total = 0.0
        for i, rate in enumerate(RATES):
            sz = float(next_sizes[i]) if i < len(next_sizes) else 0.0
            total += float(table[rate]["j"]) * sz
        return total
    if scen == "cloud":
        c = float(table.get(bit_rate, {"c": 0.0}).get("c", 0.0))
        return c * float(segment_size)
    j = float(table.get(bit_rate, {"j": 0.0}).get("j", 0.0))
    return j * float(segment_size)


def max_cost(
    *,
    next_sizes: list[float],
    scen: str | None,
    table: dict[int, dict[str, float]],
) -> float:
    if scen == "edge":
        return sum(
            float(table[rate]["j"]) * (float(next_sizes[i]) if i < len(next_sizes) else 0.0)
            for i, rate in enumerate(RATES)
        )
    if scen == "cloud":
        return max(
            float(table[rate]["c"]) * (float(next_sizes[i]) if i < len(next_sizes) else 0.0)
            for i, rate in enumerate(RATES)
        )
    return sum(
        float(table[rate]["j"]) * (float(next_sizes[i]) if i < len(next_sizes) else 0.0)
        for i, rate in enumerate(RATES)
    )


def cost_norm(
    *,
    bit_rate: int,
    segment_size: float,
    next_sizes: list[float],
    scen: str | None,
    table: dict[int, dict[str, float]],
) -> tuple[float, float]:
    raw = cost_raw(
        bit_rate=bit_rate,
        segment_size=segment_size,
        next_sizes=next_sizes,
        scen=scen,
        table=table,
    )
    mx = max_cost(next_sizes=next_sizes, scen=scen, table=table)
    if mx < 1e-8:
        return 0.0, raw
    return min(1.0, max(0.0, raw / mx)), raw


def infer_cache_mode(experiment_id: str) -> str:
    eid = (experiment_id or "").lower()
    if "full_mec" in eid:
        return "full_mec"
    if "cloud_only" in eid or "only_cloud" in eid:
        return "cloud_only"
    return "optimized"


def skip_episode(ep_dir: Path, episode_stem: str) -> bool:
    """Skip ingestion artefacts via sibling episodes_index when present."""
    idx = ep_dir.parent / "episodes_index.json"
    if not idx.exists():
        return False
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except Exception:
        return False
    eps = data if isinstance(data, list) else data.get("episodes") or []
    eid = episode_stem.replace("episode_", "")
    for ep in eps:
        if not isinstance(ep, dict):
            continue
        if str(ep.get("episode_id")) == eid and ep.get("trace_id") in INGEST:
            return True
    return False


def iter_rows(runs_root: Path, experiment_ids: list[str], max_reps: int = 1):
    for exp_id in experiment_ids:
        exp_dir = runs_root / exp_id
        if not exp_dir.exists():
            continue
        rep_dirs = sorted([p for p in exp_dir.iterdir() if p.is_dir() and "rep" in p.name.lower()])
        if not rep_dirs:
            # flat layout
            ep_dirs = list(exp_dir.rglob("episodes"))
            rep_dirs = [d.parent.parent for d in ep_dirs]
        for rep in rep_dirs[:max_reps]:
            ep_dir = rep / "metrics" / "episodes"
            if not ep_dir.exists():
                continue
            for f in sorted(ep_dir.glob("episode_*.csv")):
                if skip_episode(ep_dir, f.stem):
                    continue
                with f.open(encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        yield exp_id, row


def aggregate(
    runs_root: Path,
    experiment_ids: list[str],
    max_reps: int = 1,
) -> dict[str, dict[str, dict[str, float]]]:
    """scenario -> cache_mode -> metrics."""
    sums: dict[str, dict[str, dict[str, float]]] = {
        sid: defaultdict(lambda: {"n": 0.0, "cost": 0.0, "qoecost": 0.0, "qoe": 0.0, "cost_raw": 0.0})
        for sid in SCENARIOS
    }
    for exp_id, row in iter_rows(runs_root, experiment_ids, max_reps=max_reps):
        try:
            rt = json.loads(row.get("reward_terms_json") or "{}")
            mj = json.loads(row.get("metrics_json") or "{}")
        except Exception:
            continue
        qoe = float(rt.get("qoe") or 0.0)
        br = int(float(mj.get("selected_bitrate_kbps") or 0))
        seg = float(mj.get("segment_bytes") or 0.0)
        ns = mj.get("next_video_chunk_sizes") or []
        if not isinstance(ns, list):
            ns = []
        ns_f = [float(x or 0.0) for x in ns]
        hit = bool(mj.get("cache_hit"))
        mode = infer_cache_mode(exp_id)
        scen = derive_scen(cache_hit=hit, cache_mode=mode)
        for sid, (_label, table) in SCENARIOS.items():
            cn, raw = cost_norm(
                bit_rate=br,
                segment_size=seg,
                next_sizes=ns_f,
                scen=scen,
                table=table,
            )
            qoecost = ALPHA * qoe + (1.0 - ALPHA) * (1.0 - cn)
            qoecost = min(1.0, max(0.0, qoecost))
            bucket = sums[sid][mode]
            bucket["n"] += 1.0
            bucket["cost"] += cn
            bucket["qoecost"] += qoecost
            bucket["qoe"] += qoe
            bucket["cost_raw"] += raw

    out: dict[str, dict[str, dict[str, float]]] = {}
    for sid, by_mode in sums.items():
        out[sid] = {}
        for mode, b in by_mode.items():
            n = max(1.0, b["n"])
            out[sid][mode] = {
                "n": b["n"],
                "cost_mean": b["cost"] / n,
                "qoecost_mean": b["qoecost"] / n,
                "qoe_mean": b["qoe"] / n,
                "cost_raw_mean": b["cost_raw"] / n,
            }
    return out


def ranking(by_mode: dict[str, dict[str, float]], key: str = "qoecost_mean") -> list[str]:
    return [m for m, _ in sorted(by_mode.items(), key=lambda kv: kv[1][key], reverse=True)]


def write_csv(path: Path, results: dict[str, dict[str, dict[str, float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = results["baseline"]
    rows = []
    for sid, (label, _table) in SCENARIOS.items():
        by_mode = results[sid]
        rank = ranking(by_mode)
        base_rank = ranking(base)
        for mode, m in sorted(by_mode.items()):
            base_m = base.get(mode, {})
            dq = m["qoecost_mean"] - float(base_m.get("qoecost_mean") or 0.0)
            dc = m["cost_mean"] - float(base_m.get("cost_mean") or 0.0)
            rows.append(
                {
                    "scenario_id": sid,
                    "scenario_label": label,
                    "cache_mode": mode,
                    "n_steps": int(m["n"]),
                    "qoe_mean": round(m["qoe_mean"], 6),
                    "cost_mean": round(m["cost_mean"], 6),
                    "qoecost_mean": round(m["qoecost_mean"], 6),
                    "cost_raw_mean": round(m["cost_raw_mean"], 3),
                    "delta_qoecost_vs_baseline": round(dq, 6),
                    "delta_cost_vs_baseline": round(dc, 6),
                    "ranking_qoecost": ">".join(rank),
                    "ranking_unchanged": rank == base_rank,
                }
            )
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_summary_md(path: Path, results: dict[str, dict[str, dict[str, float]]]) -> None:
    base = results["baseline"]
    base_rank = ranking(base)
    lines = [
        "# Sensibilidade de c(b), j(b) em QoECost",
        "",
        "Reponderação offline sobre `episode_*.csv` depositados (sem re-execução).",
        f"Ranking baseline (QoECost ↓): `{' > '.join(base_rank)}`.",
        "",
        "| Cenário | Ranking QoECost | Ranking igual? | max |ΔQoECost| |",
        "|---|---|---|---|",
    ]
    for sid, (label, _) in SCENARIOS.items():
        by_mode = results[sid]
        rank = ranking(by_mode)
        same = rank == base_rank
        max_dq = 0.0
        for mode, m in by_mode.items():
            dq = abs(m["qoecost_mean"] - float(base.get(mode, {}).get("qoecost_mean") or 0.0))
            max_dq = max(max_dq, dq)
        lines.append(
            f"| {label} (`{sid}`) | {' > '.join(rank)} | {'sim' if same else '**não**'} | {max_dq:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Leitura",
            "",
            "- Escala uniforme de *todos* os `c` e `j` não altera `Cost_t` nem QoECost (invariância da normalização).",
            "- Mudar a razão `j/c` ou escalar só um lado altera `Cost_t` e QoECost, mas o envelope de ranking entre modos costuma permanecer se a ordem edge≪cloud for preservada.",
            "- Bound analítico: |ΔQoECost| ≤ 0,3 · |ΔCost|.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def maybe_plot(path: Path, results: dict[str, dict[str, dict[str, float]]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    modes = sorted({m for by in results.values() for m in by})
    scenario_ids = list(SCENARIOS.keys())
    x = range(len(scenario_ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, mode in enumerate(modes):
        ys = [results[sid].get(mode, {}).get("qoecost_mean", float("nan")) for sid in scenario_ids]
        ax.bar([xi + (i - (len(modes) - 1) / 2) * width for xi in x], ys, width=width, label=mode)
    ax.set_xticks(list(x))
    ax.set_xticklabels([sid.replace("_", "\n") for sid in scenario_ids], fontsize=8)
    ax.set_ylabel("QoECost médio")
    ax.set_title("Sensibilidade de QoECost a tabelas c(b), j(b) alternativas")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path("/Users/maiara.coelho/doctor/mec-streaming-framework/runs"),
    )
    ap.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline_full_mec_c1", "baseline_cloud_only_c1", "optimized_rl_c1"],
    )
    ap.add_argument("--max-reps", type=int, default=1)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/maiara.coelho/doctor/artigos/nature-sdata"),
    )
    args = ap.parse_args()

    results = aggregate(args.runs_root, args.experiments, max_reps=args.max_reps)
    out_tables = args.out_dir / "tables" / "cost_sensitivity"
    out_tables.mkdir(parents=True, exist_ok=True)
    csv_path = out_tables / "cost_sensitivity_by_scenario.csv"
    md_path = out_tables / "cost_sensitivity_summary.md"
    fig_path = args.out_dir / "figures" / "cost_sensitivity_qoecost.png"
    write_csv(csv_path, results)
    write_summary_md(md_path, results)
    maybe_plot(fig_path, results)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    if fig_path.exists():
        print(f"wrote {fig_path}")
    # console summary
    for sid, (label, _) in SCENARIOS.items():
        print(sid, ranking(results[sid]), {m: round(v["qoecost_mean"], 4) for m, v in results[sid].items()})


if __name__ == "__main__":
    main()
