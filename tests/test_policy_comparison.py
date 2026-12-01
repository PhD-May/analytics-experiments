"""End-to-end check of the thesis-campaign materialization on a synthetic runs/ tree."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import materialize_experiment_tables as met  # noqa: E402
import materialize_ppo_train_curves as ppo_curves  # noqa: E402
import train_vs_test_report as tvt  # noqa: E402


def _make_run(runs: Path, exp: str, episodes: list[tuple[int, str, float]], *, ppo_log: bool = False) -> None:
    run = runs / exp / "20260101T000000Z__abc__rep0"
    (run / "configs").mkdir(parents=True)
    (run / "metrics" / "episodes").mkdir(parents=True)
    (run / "configs" / "env.json").write_text(json.dumps({"CLIENTS_PER_NODE": "1"}), encoding="utf-8")
    index = []
    for ep_id, phase, qoe in episodes:
        index.append(
            {
                "episode_id": str(ep_id),
                "phase": phase,
                "trace_id": f"{phase}__t{ep_id}",
                "steps": 10,
                "reward_avg": qoe,
                "qoe_avg": qoe,
                "cost_avg": 0.5,
                "cost_raw_sum": 2.0,
                "bytes_cloud_sum": 1.0,
                "total_rebuffer_s": 0.0,
            }
        )
        with (run / "metrics" / "episodes" / f"episode_{ep_id}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "reward_terms_json", "metrics_json"])
            w.writerow([1, json.dumps({"qoe": qoe, "cost": 0.5}), json.dumps({"selected_bitrate_kbps": 1200})])
    (run / "metrics" / "episodes_index.json").write_text(json.dumps({"episodes": index}), encoding="utf-8")
    (run / "metrics" / "summary_global.json").write_text(json.dumps({"latency_ms_p95": 50.0}), encoding="utf-8")
    (runs / exp / "aggregate.json").write_text(
        json.dumps({"repetitions_found": 1, "repetition_run_ids": [run.name], "metrics": {}}), encoding="utf-8"
    )
    if ppo_log:
        (run / "metrics" / "ppo_train_log.json").write_text(
            json.dumps(
                {
                    "history": [
                        {"update_idx": i, "n_decisions": 8, "mean_node_reward": 0.3 + 0.1 * i, "entropy": 1.7 - 0.1 * i,
                         "policy_loss": 0.0, "value_loss": 0.1, "approx_kl": 0.01, "clip_fraction": 0.1}
                        for i in (1, 2, 3)
                    ]
                }
            ),
            encoding="utf-8",
        )


@pytest.fixture()
def runs(tmp_path: Path) -> Path:
    r = tmp_path / "runs"
    _make_run(r, "baseline_full_mec_c1", [(1, "val", 0.8), (2, "val", 0.8)])
    _make_run(r, "baseline_cloud_only_c1", [(1, "val", 0.4), (2, "val", 0.4)])
    _make_run(r, "optimized_static_c1", [(1, "val", 0.6), (2, "val", 0.6)])
    # PPO run: weak training episodes then good validation episodes in the same run
    _make_run(r, "optimized_rl_c1", [(1, "train", 0.1), (2, "train", 0.1), (3, "train", 0.1), (4, "val", 0.9), (5, "val", 0.9)], ppo_log=True)
    _make_run(r, "optimized_collect_c1", [(1, "train", 0.2)])
    return r


def test_groups_follow_the_new_campaign_families():
    g = met.experiment_comparison_group
    assert g("optimized_rl_c1") == "rl" and g("optimized_rl_nogate_c2") == "rl_nogate"
    assert g("optimized_static_c5") == "static" and g("optimized_popularity_c1") == "popularity"
    assert g("optimized_exhaustive_c1") == "exhaustive"
    assert g("optimized_collect_c1") is None, "the training pool is not a compared series"
    assert g("scale_optimized_rl_10") is None and g("mobility_optimized_rl_n10") is None


def test_rl_metrics_use_validation_episodes_only(runs: Path, tmp_path: Path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv",
        ["x", "--runs-dir", str(runs), "--output-dir", str(out / "experiment_tables"), "--no-plots",
         "--manifest-path", str(tmp_path / "missing_manifest.json")],
    )
    assert met.main() == 0
    rows = list(csv.DictReader((out / "policy_comparison" / "comparison.csv").open()))
    qoe = {r["group"]: float(r["mean"]) for r in rows if r["metric"] == "qoe_avg"}
    assert qoe["rl"] == pytest.approx(0.9), "the 3 training episodes (qoe 0.1) must not leak into the RL result"
    assert qoe["full_mec"] == pytest.approx(0.8) and qoe["static"] == pytest.approx(0.6)
    assert "optimized_collect_c1" not in {r["experiment_id"] for r in rows}

    deltas = list(csv.DictReader((out / "policy_comparison" / "delta_rl_vs_references.csv").open()))
    vs = {d["reference_group"]: float(d["rl_vs_reference_pct"]) for d in deltas if d["metric"] == "qoe_avg"}
    assert vs["static"] == pytest.approx(50.0) and vs["cloud_only"] == pytest.approx(125.0)

    hist = list(csv.DictReader((out / "ppo_train" / "ppo_update_history.csv").open()))
    assert len(hist) == 3 and hist[0]["experiment_id"] == "optimized_rl_c1"
    manifest = json.loads((out / "experiment_tables" / "manifest.json").read_text())
    assert manifest["policy_comparison"]["comparison_rows"] > 0 and manifest["ppo_train"]["history_rows"] == 3


def test_train_vs_test_lists_both_phases_of_the_rl_run(runs: Path):
    report = tvt.build_train_vs_test_report(runs_dir=runs, manifest_path=runs / "none.json")
    phases = {(r["experiment_id"], r["phase"]) for r in report["episode_rows"]}
    assert ("optimized_rl_c1", "train") in phases and ("optimized_rl_c1", "val") in phases
    assert ("optimized_collect_c1", "train") in phases
    assert len(report["training_rows"]) == 3


def test_ppo_curves_flag_a_flat_run(runs: Path):
    rows = ppo_curves.load_ppo_history(runs)
    summary = ppo_curves._run_summary(rows)[0]
    assert summary["reward_last_quarter"] > summary["reward_first_quarter"]
    assert summary["entropy_last_quarter"] < summary["entropy_first_quarter"]
