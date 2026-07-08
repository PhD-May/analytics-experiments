# Generated outputs

CSV files and plots are produced by:

```bash
# from analytics-experiments repo root (sibling to mec-streaming-framework)
pip install -r requirements.txt
python scripts/materialize_experiment_tables.py \
  --runs-dir ../mec-streaming-framework/runs \
  --output-dir outputs/experiment_tables
```

## `experiment_tables/`

| File | Purpose |
|------|---------|
| `01_qoe_cost_by_cache_and_clients.csv` | One row per experiment; aggregate metrics (`mean`/`std`/`n`/`ic95_*`) from each `runs/<id>/aggregate.json`. |
| `02_reward_components_by_cache_and_clients.csv` | Long format: `reward_terms` keys, mean and std **across runs** (repetitions). |
| `03_qoe_cost_vs_clients.csv` | Long format for `qoe_avg`, `total_cost_term`, `total_transmission_cost_raw`, `total_bytes_cloud` vs `clients`. |
| `04_baseline_bitrate_evolution_by_step.csv` | Mean `selected_bitrate_kbps` per `step` (mean over clients per run, then mean/std across runs); only experiments matching `--bitrate-experiment-regex` (default `^baseline_`). |
| `manifest.json` | Generation metadata, warnings, and pointers to `baseline_vs_ppo/`. |

## `baseline_vs_ppo/`

Baseline vs optimized PPO on the **val holdout** (same experiments as `baseline_*` and `optimized_ppo_*`).

| File | Purpose |
|------|---------|
| `comparison.csv` | Long format: group (`full_mec`, `cloud_only`, `optimized_ppo`) × clients × metric with mean/std/IC95. |
| `delta_ppo_vs_baselines.csv` | PPO vs full_mec and cloud_only (% delta) per clients × metric. |
| `summary.json` | Experiment list and delta summary for notebooks. |
| `plots/*.svg` (or `.png`) | Bar charts: QoE, reward, rebuffer, cost term by client count. |

Use `--baseline-vs-ppo-dir` to override the default sibling directory. Use `--no-plots` to skip chart generation.

## `train_vs_test/`

Optimized PPO pipeline: collect (`optimized_dummy_c*`) vs eval (`optimized_ppo_c*`).

| File | Purpose |
|------|---------|
| `episodes_by_phase.csv` | Per-episode QoE, reward, cost, rebuffer (train + val phases). |
| `offline_training_curves.csv` | PPO offline training loss per epoch (`runs/_artifacts/training_log_c*.json`). |
| `trace_coverage.csv` | Train/val trace pool coverage per run vs `trace_split_manifest.json`. |
| `summary.json` | Aggregated QoE/cost means and global coverage stats. |

Also runnable standalone: `python scripts/train_vs_test_report.py --runs-dir ../mec-streaming-framework/runs`.

**Prerequisite:** for each experiment, run aggregation in the framework repo:

`python -m runner aggregate-repetitions <experiment_id>`

The aggregator includes only `summary_global.json` files with `experiences_count > 0`
(see `repetition_run_ids` in `aggregate.json`). Tables `02` and `04` use those same run
folders when `aggregate.json` lists `repetition_run_ids`.

See [runner README (aggregate-repetitions)](../../mec-streaming-framework/runner/README.md) in the sibling `mec-streaming-framework` clone (INFRA-3.3).

Notebooks under `../notebooks/` read these CSVs only (no direct access to `runs/` required once materialized).

## Metrics for cloud vs MEC comparison

After the **cloud miss delay** model update (emulator + export), use:

| Metric in `01_...csv` | Meaning |
|-----------------------|---------|
| **`total_transmission_cost_raw_mean`** | Sum per run of `reward_terms.cost_raw` (= `delay_factor × j × bytes`). **Primary cost chart** for cloud vs MEC. |
| **`total_bytes_cloud_mean`** | Bytes fetched from cloud path (volume). |
| **`total_cost_term_mean`** | Sum of normalized `reward_terms.cost` (0..1 per step). Penalizes cloud more after the fix, but can saturate at 1.0. |
| **`qoe_avg_mean`** | Mean QoE per experience; should diverge after player applies 10× delivery on cache miss. |

Legacy runs (before re-export) may lack `total_transmission_cost_raw` in `summary_global.json`; re-run baselines and `export-summaries`, then `aggregate-repetitions` + materialize.

## Re-run after emulator / export changes

```bash
cd mec-streaming-framework
source .venv/bin/activate
COMPOSE_BUILD=1 ./experiments/start_infra.sh   # if Docker images changed
./experiments/run_all_baselines.sh

for exp in baseline_full_mec_c1 baseline_full_mec_c2 baseline_full_mec_c5 \
           baseline_cloud_only_c1 baseline_cloud_only_c2 baseline_cloud_only_c5; do
  python -m runner aggregate-repetitions "$exp"
done

cd ../analytics-experiments && source .venv/bin/activate
python scripts/materialize_experiment_tables.py \
  --runs-dir ../mec-streaming-framework/runs \
  --output-dir outputs/experiment_tables
```
