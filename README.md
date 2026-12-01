# analytics-experiments

Repository for experiment **analysis artifacts** (tables, notebooks, plots) kept separate from the `mec-streaming-framework` codebase.

## Layout

| Path | Role |
|------|------|
| `scripts/materialize_experiment_tables.py` | Reads `mec-streaming-framework/runs/` and writes **CSV tables** + the **policy/baseline comparison** under `outputs/`. |
| `scripts/materialize_experiment_timeseries.py` | Opt-in per-`experiment_id` **bitrate/buffer vs step** CSVs + PNGs under `outputs/timeseries/`. |
| `scripts/materialize_session_abr_edge.py` | One **video session** (optimized): ABR vs MEC cache presence Gantt (`outputs/session_abr_edge/`). |
| `scripts/materialize_ppo_train_curves.py` | PPO update history (reward, entropy, losses, KL) from `optimized_rl_*` runs (also invoked by materialize). |
| `scripts/materialize_scale_study.py`, `materialize_mobility_n10.py`, `materialize_mobility_n1.py` | Scale (E3) and mobility (E4) campaigns. |
| `scripts/train_vs_test_report.py` | Train (collect, RL train phase) vs val episodes and trace coverage (also invoked by materialize). |
| `scripts/ingestion_trace_filter.py` | Episode selection: drops HAS ingestion artefacts and, in a train+val run, the training episodes. |
| `scripts/cost_sensitivity_reweight.py` | Cost-table sensitivity on episode CSVs (no emulator re-run). |
| `outputs/experiment_tables/` | Generated `01_…`–`04_…` CSVs + `manifest.json` (see `outputs/README.md`). |
| `outputs/policy_comparison/` | Full MEC, Cloud Only, Static, Popularity, exhaustive (immediate), RL without Gate and RL (PPO) on the val holdout. |
| `outputs/train_vs_test/` | Episodes by phase, PPO training curves, trace coverage. |
| `outputs/ppo_train/` | PPO update history per RL run. |
| `outputs/timeseries/` | Per-experiment bitrate & buffer time series (opt-in). |
| `outputs/session_abr_edge/` | Single-session ABR vs edge allocation CSV + plot (opt-in). |
| `notebooks/explore_experiment_outputs.ipynb` | Tables `01`–`04`, time series (5), session ABR vs edge (6). |
| `baseline_comparison/` | Legacy hand-maintained `baseline_aggregates.csv` + notes (optional). |
| `legacy_zenodo_v1/` | Frozen builders of the published v1 deposit (retired campaigns); not valid for the new ones. |

Raw run outputs live under **`mec-streaming-framework/runs/`** (usually gitignored there).

## Quick start

1. In **mec-streaming-framework**, aggregate repetitions per experiment (see `runner/README.md`, INFRA-3.3):

   ```bash
   python -m runner aggregate-repetitions baseline_full_mec_c1
   ```

2. In **this repo** (sibling checkout of `mec-streaming-framework` recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   python scripts/materialize_experiment_tables.py \
     --runs-dir ../mec-streaming-framework/runs \
     --output-dir outputs/experiment_tables
   ```

   This also writes `outputs/policy_comparison/`, `outputs/train_vs_test/` and `outputs/ppo_train/`. Use `--no-plots` to skip charts; `--skip-train-vs-test` / `--skip-ppo-train` to skip those reports.

3. Explore plots:

   ```bash
   jupyter lab notebooks/explore_experiment_outputs.ipynb
   ```

   Or use Docker:

   ```bash
   docker compose up
   ```

   Open the printed URL (token). Notebooks and `outputs/` are mounted under `/home/jovyan/work/`.

## Docker

- `docker-compose.yml` uses `jupyter/scipy-notebook` and mounts `./notebooks` and `./outputs`.
- To materialize **inside** the container, uncomment the optional `../mec-streaming-framework/runs:/data/runs:ro` volume and run the `materialize_experiment_tables.py` command with `--runs-dir /data/runs`.
