# analytics-experiments

Repository for experiment **analysis artifacts** (tables, notebooks, plots) kept separate from the `mec-streaming-framework` codebase.

## Layout

| Path | Role |
|------|------|
| `scripts/materialize_experiment_tables.py` | Reads `mec-streaming-framework/runs/` and writes **CSV tables** + **baseline vs PPO plots** under `outputs/`. |
| `scripts/materialize_experiment_timeseries.py` | Opt-in per-`experiment_id` **bitrate/buffer vs step** CSVs + PNGs under `outputs/timeseries/`. |
| `scripts/materialize_session_abr_edge.py` | One **video session** (optimized): ABR vs MEC cache presence Gantt (`outputs/session_abr_edge/`). |
| `outputs/experiment_tables/` | Generated `01_…`–`04_…` CSVs + `manifest.json` (see `outputs/README.md`). |
| `outputs/baseline_vs_ppo/` | Baseline vs PPO comparison CSVs + bar charts (3 séries). |
| `outputs/baseline_vs_ppo_online/` | A/B opt-in: 4 séries + `delta_online_vs_offline.csv`. |
| `outputs/train_vs_test/` | Optimized pipeline: episodes train/val, offline training curves, trace coverage. |
| `outputs/online_learn/` | Online train dynamics: BC loss, step metrics, episode summaries, plots (`materialize_online_learn_curves.py`). |
| `outputs/timeseries/` | Per-experiment bitrate & buffer time series (opt-in). |
| `outputs/session_abr_edge/` | Single-session ABR vs edge allocation CSV + plot (opt-in). |
| `scripts/materialize_online_learn_curves.py` | Online BC loss + reward/hit/coverage vs step from `optimized_ppo_online_train_c*`. |
| `scripts/train_vs_test_report.py` | Train collect vs val eval report (also invoked by materialize). |
| `notebooks/explore_experiment_outputs.ipynb` | Tables `01`–`04`, time series (5), session ABR vs edge (6). |
| `baseline_comparison/` | Legacy hand-maintained `baseline_aggregates.csv` + notes (optional). |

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

   This also writes `outputs/baseline_vs_ppo/` and `outputs/train_vs_test/`. Use `--no-plots` to skip charts; `--skip-train-vs-test` to skip optimized pipeline report.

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
