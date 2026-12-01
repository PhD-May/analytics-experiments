#!/usr/bin/env python3
"""Build the raw-record complement for the 28 experiments in dataset v1.

The package converts the large per-episode CSV files to one Zstandard-compressed
Parquet file per repetition. It also preserves the compact provenance,
configuration, summary, and mobility-event files that are useful for reuse.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


PACKAGE_NAME = "mec-abr-mec-dataset-v1-raw-complement"
REP_RE = re.compile(r"__rep(\d+)$")
EPISODE_RE = re.compile(r"episode_(\d+)\.csv$")
SECRET_FRAGMENTS = ("PASSWORD", "SECRET", "TOKEN", "API_KEY")

CSV_TYPES = {
    "experiment_id": pa.string(),
    "node_id": pa.string(),
    "episode_id": pa.string(),
    "step": pa.int64(),
    "ts_ms": pa.int64(),
    "reward": pa.float64(),
    "done": pa.bool_(),
    "state_json": pa.string(),
    "action_json": pa.string(),
    "next_state_json": pa.string(),
    "metrics_json": pa.string(),
    "reward_terms_json": pa.string(),
}

COMPACT_RUN_FILES = (
    "configs",
    "manifests",
    "metrics/episodes_index.json",
    "metrics/run_status.json",
    "metrics/summary_global.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_number(path: Path) -> int:
    match = EPISODE_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unexpected episode filename: {path}")
    return int(match.group(1))


def scrub_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            upper = str(key).upper()
            sensitive = (
                upper.endswith("_URI")
                or upper.endswith("_URL")
                or any(fragment in upper for fragment in SECRET_FRAGMENTS)
            )
            clean[key] = "<redacted>" if sensitive and item else scrub_secrets(item)
        return clean
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    return value


def copy_with_scrub(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        try:
            payload = json.loads(src.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            shutil.copy2(src, dst)
            return
        dst.write_text(
            json.dumps(scrub_secrets(payload), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        shutil.copy2(src, dst)


def copy_compact_provenance(run_dir: Path, output_dir: Path) -> list[Path]:
    copied: list[Path] = []
    for relative in COMPACT_RUN_FILES:
        src = run_dir / relative
        if src.is_dir():
            for path in sorted(src.rglob("*")):
                if not path.is_file():
                    continue
                dst = output_dir / relative / path.relative_to(src)
                copy_with_scrub(path, dst)
                copied.append(dst)
        elif src.is_file():
            dst = output_dir / relative
            copy_with_scrub(src, dst)
            copied.append(dst)

    for path in sorted((run_dir / "metrics").glob("summary_*.json")):
        dst = output_dir / "metrics" / path.name
        if not dst.exists():
            copy_with_scrub(path, dst)
            copied.append(dst)

    mobility = run_dir / "metrics" / "mobility_events.jsonl"
    if mobility.is_file():
        dst = output_dir / "mobility_events.jsonl"
        shutil.copy2(mobility, dst)
        copied.append(dst)
    return copied


def convert_run_csvs(
    csv_files: list[Path],
    output: Path,
    *,
    run_id: str,
    repetition: int,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    row_count = 0
    try:
        for csv_path in csv_files:
            reader = pacsv.open_csv(
                csv_path,
                read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
                convert_options=pacsv.ConvertOptions(column_types=CSV_TYPES),
            )
            for batch in reader:
                count = batch.num_rows
                arrays = [
                    pa.array([run_id] * count, type=pa.string()),
                    pa.array([repetition] * count, type=pa.int16()),
                    pa.array([csv_path.name] * count, type=pa.string()),
                    *batch.columns,
                ]
                names = [
                    "run_id",
                    "repetition",
                    "source_episode_file",
                    *batch.schema.names,
                ]
                augmented = pa.RecordBatch.from_arrays(arrays, names=names)
                if writer is None:
                    metadata = {
                        b"dataset": PACKAGE_NAME.encode(),
                        b"source_format": b"per-episode CSV",
                        b"conversion": b"lossless typed-column conversion; JSON columns retained as strings",
                    }
                    schema = augmented.schema.with_metadata(metadata)
                    writer = pq.ParquetWriter(
                        output,
                        schema,
                        compression="zstd",
                        compression_level=6,
                        use_dictionary=[
                            "run_id",
                            "repetition",
                            "source_episode_file",
                            "experiment_id",
                            "node_id",
                            "episode_id",
                        ],
                        write_statistics=True,
                    )
                writer.write_batch(augmented)
                row_count += count
    finally:
        if writer is not None:
            writer.close()
    return row_count


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(package: Path, build_id: str) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(package.rglob("*")):
        if not path.is_file() or path.name == "package_manifest.json":
            continue
        files.append(
            {
                "path": path.relative_to(package).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {
        "package_name": PACKAGE_NAME,
        "version": "1.0.0",
        "build_id": build_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0",
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    path = package / "metadata" / "package_manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def write_documentation(package: Path) -> None:
    readme = f"""# MEC-ABR-MEC dataset v1 — raw-record complement

This complementary package contains analytically reusable raw records for the
same 28 experiments and 84 repetitions described by version 1 of the deposited
dataset. It does not add experiments or change the public derived tables.

## Contents

- `data/set_1/` and `data/set_2/`: one `segments.parquet` file per repetition,
  converted from all corresponding `episode_*.csv` files.
- `data/set_3/`: mobility event logs for the controlled-mobility repetitions.
- `provenance/`: resolved inputs, scrubbed environment snapshots, run manifests,
  episode indices, and compact run/node summaries.
- `metadata/run_inventory.csv`: source-to-output mapping and row counts.
- `metadata/v1_inventory_snapshot.csv`: original v1 inventory used to select experiments.
- `metadata/inventory_reconciliation.csv`: original versus observed file/record counts.
- `metadata/package_manifest.json`: size and SHA-256 for every packaged file.

The original nested JSON objects are retained verbatim in the Parquet string
columns. Three provenance columns were added: `run_id`, `repetition`, and
`source_episode_file`. Credentials and connection URLs in copied JSON
configuration files are replaced by `<redacted>`.

Mobility runs did not emit `episode_*.csv` files in this campaign. Their raw
mobility events, configurations, manifests, and summaries are included instead.

The original v1 inventory was a planning snapshot and differs from the run
trees now preserved: it counted 51 episodes for each long repetition, whereas
the source `episodes_index.json`, `summary_global.json`, and directories contain
50. The package reports observed counts and retains the difference in
`metadata/inventory_reconciliation.csv`; it does not synthesize a missing final
episode. The same file records the small mobility-event count difference.

## Reading the segment records

```python
import pyarrow.parquet as pq

table = pq.read_table(
    "data/set_1/baseline_cloud_only_c1/"
    "20260921T210604Z__034d480e__rep0/segments.parquet"
)
print(table.schema)
```

Parquet compression is Zstandard. The conversion preserves all 12 source CSV
columns and does not flatten the six JSON-bearing fields.

## Scope and license

Only the canonical v1 experiment identifiers listed in
`metadata/v1_inventory_snapshot.csv` are included. License: CC BY 4.0.
"""
    (package / "README.md").write_text(readme, encoding="utf-8")

    dictionary = """# Raw-record data dictionary

## Added provenance columns

- `run_id` (string): source repetition directory name.
- `repetition` (int16): repetition number parsed from `run_id`.
- `source_episode_file` (string): original `episode_<n>.csv` filename.

## Original per-segment columns

- `experiment_id`, `node_id`, `episode_id`: experiment, MEC node, and episode identifiers.
- `step` (int64): step within the episode.
- `ts_ms` (int64): recorded timestamp in milliseconds.
- `reward` (float64): scalar reward recorded by the emulator.
- `done` (boolean): terminal-step indicator.
- `state_json`, `action_json`, `next_state_json`, `metrics_json`,
  `reward_terms_json` (string): original JSON objects, retained without flattening.

## Mobility events

Each JSONL line is one event and retains the source keys, including `step`,
`type`, `client_id`, `from`, `to`, `ok`, `reason`, and `episode_id`.
"""
    (package / "metadata" / "data_dictionary.md").write_text(dictionary, encoding="utf-8")

    citation = """cff-version: 1.2.0
message: "If you use this data complement, please cite the dataset as below."
type: dataset
title: "Raw-record complement to the MEC adaptive bitrate streaming dataset v1"
authors:
  - family-names: Coelho
    given-names: Maiara de Souza
  - family-names: Melo
    given-names: Carlos Alberto Vieira Campos
version: "1.0.0"
date-released: "2026-11-12"
license: CC-BY-4.0
keywords:
  - multi-access edge computing
  - adaptive bitrate streaming
  - edge caching
  - QoE
  - reinforcement learning
  - mobility
abstract: >-
  Complementary per-segment records, run provenance, and mobility event logs
  for the 28 experiments and 84 repetitions in version 1 of the MEC adaptive
  bitrate streaming dataset.
"""
    (package / "CITATION.cff").write_text(citation, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="Remove an existing package first")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Package parent directory (defaults to the article zenodo_package directory)",
    )
    args = parser.parse_args()

    analytics = Path(__file__).resolve().parents[1]
    doctor = analytics.parent
    framework = doctor / "mec-streaming-framework"
    zenodo = doctor / "artigos" / "nature-sdata" / "zenodo_package"
    package = (args.output_dir or zenodo) / PACKAGE_NAME
    inventory_source = (
        zenodo
        / "mec-abr-mec-dataset-v1"
        / "metadata"
        / "raw_run_inventory.csv"
    )
    if not inventory_source.is_file():
        inventory_source = (
            zenodo
            / "mec-abr-mec-dataset-v2"
            / "metadata"
            / "raw_run_inventory.csv"
        )

    if args.clean and package.exists():
        shutil.rmtree(package)
    (package / "metadata").mkdir(parents=True, exist_ok=True)
    shutil.copy2(inventory_source, package / "metadata" / "v1_inventory_snapshot.csv")
    license_source = zenodo / "mec-abr-mec-dataset-v1" / "LICENSE.txt"
    shutil.copy2(license_source, package / "LICENSE.txt")
    write_documentation(package)

    with inventory_source.open(encoding="utf-8", newline="") as handle:
        canonical = list(csv.DictReader(handle))
    if len(canonical) != 28:
        raise RuntimeError(f"Expected 28 v1 experiments, found {len(canonical)}")

    run_rows: list[dict[str, Any]] = []
    for exp_index, item in enumerate(canonical, start=1):
        experiment_id = item["experiment_id"]
        set_id = int(item["set"])
        experiment_dir = framework / "runs" / experiment_id
        run_dirs = sorted(
            path
            for path in experiment_dir.iterdir()
            if path.is_dir() and REP_RE.search(path.name)
        )
        expected_reps = int(item["repetitions"])
        if len(run_dirs) != expected_reps:
            raise RuntimeError(
                f"{experiment_id}: expected {expected_reps} repetitions, found {len(run_dirs)}"
            )

        aggregate = experiment_dir / "aggregate.json"
        if aggregate.is_file():
            copy_with_scrub(
                aggregate,
                package / "provenance" / f"set_{set_id}" / experiment_id / "aggregate.json",
            )

        for run_dir in run_dirs:
            rep_match = REP_RE.search(run_dir.name)
            assert rep_match is not None
            repetition = int(rep_match.group(1))
            relative_base = Path(f"set_{set_id}") / experiment_id / run_dir.name
            data_dir = package / "data" / relative_base
            provenance_dir = package / "provenance" / relative_base
            copied = copy_compact_provenance(run_dir, provenance_dir)
            summary_path = run_dir / "metrics" / "summary_global.json"
            summary_experiences = 0
            if summary_path.is_file():
                summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
                summary_experiences = int(summary_payload.get("experiences_count", 0))

            csv_files = sorted(
                (run_dir / "metrics" / "episodes").glob("episode_*.csv"),
                key=episode_number,
            )
            source_bytes = sum(path.stat().st_size for path in csv_files)
            parquet_path = data_dir / "segments.parquet"
            rows = 0
            parquet_bytes = 0
            if csv_files:
                rows = convert_run_csvs(
                    csv_files,
                    parquet_path,
                    run_id=run_dir.name,
                    repetition=repetition,
                )
                parquet_bytes = parquet_path.stat().st_size

            mobility = data_dir / "mobility_events.jsonl"
            source_mobility = run_dir / "metrics" / "mobility_events.jsonl"
            mobility_lines = 0
            if source_mobility.is_file():
                data_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_mobility, mobility)
                with mobility.open(encoding="utf-8") as handle:
                    mobility_lines = sum(1 for _ in handle)

            run_rows.append(
                {
                    "set": set_id,
                    "experiment_id": experiment_id,
                    "run_id": run_dir.name,
                    "repetition": repetition,
                    "source_episode_csv_files": len(csv_files),
                    "segment_rows": rows,
                    "summary_experiences_count": summary_experiences,
                    "source_episode_csv_bytes": source_bytes,
                    "parquet_bytes": parquet_bytes,
                    "mobility_event_lines": mobility_lines,
                    "provenance_files": len(copied),
                }
            )
            print(
                f"[{exp_index:02d}/28] {experiment_id} rep{repetition}: "
                f"{rows:,} rows, {parquet_bytes / 1024**2:.1f} MiB"
            )

    fields = [
        "set",
        "experiment_id",
        "run_id",
        "repetition",
        "source_episode_csv_files",
        "segment_rows",
        "summary_experiences_count",
        "source_episode_csv_bytes",
        "parquet_bytes",
        "mobility_event_lines",
        "provenance_files",
    ]
    write_csv(package / "metadata" / "run_inventory.csv", run_rows, fields)

    observed_by_experiment: dict[str, dict[str, int]] = {}
    for row in run_rows:
        values = observed_by_experiment.setdefault(
            str(row["experiment_id"]),
            {
                "episode_csv_files": 0,
                "segment_rows": 0,
                "summary_experiences": 0,
                "episode_csv_bytes": 0,
                "mobility_event_lines": 0,
            },
        )
        values["episode_csv_files"] += int(row["source_episode_csv_files"])
        values["segment_rows"] += int(row["segment_rows"])
        values["summary_experiences"] += int(row["summary_experiences_count"])
        values["episode_csv_bytes"] += int(row["source_episode_csv_bytes"])
        values["mobility_event_lines"] += int(row["mobility_event_lines"])

    reconciliation: list[dict[str, Any]] = []
    for expected in canonical:
        experiment_id = expected["experiment_id"]
        observed = observed_by_experiment[experiment_id]
        reconciliation.append(
            {
                "experiment_id": experiment_id,
                "set": expected["set"],
                "inventory_episode_csv_files": expected["episode_csv_files"],
                "observed_episode_csv_files": observed["episode_csv_files"],
                "delta_episode_csv_files": (
                    observed["episode_csv_files"] - int(expected["episode_csv_files"])
                ),
                "inventory_experiences": expected["experiences_sum"],
                "observed_summary_experiences": observed["summary_experiences"],
                "observed_segment_rows": observed["segment_rows"],
                "delta_summary_experiences": (
                    observed["summary_experiences"] - int(expected["experiences_sum"])
                ),
                "inventory_mobility_event_lines": expected["mobility_jsonl_lines"],
                "observed_mobility_event_lines": observed["mobility_event_lines"],
                "delta_mobility_event_lines": (
                    observed["mobility_event_lines"]
                    - int(expected["mobility_jsonl_lines"])
                ),
            }
        )
    reconciliation_fields = [
        "experiment_id",
        "set",
        "inventory_episode_csv_files",
        "observed_episode_csv_files",
        "delta_episode_csv_files",
        "inventory_experiences",
        "observed_summary_experiences",
        "observed_segment_rows",
        "delta_summary_experiences",
        "inventory_mobility_event_lines",
        "observed_mobility_event_lines",
        "delta_mobility_event_lines",
    ]
    write_csv(
        package / "metadata" / "inventory_reconciliation.csv",
        reconciliation,
        reconciliation_fields,
    )

    totals = {
        "experiments": len(canonical),
        "repetitions": len(run_rows),
        "episode_csv_files": sum(int(row["source_episode_csv_files"]) for row in run_rows),
        "segment_rows": sum(int(row["segment_rows"]) for row in run_rows),
        "summary_experiences_count": sum(
            int(row["summary_experiences_count"]) for row in run_rows
        ),
        "source_episode_csv_bytes": sum(
            int(row["source_episode_csv_bytes"]) for row in run_rows
        ),
        "parquet_bytes": sum(int(row["parquet_bytes"]) for row in run_rows),
        "mobility_event_lines": sum(int(row["mobility_event_lines"]) for row in run_rows),
    }
    (package / "metadata" / "build_summary.json").write_text(
        json.dumps(totals, indent=2) + "\n", encoding="utf-8"
    )
    build_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = build_manifest(package, build_id)
    print(json.dumps(totals, indent=2))
    print(
        f"OK: {package} ({manifest['file_count']} files, "
        f"{manifest['total_bytes'] / 1024**3:.2f} GiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
