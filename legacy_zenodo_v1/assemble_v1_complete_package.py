#!/usr/bin/env python3
"""Merge the v1 core package and raw-record staging into one complete deposit."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PACKAGE_NAME = "mec-abr-mec-dataset-v1"
RAW_STAGING_NAME = "mec-abr-mec-dataset-v1-raw-complement"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_actual_raw_inventory(package: Path) -> dict[str, int]:
    run_inventory = package / "metadata" / "run_inventory.csv"
    with run_inventory.open(encoding="utf-8", newline="") as handle:
        runs = list(csv.DictReader(handle))

    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "set": "",
            "repetitions": 0,
            "experiences_sum": 0,
            "episode_csv_files": 0,
            "episode_csv_bytes": 0,
            "parquet_bytes": 0,
            "mobility_jsonl_files": 0,
            "mobility_jsonl_lines": 0,
            "mobility_jsonl_bytes": 0,
        }
    )
    for run in runs:
        experiment_id = run["experiment_id"]
        row = grouped[experiment_id]
        row["set"] = run["set"]
        row["repetitions"] += 1
        row["experiences_sum"] += int(run["summary_experiences_count"])
        row["episode_csv_files"] += int(run["source_episode_csv_files"])
        row["episode_csv_bytes"] += int(run["source_episode_csv_bytes"])
        row["parquet_bytes"] += int(run["parquet_bytes"])
        mobility_lines = int(run["mobility_event_lines"])
        if mobility_lines:
            row["mobility_jsonl_files"] += 1
            row["mobility_jsonl_lines"] += mobility_lines
            mobility = (
                package
                / "data"
                / f"set_{run['set']}"
                / experiment_id
                / run["run_id"]
                / "mobility_events.jsonl"
            )
            row["mobility_jsonl_bytes"] += mobility.stat().st_size

    output_rows: list[dict[str, Any]] = []
    for experiment_id, values in grouped.items():
        clients_match = experiment_id.rsplit("_c", 1)
        if len(clients_match) == 2 and clients_match[1].isdigit():
            clients = int(clients_match[1])
        else:
            suffix = experiment_id.rsplit("_", 1)[-1]
            clients = int(suffix[1:]) if suffix.startswith("n") else int(suffix)
        repetitions = int(values["repetitions"])
        output_rows.append(
            {
                "experiment_id": experiment_id,
                "set": values["set"],
                "clients": clients,
                "repetitions": repetitions,
                "experiences_sum": values["experiences_sum"],
                "experiences_mean_per_rep": values["experiences_sum"] / repetitions,
                "episode_csv_files": values["episode_csv_files"],
                "episode_csv_bytes": values["episode_csv_bytes"],
                "parquet_bytes": values["parquet_bytes"],
                "mobility_jsonl_files": values["mobility_jsonl_files"],
                "mobility_jsonl_lines": values["mobility_jsonl_lines"],
                "mobility_jsonl_bytes": values["mobility_jsonl_bytes"],
            }
        )
    output_rows.sort(key=lambda row: (int(row["set"]), str(row["experiment_id"])))
    fields = [
        "experiment_id",
        "set",
        "clients",
        "repetitions",
        "experiences_sum",
        "experiences_mean_per_rep",
        "episode_csv_files",
        "episode_csv_bytes",
        "parquet_bytes",
        "mobility_jsonl_files",
        "mobility_jsonl_lines",
        "mobility_jsonl_bytes",
    ]
    write_csv(package / "metadata" / "raw_run_inventory.csv", output_rows, fields)
    return {
        "experiments": len(output_rows),
        "repetitions": sum(int(row["repetitions"]) for row in output_rows),
        "summary_experiences_count": sum(
            int(row["experiences_sum"]) for row in output_rows
        ),
        "episode_csv_files": sum(int(row["episode_csv_files"]) for row in output_rows),
        "source_episode_csv_bytes": sum(
            int(row["episode_csv_bytes"]) for row in output_rows
        ),
        "parquet_bytes": sum(int(row["parquet_bytes"]) for row in output_rows),
        "mobility_event_lines": sum(
            int(row["mobility_jsonl_lines"]) for row in output_rows
        ),
    }


def write_manifest(package: Path, totals: dict[str, int]) -> dict[str, Any]:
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
        "build_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0",
        "scope": "complete",
        "record_totals": totals,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    path = package / "metadata" / "package_manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def write_archive(package: Path) -> tuple[Path, str]:
    archive = package.parent / f"{PACKAGE_NAME}.zip"
    archive.unlink(missing_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                arcname = (Path(PACKAGE_NAME) / path.relative_to(package)).as_posix()
                zf.write(path, arcname=arcname)
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in archive: {bad}")
    checksum = sha256_file(archive)
    (archive.parent / f"{archive.name}.sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="utf-8"
    )
    return archive, checksum


def main() -> int:
    analytics = Path(__file__).resolve().parents[1]
    zenodo = analytics.parent / "artigos" / "nature-sdata" / "zenodo_package"
    package = zenodo / PACKAGE_NAME
    raw = zenodo / RAW_STAGING_NAME
    if not package.is_dir() or not raw.is_dir():
        raise RuntimeError("Build both the v1 core package and raw staging before assembly")

    copy_tree(raw / "data", package / "data")
    copy_tree(raw / "provenance", package / "provenance")
    cost_sensitivity = (
        analytics.parent / "artigos" / "nature-sdata" / "tables" / "cost_sensitivity"
    )
    if cost_sensitivity.is_dir():
        copy_tree(cost_sensitivity, package / "tables" / "cost_sensitivity")
    shutil.copy2(raw / "metadata" / "run_inventory.csv", package / "metadata" / "run_inventory.csv")
    shutil.copy2(
        raw / "metadata" / "data_dictionary.md",
        package / "metadata" / "raw_record_data_dictionary.md",
    )
    shutil.copy2(raw / "metadata" / "build_summary.json", package / "metadata" / "raw_build_summary.json")

    totals = write_actual_raw_inventory(package)
    readme_template = zenodo / "templates" / "README.md"
    shutil.copy2(readme_template, package / "README.md")
    manifest = write_manifest(package, totals)
    archive, checksum = write_archive(package)
    print(
        json.dumps(
            {
                "package": str(package),
                "files": manifest["file_count"],
                "bytes": manifest["total_bytes"],
                "archive": str(archive),
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": checksum,
                "record_totals": totals,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
