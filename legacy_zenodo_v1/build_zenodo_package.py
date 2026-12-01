#!/usr/bin/env python3
"""
Assemble the Zenodo / Scientific Data deposit package (light by default).

From analytics-experiments repo root:

  python scripts/build_zenodo_package.py
  python scripts/build_zenodo_package.py --with-runs-pruned
  python scripts/build_zenodo_package.py --zip

Layout matches the Data Descriptor Table 1 (tables/, metadata/, config/, artifacts/).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PACKAGE_NAME_V1 = "mec-abr-mec-dataset-v1"
PACKAGE_NAME_V2 = "mec-abr-mec-dataset-v2"

# Conjunto 1 offline (12 experiments) — v1 filter.
CONJUNTO1_OFFLINE_RE = re.compile(
    r"^(baseline_(?:full_mec|cloud_only)_c[125]|optimized_(?:dummy|ppo)_c[125])$"
)

# Conjunto 1 offline + online eval (15 experiments); train collect is separate.
CONJUNTO1_V2_RE = re.compile(
    r"^(baseline_(?:full_mec|cloud_only)_c[125]|optimized_(?:dummy|ppo)_c[125]|optimized_ppo_online_c[125])$"
)

# Scale tiers deposited (exclude N=50).
SCALE_YAML_RE = re.compile(
    r"^scale_(?:baseline_(?:full_mec|cloud_only)|optimized_(?:dummy|ppo))_(1|10|25)\.yaml$"
)

MOBILITY_OFFLINE_YAML_RE = re.compile(
    r"^mobility_(?:full_mec|cloud_only|optimized_(?:dummy|ppo))_n10\.yaml$"
)

MOBILITY_V2_YAML_RE = re.compile(
    r"^mobility_(?:full_mec|cloud_only|optimized_(?:dummy|ppo)|optimized_ppo_online(?:_train)?)_n10\.yaml$"
)

ROOT_EXP_OFFLINE_YAML_RE = re.compile(
    r"^(baseline_(?:full_mec|cloud_only)_c[125]|optimized_(?:dummy|ppo)_c[125])\.yaml$"
)

ROOT_EXP_V2_YAML_RE = re.compile(
    r"^(baseline_(?:full_mec|cloud_only)_c[125]|optimized_(?:dummy|ppo)_c[125]|optimized_ppo_online(?:_train)?_c[125])\.yaml$"
)

PRUNED_RUN_ALLOW = (
    "aggregate.json",
    "summary_global.json",
    "status.json",
    "mobility_events.jsonl",
)


def _repo_roots() -> tuple[Path, Path, Path]:
    """Return (analytics_root, framework_root, templates_dir)."""
    analytics = Path(__file__).resolve().parents[1]
    doctor = analytics.parent
    framework = doctor / "mec-streaming-framework"
    templates = doctor / "artigos" / "nature-sdata" / "zenodo_package" / "templates"
    return analytics, framework, templates


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def filter_csv_by_experiment_id(src: Path, dst: Path, pattern: re.Pattern[str]) -> int:
    """Copy CSV rows whose experiment_id matches pattern. Returns rows written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8", newline="") as fin, dst.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {src}")
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        n = 0
        for row in reader:
            eid = (row.get("experiment_id") or "").strip()
            if pattern.match(eid):
                writer.writerow(row)
                n += 1
    return n


def copy_tree_selective(
    src: Path,
    dst: Path,
    *,
    include_suffixes: tuple[str, ...] = (".csv", ".json"),
    exclude_names: frozenset[str] | None = None,
) -> list[Path]:
    """Copy files under src matching suffixes; skip plots dirs by default via exclude."""
    exclude_names = exclude_names or frozenset()
    copied: list[Path] = []
    if not src.is_dir():
        return copied
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(src)
        if any(part in exclude_names for part in rel.parts):
            continue
        if path.suffix.lower() not in include_suffixes and path.name not in (
            "README.md",
        ):
            # allow .csv/.json only unless explicitly listed
            if path.suffix.lower() not in include_suffixes:
                continue
        out = dst / rel
        copy_file(path, out)
        copied.append(out)
    return copied


def scrub_env_json(path: Path) -> None:
    """Remove likely secrets from a copied env.json in place."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(data, dict):
        return
    secret_keys = {
        "MONGO_URI",
        "MONGO_PASSWORD",
        "REDIS_PASSWORD",
        "RABBITMQ_URL",
        "AMQP_URL",
        "PASSWORD",
        "TOKEN",
        "API_KEY",
        "SECRET",
    }
    changed = False
    for k in list(data.keys()):
        ku = str(k).upper()
        if ku in secret_keys or any(s in ku for s in ("PASSWORD", "SECRET", "TOKEN", "URI")):
            if isinstance(data[k], str) and data[k]:
                data[k] = "<redacted>"
                changed = True
    if changed:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def collect_experiment_ids_for_runs(
    framework: Path, *, root_yaml_re: re.Pattern[str], mobility_yaml_re: re.Pattern[str]
) -> list[str]:
    """Deposited campaign experiment folder names."""
    ids: list[str] = []
    for p in sorted((framework / "experiments").glob("*.yaml")):
        if root_yaml_re.match(p.name):
            ids.append(p.stem)
    for p in sorted((framework / "experiments" / "scale").glob("*.yaml")):
        if SCALE_YAML_RE.match(p.name):
            ids.append(p.stem)
    for p in sorted((framework / "experiments" / "mobility").glob("*.yaml")):
        if mobility_yaml_re.match(p.name):
            ids.append(p.stem)
    return ids


def copy_pruned_runs(framework: Path, dest_runs: Path, experiment_ids: Iterable[str]) -> int:
    """Copy pruned run artifacts. Returns number of files copied."""
    n_files = 0
    runs_root = framework / "runs"
    for eid in experiment_ids:
        exp_dir = runs_root / eid
        if not exp_dir.is_dir():
            print(f"WARN: missing runs/{eid}", file=sys.stderr)
            continue
        # aggregate at experiment level
        for name in ("aggregate.json",):
            src = exp_dir / name
            if src.is_file():
                copy_file(src, dest_runs / eid / name)
                n_files += 1
        # each repetition
        for run_dir in sorted(exp_dir.iterdir()):
            if not run_dir.is_dir() or run_dir.name.startswith("_"):
                continue
            if "rep" not in run_dir.name:
                continue
            rel_base = dest_runs / eid / run_dir.name
            # configs (scrub env)
            cfg = run_dir / "configs"
            if cfg.is_dir():
                for f in cfg.rglob("*"):
                    if f.is_file():
                        out = rel_base / "configs" / f.relative_to(cfg)
                        copy_file(f, out)
                        if f.name == "env.json":
                            scrub_env_json(out)
                        n_files += 1
            # top-level allowed files
            for name in PRUNED_RUN_ALLOW:
                src = run_dir / name
                if src.is_file():
                    copy_file(src, rel_base / name)
                    n_files += 1
            # metrics summaries (not episode_*.csv)
            metrics = run_dir / "metrics"
            if metrics.is_dir():
                for f in metrics.rglob("*"):
                    if not f.is_file():
                        continue
                    if f.suffix == ".csv" and f.name.startswith("episode_") and not f.name.endswith(
                        "_summary.csv"
                    ):
                        # skip large per-step episode CSVs
                        if re.match(r"episode_\d+\.csv$", f.name):
                            continue
                    if f.name.endswith(".csv") and re.match(r"episode_\d+\.csv$", f.name):
                        continue
                    # allow json summaries and index
                    if f.suffix in {".json", ".jsonl"} or f.name.endswith("_summary.json"):
                        out = rel_base / "metrics" / f.relative_to(metrics)
                        copy_file(f, out)
                        n_files += 1
                    elif f.name == "episodes_index.json":
                        out = rel_base / "metrics" / f.relative_to(metrics)
                        copy_file(f, out)
                        n_files += 1
            # mobility audit may live at run root or metrics
            for cand in (
                run_dir / "mobility_events.jsonl",
                run_dir / "metrics" / "mobility_events.jsonl",
            ):
                if cand.is_file():
                    out = rel_base / cand.relative_to(run_dir)
                    if not out.is_file():
                        copy_file(cand, out)
                        n_files += 1
    return n_files


def write_package_manifest(
    pkg: Path, build_id: str, notes: list[str], *, package_name: str
) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(pkg.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "package_manifest.json":
            continue
        rel = path.relative_to(pkg).as_posix()
        files.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {
        "package_name": package_name,
        "build_id": build_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0",
        "n_files": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "notes": notes,
        "files": files,
    }
    out = pkg / "metadata" / "package_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def make_zip(pkg: Path, zip_path: Path, *, package_name: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(pkg.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=f"{package_name}/{path.relative_to(pkg).as_posix()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--version",
        choices=("1", "2"),
        default="1",
        help="Package version: 1=offline light (default); 2=includes online opt-in",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Staging parent (default: artigos/nature-sdata/zenodo_package/)",
    )
    ap.add_argument("--with-runs-pruned", action="store_true")
    ap.add_argument("--with-plots", action="store_true", help="Also copy PNG/SVG under tables/")
    ap.add_argument("--zip", action="store_true", help="Write .zip next to the package dir")
    ap.add_argument("--clean", action="store_true", help="Remove existing package dir first")
    args = ap.parse_args()

    analytics, framework, templates = _repo_roots()
    if not framework.is_dir():
        print(f"Framework not found: {framework}", file=sys.stderr)
        return 1
    if not templates.is_dir():
        print(f"Templates not found: {templates}", file=sys.stderr)
        return 1

    is_v2 = args.version == "2"
    package_name = PACKAGE_NAME_V2 if is_v2 else PACKAGE_NAME_V1
    conjunto_re = CONJUNTO1_V2_RE if is_v2 else CONJUNTO1_OFFLINE_RE
    root_yaml_re = ROOT_EXP_V2_YAML_RE if is_v2 else ROOT_EXP_OFFLINE_YAML_RE
    mobility_yaml_re = MOBILITY_V2_YAML_RE if is_v2 else MOBILITY_OFFLINE_YAML_RE
    expected_01 = 15 if is_v2 else 12

    staging_parent = args.output_dir
    if staging_parent is None:
        staging_parent = (
            analytics.parent / "artigos" / "nature-sdata" / "zenodo_package"
        )
    pkg = staging_parent / package_name
    if args.clean and pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True, exist_ok=True)

    build_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    notes: list[str] = [
        "Light package: tables + metadata + config + PPO artifacts.",
        (
            "tables/01–04 filtered to Conjunto 1 offline+online eval (15 experiments)."
            if is_v2
            else "tables/01–04 filtered to Conjunto 1 (12 experiments)."
        ),
        "Plots omitted unless --with-plots.",
    ]
    if is_v2:
        notes.append(
            "v2 adds optimized_ppo_online_* (Conjunto 1) and mobility_optimized_ppo_online_*_n10, "
            "plus online policy weights and baseline_vs_ppo_online / online_learn tables."
        )

    # --- root templates
    for name in ("README.md", "LICENSE.txt", "CITATION.cff"):
        copy_file(templates / name, pkg / name)
    if is_v2:
        readme = pkg / "README.md"
        text = readme.read_text(encoding="utf-8")
        text = text.replace(
            "**Version:** 1.0.0 (light package — tables, metadata, configs, policy weights)",
            "**Version:** 2.0.0 (light package — v1 content plus online opt-in experiments)",
        )
        if "baseline_vs_ppo_online" not in text:
            text = text.replace(
                "| **1 — Cache scenarios** | Cache mode × clients \\(N\\in\\{1,2,5\\}\\) | `tables/01_*.csv`–`04_*.csv`, `tables/baseline_vs_ppo/`, `tables/train_vs_test/` |\n"
                "| **2 — Scale ladder** | Concurrent clients \\(N\\in\\{1,10,25\\}\\) | `tables/scale_study/` |\n"
                "| **3 — Controlled mobility** | Scripted client–node reassociation (\\(N=10\\), three MEC nodes) | `tables/mobility_n10/` |",
                "| **1 — Cache scenarios** | Cache mode × clients \\(N\\in\\{1,2,5\\}\\) | `tables/01_*.csv`–`04_*.csv`, `tables/baseline_vs_ppo/`, `tables/train_vs_test/` |\n"
                "| **1b — Online opt-in** | Offline PPO warm-start + short online train, then val | `tables/baseline_vs_ppo_online/`, `tables/online_learn/`; online rows in `01_*.csv` |\n"
                "| **2 — Scale ladder** | Concurrent clients \\(N\\in\\{1,10,25\\}\\) | `tables/scale_study/` |\n"
                "| **3 — Controlled mobility** | Scripted client–node reassociation (\\(N=10\\), three MEC nodes) + online opt-in | `tables/mobility_n10/` |",
            )
        readme.write_text(text, encoding="utf-8")

    # --- metadata
    copy_file(templates / "data_dictionary.md", pkg / "metadata" / "data_dictionary.md")
    copy_file(
        templates / "raw_run_inventory.csv",
        pkg / "metadata" / "raw_run_inventory.csv",
    )
    copy_file(
        framework / "experiments" / "trace_split_manifest.json",
        pkg / "metadata" / "trace_split_manifest.json",
    )

    # --- config experiments
    exp_dst = pkg / "config" / "experiments"
    for p in sorted((framework / "experiments").glob("*.yaml")):
        if root_yaml_re.match(p.name):
            copy_file(p, exp_dst / p.name)
    for p in sorted((framework / "experiments" / "scale").glob("*.yaml")):
        if SCALE_YAML_RE.match(p.name):
            copy_file(p, exp_dst / "scale" / p.name)
    for p in sorted((framework / "experiments" / "mobility").glob("*.yaml")):
        if mobility_yaml_re.match(p.name):
            copy_file(p, exp_dst / "mobility" / p.name)
    copy_file(
        framework / "experiments" / "client_scenario_3nodes_10clients.json",
        pkg / "config" / "client_scenario_3nodes_10clients.json",
    )

    # --- tables Conjunto 1 (filtered)
    et = analytics / "outputs" / "experiment_tables"
    for fname, expected in (
        ("01_qoe_cost_by_cache_and_clients.csv", expected_01),
        ("02_reward_components_by_cache_and_clients.csv", None),
        ("03_qoe_cost_vs_clients.csv", None),
        ("04_baseline_bitrate_evolution_by_step.csv", None),
    ):
        src = et / fname
        if not src.is_file():
            print(f"ERROR: missing {src}", file=sys.stderr)
            return 1
        n = filter_csv_by_experiment_id(src, pkg / "tables" / fname, conjunto_re)
        print(f"tables/{fname}: {n} rows")
        if expected is not None and n != expected:
            print(f"WARN: expected {expected} rows in {fname}, got {n}", file=sys.stderr)

    # copy experiment_tables manifest if present
    man = et / "manifest.json"
    if man.is_file():
        copy_file(man, pkg / "tables" / "experiment_tables_manifest.json")

    # --- satellite table dirs
    exclude = frozenset({"plots"}) if not args.with_plots else frozenset()
    suffixes = (".csv", ".json") if not args.with_plots else (".csv", ".json", ".png", ".svg")
    satellite = ["baseline_vs_ppo", "train_vs_test", "scale_study", "mobility_n10"]
    if is_v2:
        satellite.extend(["baseline_vs_ppo_online", "online_learn"])
    for dirname in satellite:
        src = analytics / "outputs" / dirname
        if not src.is_dir():
            print(f"ERROR: missing {src}", file=sys.stderr)
            return 1
        copied = copy_tree_selective(
            src, pkg / "tables" / dirname, include_suffixes=suffixes, exclude_names=exclude
        )
        if not copied and dirname in ("baseline_vs_ppo_online", "online_learn"):
            print(f"ERROR: {src} has no CSV/JSON to copy — rematerialize first", file=sys.stderr)
            return 1
        print(f"tables/{dirname}: copied ({len(copied)} files)")

    # --- artifacts
    art = framework / "runs" / "_artifacts"
    for name in (
        "policy_c1.pt",
        "policy_c2.pt",
        "policy_c5.pt",
        "training_log_c1.json",
        "training_log_c2.json",
        "training_log_c5.json",
    ):
        src = art / name
        if src.is_file():
            copy_file(src, pkg / "artifacts" / name)
        else:
            print(f"WARN: missing artifact {src}", file=sys.stderr)

    if is_v2:
        opt_online = art / "optimized_online"
        if opt_online.is_dir():
            for name in ("policy_online_c1.pt", "policy_online_c2.pt", "policy_online_c5.pt"):
                src = opt_online / name
                if src.is_file():
                    copy_file(src, pkg / "artifacts" / "optimized_online" / name)
                else:
                    print(f"WARN: missing artifact {src}", file=sys.stderr)
        else:
            print(f"WARN: missing {opt_online}", file=sys.stderr)

    scale_art = art / "scale"
    if scale_art.is_dir():
        for name in (
            "policy_1.pt",
            "policy_10.pt",
            "policy_25.pt",
            "training_log_scale_1.json",
            "training_log_scale_10.json",
            "training_log_scale_25.json",
        ):
            src = scale_art / name
            if src.is_file():
                copy_file(src, pkg / "artifacts" / "scale" / name)

    mob_art = art / "mobility"
    if mob_art.is_dir():
        for name in ("policy_n10.pt", "training_log_mobility_n10.json"):
            src = mob_art / name
            if src.is_file():
                copy_file(src, pkg / "artifacts" / "mobility" / name)

    if is_v2:
        mob_online = art / "mobility_online"
        src = mob_online / "policy_online_n10.pt"
        if src.is_file():
            copy_file(src, pkg / "artifacts" / "mobility_online" / "policy_online_n10.pt")
        else:
            print(f"WARN: missing artifact {src}", file=sys.stderr)

    # --- optional pruned runs
    if args.with_runs_pruned:
        notes.append("Includes pruned runs/ (configs + summaries; no episode_*.csv).")
        eids = collect_experiment_ids_for_runs(
            framework, root_yaml_re=root_yaml_re, mobility_yaml_re=mobility_yaml_re
        )
        n = copy_pruned_runs(framework, pkg / "runs", eids)
        print(f"runs/ pruned files: {n}")

    # --- manifest (after all files except itself)
    payload = write_package_manifest(
        pkg, build_id=build_id, notes=notes, package_name=package_name
    )
    print(
        f"OK: {pkg}  files={payload['n_files']}  "
        f"bytes={payload['total_bytes']}  build_id={build_id}"
    )

    if args.zip:
        zip_path = staging_parent / f"{package_name}.zip"
        make_zip(pkg, zip_path, package_name=package_name)
        print(f"OK: zip {zip_path} ({zip_path.stat().st_size} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
