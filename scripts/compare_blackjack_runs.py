#!/usr/bin/env python3
"""Compare complete study runs with zero scientific tolerance.

No training or rewriting of either run occurs. CSV row order is
disregarded by sorting SHA-256 digests of canonical rows, retaining
duplicate multiplicities. Saved neural tensors are safely loaded on CPU
and compared byte for byte.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

# Exclude only known execution and serialization fields.
# Software versions, CPU model, thread settings, seeds, and all scientific outcomes remain checked.
IGNORED_FIELDS = frozenset({
    "execution_host", "slurm_array_job_id", "slurm_job_id",
    "slurm_job_nodelist", "slurm_job_account", "model_artifact_sha256",
    "wall_clock_train_seconds", "wall_clock_eval_seconds",
    "wall_clock_checkpoint_save_seconds", "wall_clock_curve_eval_seconds",
    "wall_clock_diagnostic_seconds", "wall_clock_opening_benchmark_seconds",
    "wall_clock_total_seconds", "wall_clock_training_pipeline_seconds",
    "curve_eval_wall_seconds", "checkpoint_save_wall_seconds",
})
EXPORT_COUNTS = {
    "run_results.csv": 1320, "learning_curves.csv": 19200,
    "diagnostic_summary.csv": 720, "diagnostic_state_cells.csv": None,
    "opening_first_action_summary.csv": 360,
    "opening_first_action_states.csv": 102000,
}
TABLE_NAMES = {
    "action_opportunity_by_seed.csv", "action_opportunity_summary.csv",
    "action_step_by_seed.csv", "action_step_summary.csv",
    "capital_gamma_by_seed.csv", "capital_gamma_summary.csv",
    "count_interaction_by_seed.csv", "count_interaction_summary.csv",
    "descriptive_performance.csv", "diagnostic_decision_type_by_seed.csv",
    "diagnostic_decision_type_summary.csv", "diagnostic_seed_summary.csv",
    "learning_curve_summary.csv", "opening_first_action_by_seed.csv",
    "opening_first_action_summary.csv", "runtime_summary.csv",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON value: {value}")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def scientific(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in IGNORED_FIELDS}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_manifest(root: Path, manifest: dict, field: str) -> int:
    root = root.resolve()
    entries = manifest[field]
    require(isinstance(entries, dict) and bool(entries), f"Empty hash map: {field}")
    for name, expected in entries.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), f"Manifest path escapes its root: {name}")
        require(path.is_file(), f"Missing file: {path}")
        require(file_sha256(path) == expected, f"Hash mismatch: {path}")
    return len(entries)


def check_analysis_inputs(run: Path, analysis: dict) -> int:
    # CSV names are relative to exports; the protocol name is relative to run.
    entries = analysis["input_sha256"]
    expected = set(EXPORT_COUNTS) | {"export_manifest.json", "protocol/protocol.json"}
    require(set(entries) == expected, "Unexpected analysis input file set")
    resolved = {
        name if name == "protocol/protocol.json" else f"exports/{name}": digest
        for name, digest in entries.items()
    }
    return check_manifest(run, {"inputs": resolved}, "inputs")


def csv_signature(path: Path, ignored=frozenset()):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if (
            not fields
            or any(not field.strip() for field in fields)
            or len(fields) != len(set(fields))
        ):
            raise ValueError(f"Invalid header: {path}")
        kept = sorted(set(fields) - set(ignored))
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()),
                    f"Malformed CSV row: {path}")
            rows.append(hashlib.sha256(canonical([row[f] for f in kept])).digest())
    require(bool(rows), f"Empty data file: {path}")
    rows.sort()
    digest = hashlib.sha256(canonical(kept))
    for row_digest in rows:
        digest.update(row_digest)
    return {"columns": sorted(fields), "compared_columns": kept,
            "ignored_columns": sorted(set(fields) & set(ignored)),
            "rows": len(rows), "scientific_sha256": digest.hexdigest()}


def compare_csv(first: Path, second: Path, *, ignored=frozenset(), expected=None):
    a, b = csv_signature(first, ignored), csv_signature(second, ignored)
    require(a["columns"] == b["columns"], f"CSV columns differ: {first.name}")
    if expected is not None:
        require(a["rows"] == b["rows"] == expected, f"Unexpected row count: {first.name}")
    require(a["rows"] == b["rows"] and a["scientific_sha256"] == b["scientific_sha256"],
            f"Scientific CSV values differ: {first.name}")
    return a


def exact_torch_equal(a, b, location: str) -> None:
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        require(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), location)
        require(a.dtype == b.dtype and a.shape == b.shape, location + ": tensor type/shape")
        left = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        right = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        require(left == right, location + ": tensor bytes")
    elif isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), location + ": mapping keys")
        for key in a:
            exact_torch_equal(a[key], b[key], f"{location}/{key}")
    elif isinstance(a, (list, tuple)) and isinstance(b, type(a)):
        require(len(a) == len(b), location + ": sequence length")
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            exact_torch_equal(x, y, f"{location}/{index}")
    else:
        require(type(a) is type(b) and canonical(a) == canonical(b), location + ": scalar value")


def compare_model(first: Path, second: Path) -> None:
    if first.name.endswith(".json.gz"):
        with gzip.open(first, "rt", encoding="utf-8") as f:
            a = json.load(f, parse_constant=reject_constant)
        with gzip.open(second, "rt", encoding="utf-8") as f:
            b = json.load(f, parse_constant=reject_constant)
        require(canonical(a) == canonical(b), f"Tabular model differs: {first.parent.name}")
        return
    import torch
    with ZipFile(first) as a, ZipFile(second) as b:
        names = sorted(n for n in a.namelist() if n.endswith(".pth"))
        require(names == sorted(n for n in b.namelist() if n.endswith(".pth")),
                "Neural tensor archive members differ")
        require("policy.pth" in names and "policy.optimizer.pth" in names,
                "Neural archive lacks policy or optimizer parameters")
        for name in names:
            left = torch.load(io.BytesIO(a.read(name)), map_location="cpu", weights_only=True)
            right = torch.load(io.BytesIO(b.read(name)), map_location="cpu", weights_only=True)
            exact_torch_equal(left, right, f"{first.parent.name}/{name}")


def run_comparison(baseline: Path, repeat: Path, expected_account: str, report: dict) -> None:
    from blackjack_rl.experiments.primary import LEARNED_AGENTS
    from blackjack_rl.experiments.study import (
        formal_specs,
        verify_prepared_run,
        verify_run,
    )

    require(baseline != repeat, "The two run directories must be different")
    for label, run in (("baseline", baseline), ("repeat", repeat)):
        require(run.is_dir(), f"Missing {label} directory: {run}")
        verify_prepared_run(run)
        report[label + "_integrity"] = verify_run(run)
        exports = read_json(run / "exports/export_manifest.json")
        analysis = read_json(run / "analysis/analysis_manifest.json")
        report[label + "_hash_checks"] = {
            "raw_files": check_manifest(run, exports, "raw_artifact_sha256"),
            "exports": check_manifest(run / "exports", exports, "sha256"),
            "analysis_outputs": check_manifest(run, analysis, "sha256"),
            "analysis_inputs": check_analysis_inputs(run, analysis),
        }
        require(set(exports["sha256"]) == set(EXPORT_COUNTS), "Unexpected export file set")
        report[label + "_analysis_settings"] = {
            k: v for k, v in analysis.items()
            if k not in {"sha256", "input_sha256", "analysis_environment"}
        }
    require(report["baseline_analysis_settings"] == report["repeat_analysis_settings"],
            "Analysis settings or analysis source hashes differ")
    protocols = [read_json(run / "protocol/protocol.json") for run in (baseline, repeat)]
    environments = [p.pop("environment_at_prepare") for p in protocols]
    require(canonical(protocols[0]) == canonical(protocols[1]), "Protocol or source hashes differ")
    for field in ("python", "packages", "all_installed_distributions"):
        require(environments[0][field] == environments[1][field], f"Environment differs: {field}")
    # Compare the full interpreter build identity whether it is stored as text or as a digest.
    builds = [
        env.get("python_build_sha256") or hashlib.sha256(env["python"].encode("utf-8")).hexdigest()
        for env in environments
    ]
    require(builds[0] == builds[1], "Interpreter build fingerprints differ")
    report["protocol_and_software_identical"] = True
    report["preparation_environments"] = environments

    report["exports"] = {}
    for name, count in EXPORT_COUNTS.items():
        print(f"Comparing {name}", flush=True)
        report["exports"][name] = compare_csv(
            baseline / "exports" / name, repeat / "exports" / name,
            ignored=IGNORED_FIELDS if name in {"run_results.csv", "learning_curves.csv"} else frozenset(),
            expected=count,
        )
    for label, run in (("primary", baseline), ("repeat", repeat)):
        with (run / "exports/run_results.csv").open(newline="", encoding="utf-8") as handle:
            accounts = {row["slurm_job_account"] for row in csv.DictReader(handle)}
        require(accounts == {expected_account}, f"{label} tasks used unexpected accounts: {accounts}")
        report[f"all_{label}_tasks_used_account"] = expected_account
    report["tables"] = {}
    for run in (baseline, repeat):
        require({p.name for p in (run / "analysis/tables").glob("*.csv")} == TABLE_NAMES,
                f"Unexpected analysis table set: {run}")
    for name in sorted(TABLE_NAMES - {"runtime_summary.csv"}):
        report["tables"][name] = compare_csv(baseline / "analysis/tables" / name,
                                            repeat / "analysis/tables" / name)
    counts = {"checkpoints": 0, "tabular_models": 0, "neural_models": 0}
    for spec in formal_specs():
        records = [read_json(run / "checkpoints" / (spec.key + ".json")) for run in (baseline, repeat)]
        for record in records:
            record["result"] = scientific(record["result"])
            record["history"] = [scientific(row) for row in record["history"]]
        require(canonical(records[0]) == canonical(records[1]), f"Checkpoint differs: {spec.key}")
        counts["checkpoints"] += 1
        if spec.agent in LEARNED_AGENTS:
            neural = spec.agent in {"dqn", "ppo"}
            filename = spec.agent + ("_final.zip" if neural else "_final.json.gz")
            compare_model(baseline / "models" / spec.key / filename,
                          repeat / "models" / spec.key / filename)
            counts["neural_models" if neural else "tabular_models"] += 1
        if counts["checkpoints"] % 120 == 0:
            print(f"Checked {counts['checkpoints']} checkpoints and their models", flush=True)
    require(counts == {"checkpoints": 1320, "tabular_models": 640, "neural_models": 320},
            "Unexpected number of checkpoints or models")
    report["exact_model_checks"] = counts
    report["not_required_to_match"] = [
        "Elapsed times and runtime_summary.csv",
        "Hostnames and Slurm job identifiers (both runs must use the requested account)",
        "Serialized model container bytes (numerical contents were compared)",
        "PDF/PNG binary bytes and creation metadata (figure-input tables were compared)",
        "Logs and manifests containing file hashes or execution metadata",
    ]
    report["ignored_record_fields"] = sorted(IGNORED_FIELDS)
    report["scientific_records_and_fitted_models_identical"] = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--expected-account", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    baseline, repeat = args.baseline.resolve(), args.repeat.resolve()
    report_path = args.report.resolve()
    require(not report_path.is_relative_to(baseline) and not report_path.is_relative_to(repeat),
            "Write the report outside both run directories")
    report = {"status": "FAILED", "baseline": str(baseline), "repeat": str(repeat),
              "comparison_script_sha256": file_sha256(Path(__file__)), "numerical_tolerance": 0}
    try:
        run_comparison(baseline, repeat, args.expected_account, report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], file=sys.stderr)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(report_path.name + f".pending-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, report_path)
    print(f"Comparison {report['status']}: {report_path}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
