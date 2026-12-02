"""Run with python -m followup from the repository root."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .design import NEURAL, pilot_indices, tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser("plan")
    commands.add_parser("pilot-indices")
    for command in ("prepare", "run-task", "finalize", "verify", "compare"):
        x = commands.add_parser(command)
        x.add_argument("--run", type=Path, required=True)
        if command == "prepare":
            x.add_argument("--primary", type=Path, required=True)
        if command == "run-task":
            x.add_argument("--index", type=int, required=True)
        if command == "compare":
            x.add_argument("--repeat", type=Path, required=True)
            x.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    grid = tasks()
    if args.cmd == "pilot-indices":
        print(" ".join(map(str, pilot_indices())))
        return
    if args.cmd == "plan":
        print(
            json.dumps(
                dict(tasks=len(grid), counts=Counter(t.arm for t in grid)), indent=2
            )
        )
        return
    from .storage import freeze, load_context, write_json

    if args.cmd == "prepare":
        print("Frozen follow-up plan:", freeze(args.run, args.primary)["id"])
        return
    if args.cmd != "compare":
        cfg, anchors = load_context(args.run)
    if args.cmd == "run-task":
        from .workers import run_one

        if not 0 <= args.index < len(grid):
            p.error("index is outside the manifest")
        t = grid[args.index]
        run_one(args.run, cfg, anchors, t)
        print(t.key)
        return
    from .analysis import finalize, validate_analysis

    if args.cmd == "finalize":
        finalize(args.run, cfg, anchors)
        print("Complete:", args.run / "analysis/complete.json")
        return
    if args.cmd == "verify":
        report = validate_analysis(args.run, cfg)
        print(json.dumps({k: report[k] for k in ("completed", "checks")}, indent=2))
        return
    from scripts.compare_blackjack_runs import compare_model

    if args.run.resolve() == args.repeat.resolve():
        p.error("comparison needs two distinct executions")
    if any(
        args.report.resolve().is_relative_to(d.resolve())
        for d in (args.run, args.repeat)
    ):
        p.error("write the comparison report outside both run directories")
    if args.report.exists():
        p.error("choose a new comparison report path")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    try:
        cfg, _ = load_context(args.run)
        other, _ = load_context(args.repeat)
        if Path(cfg["primary"]).resolve() == Path(other["primary"]).resolve():
            raise ValueError(
                "a complete repeat requires two separately generated primary runs"
            )
        for field in (
            "sources",
            "software",
            "tasks",
            "eval_rounds",
            "primary_scientific_exports",
        ):
            if cfg[field] != other[field]:
                raise ValueError(f"comparison setup differs: {field}")
        reports = [
            validate_analysis(path, c)
            for path, c in ((args.run, cfg), (args.repeat, other))
        ]
        if reports[0]["scientific_records"] != reports[1]["scientific_records"]:
            changed = [
                k
                for k, v in reports[0]["scientific_records"].items()
                if v != reports[1]["scientific_records"].get(k)
            ]
            raise ValueError(
                f"{len(changed)} scientific task records differ: {changed[:15]}"
            )
        for t in grid:
            execution = [
                json.loads((d / "records" / t.key / "execution.json").read_text())
                for d in (args.run, args.repeat)
            ]
            for key in (
                "execution_cpu_model",
                "execution_device",
                "execution_python_version",
                "execution_package_versions_json",
                "omp_num_threads",
                "mkl_num_threads",
                "openblas_num_threads",
                "numexpr_num_threads",
                "slurm_array_task_id",
                "blackjack_task_offset",
                "pilot_task_offset",
                "slurm_cpus_per_task",
            ):
                if execution[0][key] != execution[1][key]:
                    raise ValueError(f"execution setting differs for {t.key}: {key}")
            if t.arm not in ("tabular_audit", "neural_replay"):
                file = "model.zip" if t.agent in NEURAL else "model.json.gz"
                compare_model(
                    args.run / "records" / t.key / file,
                    args.repeat / "records" / t.key / file,
                )
        # Derived CSVs, including diagnostic and reference audit tables, must agree too.
        for name in sorted(reports[0]["files"]):
            if name.endswith((".csv", ".csv.gz")) and name != "execution_times.csv":
                if reports[0]["files"][name] != reports[1]["files"].get(name):
                    raise ValueError(f"derived table differs: {name}")
        result = dict(
            status="passed",
            scientific_tasks=len(grid),
            new_model_pairs=sum(
                t.arm not in ("tabular_audit", "neural_replay") for t in grid
            ),
            timing_and_graphics_excluded=True,
        )
    except Exception as exc:
        write_json(args.report, dict(status="failed", error=str(exc)))
        raise
    write_json(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
