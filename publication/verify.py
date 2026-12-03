"""Check the deposited tables, figures, exports and repeat reports without running a simulation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(HERE.parent))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, *, unpack=False):
    open_file = gzip.open if unpack and path.suffix == ".gz" else open
    with open_file(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name):
    return json.loads((HERE / "records" / name).read_text(encoding="utf-8"))


def data_files(folder):
    return {
        p.name.removesuffix(".gz"): p
        for p in (HERE / "data" / folder).iterdir()
        if p.is_file()
    }


def check_execution_sources(root, primary, secondary, plan):
    from scripts.verify_results import executed_bytes, output_receipts

    require(
        secondary["plan"] == plan, "Source record names a different secondary plan."
    )
    package = {
        p.relative_to(root).as_posix()
        for p in (root / "src/blackjack_rl").rglob("*.py")
    }
    require(
        package == {path for path in primary if path.startswith("src/blackjack_rl/")},
        "Package source files differ from the primary protocol.",
    )
    extra = secondary["additional_source_hashes"]
    expected = {
        p.relative_to(root).as_posix()
        for p in (root / "followup").iterdir()
        if p.is_file() and p.suffix in {".py", ".slurm", ".sh"}
    } | {"scripts/compare_blackjack_runs.py", "scripts/verify_results.py"}
    require(
        set(extra) == expected and not (primary.keys() & extra.keys()),
        "Secondary source files differ from the recorded plan.",
    )
    receipts = output_receipts(root)
    for relative in receipts:
        require(
            relative in primary or relative in extra,
            f"Unexpected source in the output record: {relative}",
        )
        path = root / relative
        require(path.is_file(), f"Missing output source: {relative}")
        executed_bytes(relative, path.read_bytes(), receipts)
    for relative, recorded in (primary | extra).items():
        path = root / relative
        require(
            path.is_file()
            and hashlib.sha256(
                executed_bytes(relative, path.read_bytes(), receipts)
            ).hexdigest()
            == recorded,
            f"Executed source differs: {relative}",
        )
    return len(primary) + len(extra)


def check_primary_figures(root, primary):
    """Check the distributed primary figures against both recorded analysis manifests."""
    receipt = load("output_source_changes.json")["figures"]
    frozen = json.loads(
        (root / "results/provenance/analysis_manifest.json").read_text(encoding="utf-8")
    )
    for group, manifest in (("publication", primary), ("results", frozen)):
        expected = {
            Path(k).name: h
            for k, h in manifest["sha256"].items()
            if k.startswith("analysis/figures/")
        }
        pdf_names = {name for name in expected if name.endswith(".pdf")}
        png_names = {Path(name).with_suffix(".png").name for name in pdf_names}
        changed = receipt[group]
        recorded_names = set(expected) if group == "publication" else pdf_names
        require(
            len(pdf_names) == 10
            and set(expected) == pdf_names | png_names
            and set(changed) == recorded_names,
            f"Primary figure inventory differs: {group}",
        )
        for name, original in expected.items():
            path = root / group / "figures" / name
            distributed = original
            if name in changed:
                pair = changed[name]
                require(
                    pair["original_sha256"] == original,
                    f"Original figure differs: {group}/{name}",
                )
                distributed = pair["distributed_sha256"]
            require(digest(path) == distributed, f"Public figure differs: {group}/{name}")


def secondary_task_keys(rows):
    fields = ("arm", "agent", "deck", "condition", "seed", "feature")
    keys = ["__".join(str(row[field]) for field in fields) for row in rows]
    require(len(keys) == len(set(keys)), "Duplicate secondary task.")
    return set(keys)


def check():
    inventory = {}
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h, relative = line.split("  ", 1)
        require(relative not in inventory, f"Duplicate inventory entry: {relative}")
        inventory[relative] = h
    expected = {
        p.relative_to(HERE).as_posix()
        for d in ("data", "tables", "figures", "records")
        for p in (HERE / d).rglob("*")
        if p.is_file()
    }
    require(
        set(inventory) == expected,
        "Unexpected or absent file in the publication data directories.",
    )
    for relative, h in inventory.items():
        require(digest(HERE / relative) == h, f"Public file differs: {relative}")

    primary = load("primary_analysis_manifest.json")
    check_primary_figures(HERE.parent, primary)
    exported = load("primary_export_manifest.json")
    complete = load("followup_complete.json")
    metadata = load("public_metadata.json")
    sets = {
        "primary": {
            Path(k).name: h
            for k, h in primary["sha256"].items()
            if k.startswith("analysis/tables/")
        },
        "followup": {
            k.removesuffix(".gz"): h
            for k, h in complete["files"].items()
            if k.endswith((".csv", ".csv.gz"))
        },
        "exports": {
            k: h for k, h in primary["input_sha256"].items() if k.endswith(".csv")
        },
    }
    require(
        [len(sets[g]) for g in ("primary", "followup", "exports")] == [16, 27, 6],
        "Unexpected run inventory.",
    )
    for group, names in sets.items():
        files = data_files(group)
        require(files.keys() == names.keys(), f"CSV set differs: {group}")
        for name, recorded in names.items():
            if group == "exports":
                require(
                    exported["sha256"][name] == recorded,
                    f"Analysis/export manifests disagree: {name}",
                )
            if name in metadata:
                require(
                    metadata[name]["original_sha256"] == recorded,
                    f"Original identity differs: {name}",
                )
                recorded = metadata[name]["public_sha256"]
            require(
                digest(
                    files[name],
                    unpack=not (
                        group == "followup" and name + ".gz" in complete["files"]
                    ),
                )
                == recorded,
                f"Executed data differ: {name}",
            )

    protocol = load("primary_protocol.json")
    source_count = check_execution_sources(
        HERE.parent,
        protocol["source_hashes"],
        load("secondary_source_hashes.json"),
        complete["plan"],
    )
    for name in (
        "primary_protocol.json",
        "primary_analysis_manifest.json",
        "primary_repeat.json",
    ):
        require(
            digest(HERE / "records" / name) == metadata[name]["public_sha256"],
            f"Public record differs: {name}",
        )
    require(
        metadata["primary_protocol.json"]["original_sha256"]
        == primary["input_sha256"]["protocol/protocol.json"],
        "Protocol checksum differs.",
    )

    # Verify the scientific fields of the primary export whose administrative account was removed.
    report = load("primary_repeat.json")
    cols = report["exports"]["run_results.csv"]["compared_columns"]

    def compact(obj):
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode()

    sig = hashlib.sha256(compact(cols))
    with gzip.open(data_files("exports")["run_results.csv"], "rb") as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
        hashes = []
        for r in reader:
            require(
                r["slurm_job_account"] == "",
                "Unexpected public scheduler account label.",
            )
            hashes.append(hashlib.sha256(compact([r[c] for c in cols])).digest())
        for h in sorted(hashes):
            sig.update(h)
    require(
        len(hashes) == 1320
        and sig.hexdigest()
        == report["exports"]["run_results.csv"]["scientific_sha256"],
        "Primary run results do not match the scientific comparison.",
    )
    secondary = load("secondary_repeat.json")
    require(
        report["status"] == "PASS"
        and report["scientific_records_and_fitted_models_identical"],
        "Primary repeat did not pass.",
    )
    for name in ("baseline_integrity", "repeat_integrity"):
        require(
            report[name]["completed_tasks"] == 1320
            and all(
                v == 0
                for k, v in report[name].items()
                if k.startswith(("missing_", "invalid_"))
            ),
            f"Incomplete {name}.",
        )
    require(
        report["exact_model_checks"]
        == {"checkpoints": 1320, "neural_models": 320, "tabular_models": 640},
        "Unexpected primary repeats.",
    )
    planned = secondary_task_keys(load("followup_tasks.json"))
    with (HERE / "data/followup/run_details.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        reported = secondary_task_keys(csv.DictReader(stream))
    require(
        complete["completed"] == len(planned) == 1440
        and planned == reported == set(complete["scientific_records"]),
        "Secondary tasks differ between the plan, completion record and results.",
    )
    require(
        complete["checks"]
        == {
            "original_200k_checkpoint_equal": 240,
            "original_optimizer_state_equal": 320,
            "original_policy_tensors_equal": 320,
            "original_training_counts_and_evaluation_equal": 960,
        },
        "Secondary replay or checkpoint checks are incomplete.",
    )
    require(
        secondary["status"] == "passed"
        and secondary["scientific_tasks"] == 1440
        and secondary["new_model_pairs"] == 480,
        "Secondary repeat did not pass.",
    )
    pdfs = {p.stem for p in (HERE / "figures").glob("*.pdf")}
    pngs = {p.stem for p in (HERE / "figures").glob("*.png")}
    require(
        pdfs == pngs
        and len(pdfs) == 16
        and len(list((HERE / "tables").glob("*.csv"))) == 10,
        "Missing numerical display or figure format.",
    )
    for pdf in (HERE / "figures").glob("*.pdf"):
        raw = pdf.read_bytes()
        require(
            b"/CreationDate" not in raw and b"/ModDate" not in raw,
            f"Figure contains a date: {pdf.name}",
        )
    print(
        f"Verified {source_count} execution inputs, 6 primary exports, "
        "16 primary and 27 secondary analysis CSVs, 10 display CSVs, "
        "16 PDF/PNG figure pairs and both repeat reports."
    )


if __name__ == "__main__":
    check()
