"""Check execution provenance, publication documentation, and artifact serialization."""

import csv
import gzip
import json
import re
import shutil

import pytest

from .verify import (
    HERE,
    check_execution_sources,
    check_primary_figures,
    load,
    secondary_task_keys,
)


@pytest.fixture
def checkout(tmp_path):
    primary = load("primary_protocol.json")["source_hashes"]
    secondary = load("secondary_source_hashes.json")
    for relative in (
        primary.keys()
        | secondary["additional_source_hashes"].keys()
        | {
            "publication/records/output_source_changes.json",
            "slurm/submit_blackjack.sh",
        }
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE.parent / relative, target)
    return tmp_path, primary, secondary, load("followup_complete.json")["plan"]


def test_archived_execution_sources(checkout):
    assert check_execution_sources(*checkout) == 56


def test_revised_png_is_linked_to_its_original_analysis_hash():
    manifest = load("primary_analysis_manifest.json")
    manifest["sha256"]["analysis/figures/capital_gamma.png"] = "0" * 64
    with pytest.raises(ValueError, match=r"Original figure differs: publication/capital_gamma\.png"):
        check_primary_figures(HERE.parent, manifest)


@pytest.mark.parametrize(
    ("relative", "operation"),
    [
        ("followup/neural.py", "edit"),
        ("src/blackjack_rl/analysis/plots.py", "edit"),
        ("scripts/compare_blackjack_runs.py", "delete"),
        ("followup/unregistered.py", "add"),
        ("src/blackjack_rl/unregistered.py", "add"),
    ],
)
def test_changed_execution_source_is_rejected(checkout, relative, operation):
    root, *_ = checkout
    target = root / relative
    if operation == "delete":
        target.unlink()
    elif operation == "add":
        target.write_text("pass\n", encoding="utf-8")
    else:
        target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="[Ss]ource"):
        check_execution_sources(*checkout)


def test_source_record_from_another_plan_is_rejected(checkout):
    root, primary, secondary, _ = checkout
    with pytest.raises(ValueError, match="different secondary plan"):
        check_execution_sources(root, primary, secondary, "different plan")


def test_duplicate_task_cannot_replace_a_missing_seed():
    rows = load("followup_tasks.json")
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="Duplicate secondary task"):
        secondary_task_keys(rows)


def test_source_restoration_rejects_a_changed_receipt(checkout):
    root, *_ = checkout
    path = root / "publication/records/output_source_changes.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["files"]["src/blackjack_rl/analysis/plots.py"]["restore"][0][2] += " "
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="source checksum"):
        check_execution_sources(*checkout)


def test_result_archives_ignore_source_file_time(tmp_path):
    import os
    from zipfile import ZipFile

    from followup.bundle import add_file

    source = tmp_path / "table.csv"
    source.write_bytes(b"seed,return\n1001,0.2\n")
    archives = []
    for idx, mtime in enumerate((1, 1_000_000_000)):
        os.utime(source, (mtime, mtime))
        path = tmp_path / f"result{idx}.zip"
        with ZipFile(path, "w") as archive:
            add_file(archive, source, "tables/table.csv")
        with ZipFile(path) as archive:
            assert archive.read("tables/table.csv") == source.read_bytes()
            assert archive.getinfo("tables/table.csv").date_time == (
                1980,
                1,
                1,
                0,
                0,
                0,
            )
        archives.append(path.read_bytes())
    assert archives[0] == archives[1]


def test_figure_clock_does_not_enter_file_bytes(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from blackjack_rl.analysis.plots import _save

    outputs = []
    for key, epoch in enumerate(("1000000000", "1200000000")):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", epoch)
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        stem = f"figure{key}"
        _save(fig, tmp_path, stem)
        pdf = (tmp_path / f"{stem}.pdf").read_bytes()
        assert b"/CreationDate" not in pdf and b"/ModDate" not in pdf
        outputs.append((pdf, (tmp_path / f"{stem}.png").read_bytes()))
    assert outputs[0] == outputs[1]


def test_fitted_table_has_no_gzip_time_or_temporary_filename(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from blackjack_rl.experiments.primary import _save_tabular_artifact

    state = (17, 10)
    fitted = SimpleNamespace(
        metadata={"method": "test"},
        q={state: [0.25, -0.125, 0, 0]},
        policy={state: 0},
        visit_counts={(state, 0): 4},
        action_selection_counts={(state, 0): 3},
    )
    blobs = []
    for name, pid in (("first", 101), ("second", 202)):
        monkeypatch.setattr(
            "blackjack_rl.experiments.primary.os.getpid", lambda pid=pid: pid
        )
        path = tmp_path / (name + ".json.gz")
        _save_tabular_artifact(fitted, str(path))
        blob = path.read_bytes()
        assert blob[3] & 8 == 0 and blob[4:8] == bytes(4)
        assert json.loads(gzip.decompress(blob))["states"][0]["q_values"] == [
            0.25,
            -0.125,
            0,
            0,
        ]
        blobs.append(blob)
    assert blobs[0] == blobs[1]


def test_documented_action_steps_cover_both_source_tables():
    guide = (HERE / "DISPLAY_SOURCES.md").read_text(encoding="utf-8")
    table = guide.split("| Supplementary table |", 1)[1].split("| Figure |", 1)[0]
    row, = (line for line in table.splitlines() if line.startswith("| S7 |"))
    documented = set(re.findall(r"`(C[123]_minus_C[123])`", row))
    for name in ("action_step_by_seed.csv", "action_step_summary.csv"):
        assert name in row
        with (HERE / "data" / "primary" / name).open(newline="", encoding="utf-8") as source:
            assert documented == {record["contrast"] for record in csv.DictReader(source)}


def test_csv_inventory_matches_distributed_files_and_row_counts():
    guide = (HERE / "DATA_INDEX.md").read_text(encoding="utf-8")
    entries = re.findall(r"^\| \[[^\]]+\]\(([^)]+)\) \| ([\d,]+) \|", guide, re.MULTILINE)
    paths = {relative for relative, _ in entries}
    distributed = {
        path.relative_to(HERE).as_posix()
        for directory in (HERE / "data", HERE / "tables")
        for path in directory.rglob("*")
        if path.name.endswith((".csv", ".csv.gz"))
    }
    assert len(paths) == len(entries)
    assert paths == distributed
    for relative, count in entries:
        path = HERE / relative
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="", encoding="utf-8") as source:
            rows = csv.reader(source)
            next(rows)
            assert sum(1 for _ in rows) == int(count.replace(",", "")), relative
