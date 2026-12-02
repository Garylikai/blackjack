"""Exercise scheduler commands without submitting anything to a real cluster."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def mock_scheduler(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    project = tmp_path / "project with spaces"
    project.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "run = pathlib.Path(sys.argv[sys.argv.index('--run-dir') + 1])\n"
        "assert sys.argv[3] == 'check-setup', sys.argv\n"
        "assert (run / 'protocol' / 'tasks.jsonl').is_file()\n"
        "pathlib.Path(os.environ['TEST_SETUP_CALLS']).write_text(sys.argv[3])\n"
    )
    fake_python.chmod(0o755)
    fake_sbatch = fake_bin / "sbatch"
    fake_sbatch.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "path = pathlib.Path(os.environ['TEST_SUBMISSIONS'])\n"
        "rows = path.read_text().splitlines() if path.exists() else []\n"
        "row = {'args': sys.argv[1:], 'offset': os.environ['BLACKJACK_TASK_OFFSET'], "
        "'run': os.environ['BLACKJACK_RUN_DIR']}\n"
        "with path.open('a') as stream: stream.write(json.dumps(row) + '\\n')\n"
        "print(str(101 + len(rows)) + ';testcluster', flush=True)\n"
        "if os.environ.get('TEST_FAIL_OFFSET') == row['offset']: sys.exit(7)\n"
    )
    fake_sbatch.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        BLACKJACK_PYTHON=str(fake_python),
        TEST_SUBMISSIONS=str(tmp_path / "submissions.jsonl"),
        TEST_SETUP_CALLS=str(tmp_path / "setup_calls.txt"),
    )
    for name in (
        "MAX_CONCURRENT", "ARRAY_TASKS_PER_JOB", "BLACKJACK_SLURM_ACCOUNT",
        "BLACKJACK_ARRAY_PARTITION", "BLACKJACK_ARRAY_TIME", "BLACKJACK_ARRAY_MEM",
        "BLACKJACK_FINAL_PARTITION", "BLACKJACK_FINAL_TIME", "BLACKJACK_FINAL_MEM",
        "BLACKJACK_MODULES", "TEST_FAIL_OFFSET",
    ):
        environment.pop(name, None)
    return project, environment


def prepared_directory(path: Path) -> Path:
    """Provide a scheduler-only manifest fixture. No study task runs here."""
    (path / "protocol").mkdir(parents=True)
    (path / "protocol/tasks.jsonl").write_text("{}\n" * 1_320)
    return path


def test_submission_waits_between_small_arrays(tmp_path: Path) -> None:
    project, environment = mock_scheduler(tmp_path)
    run = prepared_directory(tmp_path / "run with spaces")
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm/submit_blackjack.sh"), str(project), str(run)],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    rows = [
        json.loads(line)
        for line in Path(environment["TEST_SUBMISSIONS"]).read_text().splitlines()
    ]
    assert len(rows) == 34
    assert "--array=0-39%40" in rows[0]["args"]
    assert "--array=0-39%40" in rows[32]["args"]
    assert rows[0]["offset"] == "0"
    assert rows[32]["offset"] == "1280"
    assert all("--wait" in row["args"] for row in rows[:-1])
    assert "--dependency=afterok:133" in rows[-1]["args"]
    assert "--partition=short-96core-shared" in rows[0]["args"]
    assert "--time=01:00:00" in rows[0]["args"]
    assert "--mem=6G" in rows[0]["args"]
    assert "--partition=short-96core-shared" in rows[-1]["args"]
    assert all(row["run"] == str(run) for row in rows)
    assert all("--export=ALL" in row["args"] for row in rows)
    assert (run / "logs/submissions.txt").read_text().count("job=") == 34
    assert "finalization job: 134" in result.stdout
    assert Path(environment["TEST_SETUP_CALLS"]).read_text() == "check-setup"


def test_submission_respects_resource_overrides(tmp_path: Path) -> None:
    project, environment = mock_scheduler(tmp_path)
    run = prepared_directory(tmp_path / "run")
    environment.update(
        ARRAY_TASKS_PER_JOB="2000",
        MAX_CONCURRENT="7",
        BLACKJACK_ARRAY_PARTITION="test-shared",
        BLACKJACK_ARRAY_TIME="12:00:00",
        BLACKJACK_ARRAY_MEM="9G",
        BLACKJACK_SLURM_ACCOUNT="test-account",
    )
    subprocess.run(
        ["bash", str(REPOSITORY / "slurm/submit_blackjack.sh"), str(project), str(run)],
        env=environment,
        check=True,
        capture_output=True,
    )
    rows = [
        json.loads(line)
        for line in Path(environment["TEST_SUBMISSIONS"]).read_text().splitlines()
    ]
    assert len(rows) == 2
    assert "--array=0-1319%7" in rows[0]["args"]
    assert "--partition=test-shared" in rows[0]["args"]
    assert "--time=12:00:00" in rows[0]["args"]
    assert "--mem=9G" in rows[0]["args"]
    assert all("--account=test-account" in row["args"] for row in rows)


def test_invalid_concurrency_is_rejected_before_submission(tmp_path: Path) -> None:
    project, environment = mock_scheduler(tmp_path)
    environment["MAX_CONCURRENT"] = "0"
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm/submit_blackjack.sh"), str(project), str(tmp_path / "run")],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "positive integers" in result.stderr
    assert not Path(environment["TEST_SUBMISSIONS"]).exists()


def test_array_offset_maps_to_global_manifest_task(tmp_path: Path) -> None:
    fake_python = tmp_path / "python"
    fake_python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake_python.chmod(0o755)
    environment = dict(os.environ)
    environment.pop("BLACKJACK_MODULES", None)
    environment.update(
        BLACKJACK_PROJECT_DIR=str(tmp_path),
        BLACKJACK_RUN_DIR=str(tmp_path / "run"),
        BLACKJACK_PYTHON=str(fake_python),
        BLACKJACK_TASK_OFFSET="1000",
        SLURM_ARRAY_TASK_ID="319",
    )
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm/blackjack_array.slurm")],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines()[-2:] == ["--task-id", "1319"]


def test_failed_array_stops_later_submissions(tmp_path: Path) -> None:
    project, environment = mock_scheduler(tmp_path)
    run = prepared_directory(tmp_path / "run")
    environment["TEST_FAIL_OFFSET"] = "0"
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm/submit_blackjack.sh"), str(project), str(run)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 7
    assert "array failed" in result.stderr
    rows = Path(environment["TEST_SUBMISSIONS"]).read_text().splitlines()
    assert len(rows) == 1
    assert "array_job=101" in (tmp_path / "run/logs/submissions.txt").read_text()


@pytest.mark.parametrize("worker", ["blackjack_array.slurm", "blackjack_finalize.slurm"])
def test_workers_reload_requested_modules_before_python(tmp_path: Path, worker: str) -> None:
    shell_setup = tmp_path / "module_setup.sh"
    shell_setup.write_text(
        'module() { printf "module %s\\n" "$*" >> "$TEST_WORKER_EVENTS"; }\n'
    )
    fake_python = tmp_path / "python"
    fake_python.write_text(
        '#!/bin/bash\nprintf "python %s\\n" "$*" >> "$TEST_WORKER_EVENTS"\n'
    )
    fake_python.chmod(0o755)
    events = tmp_path / "events.txt"
    environment = dict(os.environ)
    environment.update(
        BASH_ENV=str(shell_setup),
        BLACKJACK_MODULES="slurm python/3.12.0",
        BLACKJACK_PROJECT_DIR=str(tmp_path),
        BLACKJACK_RUN_DIR=str(tmp_path / "run"),
        BLACKJACK_PYTHON=str(fake_python),
        BLACKJACK_TASK_OFFSET="0",
        SLURM_ARRAY_TASK_ID="0",
        TEST_WORKER_EVENTS=str(events),
    )
    subprocess.run(
        ["bash", str(REPOSITORY / "slurm" / worker)], env=environment, check=True,
    )
    lines = events.read_text().splitlines()
    assert lines[:2] == ["module purge", "module load slurm python/3.12.0"]
    assert all(line.startswith("python ") for line in lines[2:])
    assert len(lines) == (3 if worker == "blackjack_array.slurm" else 5)


@pytest.mark.parametrize("worker", ["blackjack_array.slurm", "blackjack_finalize.slurm"])
def test_failed_module_load_stops_before_python(tmp_path: Path, worker: str) -> None:
    shell_setup = tmp_path / "module_setup.sh"
    shell_setup.write_text('module() { [[ "$1" == purge ]]; }\n')
    marker = tmp_path / "python_was_called"
    fake_python = tmp_path / "python"
    fake_python.write_text('#!/bin/bash\ntouch "$TEST_WORKER_EVENTS"\n')
    fake_python.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        BASH_ENV=str(shell_setup),
        BLACKJACK_MODULES="slurm python/3.12.0",
        BLACKJACK_PROJECT_DIR=str(tmp_path),
        BLACKJACK_RUN_DIR=str(tmp_path / "run"),
        BLACKJACK_PYTHON=str(fake_python),
        SLURM_ARRAY_TASK_ID="0",
        TEST_WORKER_EVENTS=str(marker),
    )
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm" / worker)], env=environment, check=False,
    )
    assert result.returncode != 0
    assert not marker.exists()


def test_unprepared_directory_is_rejected_before_any_submission(tmp_path: Path) -> None:
    project, environment = mock_scheduler(tmp_path)
    result = subprocess.run(
        ["bash", str(REPOSITORY / "slurm/submit_blackjack.sh"), str(project), str(tmp_path / "run")],
        env=environment, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert not Path(environment["TEST_SUBMISSIONS"]).exists()
