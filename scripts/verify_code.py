"""Check the primary, secondary, and publication software from a read-only checkout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_simulator import audit
from smoke_workflow import check_neural_serialization, smoke

from blackjack_rl.validation.oracle import audit_basic_strategy

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    check_neural_serialization()
    with tempfile.TemporaryDirectory(prefix="blackjack-audit-") as directory:
        scratch = Path(directory)
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "MYPY_CACHE_DIR": str(scratch / "mypy"),
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        }

        def run(*args: str, cwd: Path = ROOT) -> None:
            subprocess.run([sys.executable, *args], cwd=cwd, env=env, check=True)

        # Check syntax in memory so Python does not write bytecode beside the sources.
        for sub in ("src", "scripts", "tests", "followup", "publication"):
            for path in sorted((ROOT / sub).rglob("*.py")):
                compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        run(
            "-W",
            "error",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
        )
        run("-m", "ruff", "check", "--no-cache", ".")
        run("-m", "mypy", "--follow-imports=silent", "src/blackjack_rl", "followup")
        disagreements = [
            row for row in audit_basic_strategy() if not row.agrees_with_oracle
        ]
        if disagreements:
            raise SystemExit(f"reference audit has {len(disagreements)} disagreements")
        audit(rounds=1_000, seed=1001)
        smoke()
        for sub in ("slurm", "followup"):
            for script in sorted((ROOT / sub).iterdir()):
                if script.suffix in {".slurm", ".sh"}:
                    subprocess.run(["bash", "-n", str(script)], check=True)
        # The build backend writes temporary metadata under its source directory.
        stage = scratch / "wheel-source"
        stage.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(ROOT / name, stage / name)
        shutil.copytree(
            ROOT / "src/blackjack_rl",
            stage / "src/blackjack_rl",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        run("-m", "build", "--wheel", "--outdir", str(scratch / "wheel"), cwd=stage)


if __name__ == "__main__":
    main()
