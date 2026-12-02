"""Collect validated tables and figures for manuscript authors; keep the fitted models on the cluster."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .analysis import validate_analysis
from .storage import file_hash, load_context, primary_analysis_manifest


def add_file(bundle: ZipFile, source: Path, name: str) -> None:
    """Copy a file without recording its local modification time or permissions."""
    entry = ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    entry.compress_type = ZIP_DEFLATED
    with source.open("rb") as reader, bundle.open(entry, "w", force_zip64=True) as writer:
        shutil.copyfileobj(reader, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, _ = load_context(args.run)
    report = validate_analysis(args.run, cfg)
    primary = Path(cfg["primary"])
    audit = primary_analysis_manifest(primary)
    primary_manifest = primary / "analysis/analysis_manifest.json"
    if file_hash(primary_manifest) != cfg["primary_analysis_sha256"]:
        raise ValueError(
            "the primary analysis differs from the one used to prepare this study"
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with ZipFile(tmp, "w", ZIP_DEFLATED, allowZip64=True) as bundle:
            for name in [*sorted(report["files"]), "complete.json"]:
                add_file(bundle, args.run / "analysis" / name, "followup/" + name)
            for name in sorted(audit["sha256"]):
                add_file(bundle, primary / name, "primary/" + name)
            add_file(
                bundle, primary / "analysis/analysis_manifest.json",
                "primary/analysis/analysis_manifest.json",
            )
            add_file(bundle, args.run / "tasks.json", "followup/tasks.json")
        with ZipFile(tmp) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("unreadable return archive")
        os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(args.output)


if __name__ == "__main__":
    main()
