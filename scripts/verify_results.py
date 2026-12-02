"""Verify published results and optionally extract the six CSV exports.

This standard-library command checks the distributed files. It does not
train models or repeat the full-run model comparison recorded
in the provenance.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import shutil
import sys
import tempfile
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def contained_path(root: Path, relative: str) -> Path:
    """Resolve a manifest path while preventing access outside the repository."""
    if Path(relative).is_absolute():
        raise ValueError(f"Manifest path must be relative: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes the repository: {relative}")
    return path


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def executable_syntax(source: str) -> str:
    """Represent Python statements without comments or prose docstrings."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                del body[0]
    return ast.dump(tree, include_attributes=False)


def tool_directives(source: str) -> list[str]:
    """Keep lint, typing, coverage, and formatting directives exact."""
    return [
        token.string
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and any(mark in token.string for mark in ("noqa", "type:", "pragma:", "fmt:"))
    ]


def reconstruct_executed_source(source: str, annotation: dict) -> str:
    """Restore the executed text from documented source annotations."""
    operations = annotation["restore_executed_text"]
    if not isinstance(operations, list) or not operations:
        raise ValueError("Missing source annotation operations")
    pieces = []
    cursor = 0
    for operation in operations:
        start, end = operation["start"], operation["end"]
        text = operation["text"]
        if (
            type(start) is not int or type(end) is not int
            or not isinstance(text, str)
            or not cursor <= start <= end <= len(source)
        ):
            raise ValueError("Invalid source annotation offsets or text")
        pieces.extend((source[cursor:start], text))
        cursor = end
    pieces.append(source[cursor:])
    executed = "".join(pieces)
    if (
        executable_syntax(source) != executable_syntax(executed)
        or tool_directives(source) != tool_directives(executed)
    ):
        raise ValueError("Source annotations change executable code or tool directives")
    return executed


def output_receipts(root: Path) -> dict:
    """Read the record of changes to output formatting and verification."""
    path = root / "publication/records/output_source_changes.json"
    return json.loads(path.read_text(encoding="utf-8"))["files"] if path.is_file() else {}


def executed_bytes(relative: str, current: bytes, receipts: dict) -> bytes:
    """Check the distributed bytes and reconstruct the source used on SeaWulf."""
    if relative not in receipts:
        return current
    receipt = receipts[relative]
    if hashlib.sha256(current).hexdigest() != receipt["distributed_sha256"]:
        raise ValueError(f"Distributed source checksum mismatch: {relative}")
    text = current.decode("utf-8")
    parts = []
    cursor = 0
    for start, stop, original in receipt["restore"]:
        if not (type(start) is int and type(stop) is int and cursor <= start <= stop <= len(text)):
            raise ValueError(f"Invalid source restoration offsets: {relative}")
        parts.extend((text[cursor:start], original))
        cursor = stop
    restored = ("".join(parts) + text[cursor:]).encode("utf-8")
    if hashlib.sha256(restored).hexdigest() != receipt["executed_sha256"]:
        raise ValueError(f"Restored source checksum mismatch: {relative}")
    return restored


def verify_study_sources(root: Path, manifest: dict) -> None:
    """Check exact execution hashes, allowing verified prose annotations."""
    entries = manifest["study_source_sha256"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Missing executed source checksums")
    annotation_path = "results/provenance/source_annotations.json"
    annotations = json.loads(
        contained_path(root, annotation_path).read_text(encoding="utf-8")
    )["files"]
    if not isinstance(annotations, dict) or not set(annotations) <= set(entries):
        raise ValueError("Source annotations refer to unrecorded files")
    receipts = output_receipts(root)
    for relative, expected in entries.items():
        path = contained_path(root, relative)
        raw = executed_bytes(relative, path.read_bytes(), receipts)
        if relative not in annotations:
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Executed source checksum mismatch: {relative}")
            continue
        annotation = annotations[relative]
        if path.suffix != ".py" or hashlib.sha256(raw).hexdigest() != annotation["published_sha256"]:
            raise ValueError(f"Annotated source checksum mismatch: {relative}")
        source = raw.decode("utf-8")
        executed = reconstruct_executed_source(source, annotation)
        if hashlib.sha256(executed.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"Reconstructed execution checksum mismatch: {relative}")


def verify(root: Path) -> dict:
    """Check public-file bytes, the executed source, and decompressed CSV bytes."""
    manifest = json.loads((root / "results/manifest.json").read_text(encoding="utf-8"))
    entries = manifest["sha256"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Missing public-file checksum entries")
    for relative, expected in entries.items():
        path = contained_path(root, relative)
        if file_sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    verify_study_sources(root, manifest)
    for relative, metadata in manifest["compressed_exports"].items():
        with gzip.open(contained_path(root, relative), "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != metadata["uncompressed_sha256"]:
            raise ValueError(f"Decompressed CSV checksum mismatch: {relative}")
    report = json.loads(
        (root / "results/provenance/reproduction-comparison.json").read_text(encoding="utf-8")
    )
    if (
        report["status"] != "PASS"
        or report["numerical_tolerance"] != 0
        or report["scientific_records_and_fitted_models_identical"] is not True
        or report["protocol_and_software_identical"] is not True
    ):
        raise ValueError("The recorded reproduction comparison did not pass.")
    print(
        f"Verified {len(manifest['sha256'])} public files, "
        f"{len(manifest['study_source_sha256'])} execution source identities, "
        f"and {len(manifest['compressed_exports'])} decompressed CSV checksums."
    )
    print("Recorded full-run reproduction comparison: PASS (numerical tolerance 0).")
    return manifest


def extract_exports(root: Path, destination: Path, manifest: dict) -> None:
    """Extract into a new directory and never overwrite an existing directory."""
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Extraction destination already exists: {destination}")
    if destination.is_relative_to((root / "results").resolve()):
        raise ValueError("Choose an extraction directory outside the published results/ folder.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".blackjack-exports-", dir=destination.parent) as temporary:
        pending = Path(temporary) / "exports"
        pending.mkdir()
        for relative, metadata in manifest["compressed_exports"].items():
            name = metadata["original_filename"]
            if Path(name).name != name or not name.endswith(".csv"):
                raise ValueError(f"Invalid CSV filename in manifest: {name}")
            path = pending / name
            with gzip.open(contained_path(root, relative), "rb") as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            if file_sha256(path) != metadata["uncompressed_sha256"]:
                raise ValueError(f"Extracted CSV checksum mismatch: {name}")
        if destination.exists():
            raise ValueError(f"Extraction destination already exists: {destination}")
        pending.rename(destination)
    print(f"Extracted six public CSV files to {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract-to", type=Path,
        help="Also extract the six exports into this new directory after verification.",
    )
    args = parser.parse_args()
    try:
        manifest = verify(ROOT)
        if args.extract_to is not None:
            extract_exports(ROOT, args.extract_to, manifest)
    except (OSError, EOFError, ValueError, KeyError, TypeError, SyntaxError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
