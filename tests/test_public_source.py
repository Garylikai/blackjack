"""Check publication annotations without installing learning dependencies."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "public_result_checks", ROOT / "scripts/verify_results.py",
)
assert SPEC is not None and SPEC.loader is not None
CHECKS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKS)


def annotation(published: str, executed: str) -> dict:
    """Use a complete text replacement to exercise the syntax safeguard."""
    return {
        "published_sha256": hashlib.sha256(published.encode()).hexdigest(),
        "restore_executed_text": [
            {"start": 0, "end": len(published), "text": executed},
        ],
    }


class PublicSourceChecks(unittest.TestCase):
    def test_comments_and_docstrings_preserve_execution(self):
        executed = '"""A description."""\nvalue = 1  # An explanation.\n'
        published = '"""A clearer description."""\n# Another explanation.\nvalue = 1\n'
        restored = CHECKS.reconstruct_executed_source(
            published, annotation(published, executed),
        )
        self.assertEqual(restored, executed)

    def test_changed_executable_expression_is_rejected(self):
        executed, published = 'value = 1\n', 'value = 2\n'
        with self.assertRaisesRegex(ValueError, "executable code"):
            CHECKS.reconstruct_executed_source(
                published, annotation(published, executed),
            )

    def test_removed_tool_directive_is_rejected(self):
        executed = 'import os  # noqa: F401\n'
        published = 'import os\n'
        with self.assertRaisesRegex(ValueError, "tool directives"):
            CHECKS.reconstruct_executed_source(
                published, annotation(published, executed),
            )

    def test_overlapping_annotations_are_rejected(self):
        source = 'value = 1\n'
        record = {"restore_executed_text": [
            {"start": 0, "end": 3, "text": "val"},
            {"start": 2, "end": 3, "text": "l"},
        ]}
        with self.assertRaisesRegex(ValueError, "offsets"):
            CHECKS.reconstruct_executed_source(source, record)

    def test_boolean_offsets_are_rejected(self):
        record = {"restore_executed_text": [
            {"start": False, "end": 1, "text": "x"},
        ]}
        with self.assertRaisesRegex(ValueError, "offsets"):
            CHECKS.reconstruct_executed_source('x = 1\n', record)

    def test_out_of_range_offsets_are_rejected(self):
        record = {"restore_executed_text": [
            {"start": 0, "end": 100, "text": "x = 1\n"},
        ]}
        with self.assertRaisesRegex(ValueError, "offsets"):
            CHECKS.reconstruct_executed_source('x = 1\n', record)

    def test_original_execution_hash_is_required(self):
        published, executed = 'value = 1  # Explanation.\n', 'value = 1\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'results/provenance').mkdir(parents=True)
            (root / 'module.py').write_text(published)
            (root / 'results/provenance/source_annotations.json').write_text(
                json.dumps({"files": {"module.py": annotation(published, executed)}}),
            )
            manifest = {"study_source_sha256": {"module.py": "0" * 64}}
            with self.assertRaisesRegex(ValueError, "Reconstructed execution checksum"):
                CHECKS.verify_study_sources(root, manifest)
            manifest['study_source_sha256']['module.py'] = hashlib.sha256(
                executed.encode(),
            ).hexdigest()
            CHECKS.verify_study_sources(root, manifest)
            (root / 'module.py').write_text(published + '# Unexpected text.\n')
            with self.assertRaisesRegex(ValueError, "Annotated source checksum"):
                CHECKS.verify_study_sources(root, manifest)

    def test_published_source_identities(self):
        manifest = json.loads((ROOT / 'results/manifest.json').read_text())
        CHECKS.verify_study_sources(ROOT, manifest)


if __name__ == '__main__':
    unittest.main()
