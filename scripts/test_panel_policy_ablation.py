#!/usr/bin/env python3
"""Unit tests for panel policy ablation selection and resource guards."""

import csv
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).with_name("run_panel_policy_ablation.py")
SPEC = importlib.util.spec_from_file_location("panel_ablation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AblationTests(unittest.TestCase):
    def make_manifest(self, root: Path, small: int, medium: int) -> Path:
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=("bucket", "declared_nnz", "random_order", "matrix_name",
                            "matrix_path", "accepted"),
            )
            writer.writeheader()
            for bucket, count in (("small", small), ("medium", medium)):
                for index in range(count):
                    matrix = root / f"{bucket}_{index}.mtx"
                    matrix.write_text("%%MatrixMarket matrix coordinate real general\n1 1 0\n",
                                      encoding="ascii")
                    writer.writerow({"bucket": bucket, "declared_nnz": 0,
                                     "random_order": index + 1,
                                     "matrix_name": matrix.stem,
                                     "matrix_path": matrix,
                                     "accepted": 1 if index < 10 else 0})
        return manifest

    def test_default_and_all_accepted_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = self.make_manifest(Path(temporary), 12, 11)
            self.assertEqual(len(MODULE.select_manifest(manifest, 10)), 20)
            selected = MODULE.select_manifest(manifest, 10, True)
            self.assertEqual(len(selected), 23)
            self.assertEqual(len(MODULE.expected_keys(selected)), 23 * 2 * 3)

    def test_wait_for_memory_recovers_and_times_out(self):
        with mock.patch.object(MODULE, "mem_available_bytes", side_effect=[1, 20]), \
             mock.patch.object(MODULE.time, "sleep"):
            self.assertEqual(MODULE.wait_for_host_memory(10, 1, 0.01), (True, 20))
        with mock.patch.object(MODULE, "mem_available_bytes", return_value=1):
            ready, observed = MODULE.wait_for_host_memory(10, 0, 0.01)
            self.assertFalse(ready)
            self.assertEqual(observed, 1)

    def test_runtime_guard_kills_process_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "case.log"
            command = ["/bin/sh", "-c", "sleep 60 & wait"]
            with mock.patch.object(MODULE, "mem_available_bytes", return_value=1):
                code, timed_out, text, guarded, observed = MODULE.run_command(
                    command, log, 10, 10, 0.01
                )
            self.assertEqual(code, 125)
            self.assertFalse(timed_out)
            self.assertTrue(guarded)
            self.assertEqual(observed, 1)
            self.assertIn("RESOURCE_SKIP", text)


if __name__ == "__main__":
    unittest.main()
