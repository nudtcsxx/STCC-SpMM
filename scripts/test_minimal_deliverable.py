#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from minimal.common import OUTPUT_ROOT, read_csv


class MinimalDeliverableTests(unittest.TestCase):
    def test_panel_is_stratified(self) -> None:
        rows = read_csv(OUTPUT_ROOT / "manifest" / "panel_15.csv")
        self.assertEqual(len(rows), 15)
        for bucket in ("small", "medium", "large"):
            self.assertEqual(sum(row["bucket"] == bucket for row in rows), 5)

    def test_selector_cases_are_paired(self) -> None:
        rows = read_csv(OUTPUT_ROOT / "selector_oracle" / "selector_cases.csv")
        self.assertEqual(len(rows), 899)
        self.assertTrue(all(row["oracle_choice"] in {"hybrid", "all-sptc"} for row in rows))
        self.assertTrue(all(float(row["cv_ms"]) > 0.0 for row in rows))

    def test_sensitivity_sources_exist(self) -> None:
        rows = read_csv(OUTPUT_ROOT / "sensitivity" / "sensitivity_summary.csv")
        self.assertTrue(any(row["source"] == "archived-1000" for row in rows))
        self.assertTrue(any(row["source"] == "path-ablation" for row in rows))
        correlations = read_csv(OUTPUT_ROOT / "sensitivity" / "sensitivity_correlations.csv")
        self.assertGreaterEqual(len(correlations), 8)

    def test_storage_rows_are_well_formed(self) -> None:
        path = OUTPUT_ROOT / "format_storage" / "format_storage.csv"
        if not path.exists():
            self.skipTest("storage audit not run")
        rows = read_csv(path)
        self.assertTrue(rows)
        for row in rows:
            if row["status"] == "pass":
                self.assertGreater(int(row["format_bytes"]), 0)
                self.assertGreater(int(row["csr_bytes"]), 0)


if __name__ == "__main__":
    unittest.main()
