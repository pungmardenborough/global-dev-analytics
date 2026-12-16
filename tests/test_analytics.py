"""Unit tests for src/analytics.py."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.analytics import (
    NUMERIC_METRICS,
    compute_composite_index,
    compute_correlation_matrix,
    compute_summary_stats,
    fit_log_linear_regression,
    forecast_linear_trend,
    load_dataset,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "global_indicators.csv"


class TestAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = load_dataset(DATA_PATH)

    def test_load_dataset_non_empty(self) -> None:
        self.assertGreaterEqual(len(self.rows), 200)
        self.assertIn("country_code", self.rows[0])
        self.assertIsInstance(self.rows[0]["year"], int)

    def test_summary_stats(self) -> None:
        stats = compute_summary_stats(self.rows, "life_expectancy")
        self.assertGreater(stats["count"], 0)
        self.assertLess(stats["min"], stats["median"])
        self.assertLess(stats["median"], stats["max"])

    def test_correlation_matrix_properties(self) -> None:
        corr = compute_correlation_matrix(self.rows, NUMERIC_METRICS)
        for m1 in NUMERIC_METRICS:
            self.assertEqual(corr[m1][m1], 1.0)
            for m2 in NUMERIC_METRICS:
                self.assertAlmostEqual(corr[m1][m2], corr[m2][m1], places=4)
                self.assertGreaterEqual(corr[m1][m2], -1.0)
                self.assertLessEqual(corr[m1][m2], 1.0)

    def test_preston_curve_regression(self) -> None:
        rows_2023 = [r for r in self.rows if r["year"] == 2023]
        reg = fit_log_linear_regression(rows_2023, "gdp_per_capita", "life_expectancy")
        self.assertGreater(reg["n"], 5)
        self.assertGreater(reg["slope"], 0.0)
        self.assertGreater(reg["r_squared"], 0.3)

    def test_composite_index_bounds(self) -> None:
        scores = compute_composite_index(self.rows, year=2023)
        self.assertEqual(len(scores), 12)
        for item in scores:
            self.assertGreaterEqual(item["composite_score"], 0.0)
            self.assertLessEqual(item["composite_score"], 100.0)

    def test_forecast_linear_trend(self) -> None:
        fc = forecast_linear_trend(self.rows, "IDN", "internet_users_pct", horizon=5)
        self.assertEqual(len(fc["years"]), 5)
        self.assertEqual(len(fc["predicted"]), 5)
        self.assertGreater(fc["slope_per_year"], 0.0)


if __name__ == "__main__":
    unittest.main()
