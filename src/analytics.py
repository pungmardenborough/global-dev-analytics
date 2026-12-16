"""Statistical analysis, regression, composite indexing, and forecasting helpers."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

NUMERIC_METRICS: tuple[str, ...] = (
    "gdp_per_capita",
    "life_expectancy",
    "renewable_energy_pct",
    "internet_users_pct",
    "co2_per_capita",
)


def load_dataset(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load global_indicators.csv into a list of typed dictionaries."""
    path = Path(csv_path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict[str, Any] = {
                "country_code": raw["country_code"],
                "country_name": raw["country_name"],
                "region": raw["region"],
                "year": int(raw["year"]),
            }
            for col in NUMERIC_METRICS:
                val = raw.get(col, "").strip()
                row[col] = float(val) if val != "" else None
            rows.append(row)
    return rows


def compute_summary_stats(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, float | int]:
    """Compute descriptive statistics for a numeric metric."""
    vals = np.array(
        [r[metric] for r in rows if r.get(metric) is not None], dtype=float
    )
    if vals.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "q25": 0.0,
            "q75": 0.0,
        }
    return {
        "count": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "q25": float(np.percentile(vals, 25)),
        "q75": float(np.percentile(vals, 75)),
    }


def compute_correlation_matrix(
    rows: list[dict[str, Any]], metrics: list[str] | tuple[str, ...] = NUMERIC_METRICS
) -> dict[str, dict[str, float]]:
    """Compute pairwise Pearson correlation matrix over complete pairs."""
    matrix: dict[str, dict[str, float]] = {m: {} for m in metrics}
    for m1 in metrics:
        for m2 in metrics:
            if m1 == m2:
                matrix[m1][m2] = 1.0
                continue
            pairs = [
                (r[m1], r[m2])
                for r in rows
                if r.get(m1) is not None and r.get(m2) is not None
            ]
            if len(pairs) < 2:
                matrix[m1][m2] = 0.0
                continue
            arr = np.array(pairs, dtype=float)
            x, y = arr[:, 0], arr[:, 1]
            if np.std(x) == 0.0 or np.std(y) == 0.0:
                matrix[m1][m2] = 0.0
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            matrix[m1][m2] = round(corr, 4)
    return matrix


def fit_log_linear_regression(
    rows: list[dict[str, Any]], x_col: str, y_col: str
) -> dict[str, Any]:
    """Fit OLS regression y = slope * log10(x) + intercept (Preston Curve)."""
    pairs = [
        (r[x_col], r[y_col])
        for r in rows
        if r.get(x_col) is not None and r.get(y_col) is not None and r[x_col] > 0
    ]
    if len(pairs) < 2:
        return {
            "slope": 0.0,
            "intercept": 0.0,
            "r_squared": 0.0,
            "rmse": 0.0,
            "n": len(pairs),
        }

    x_log = np.array([math.log10(p[0]) for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=float)

    slope, intercept = np.polyfit(x_log, y, 1)
    y_pred = slope * x_log + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "rmse": rmse,
        "n": len(pairs),
    }


def _latest_country_snapshot(
    rows: list[dict[str, Any]], target_year: int
) -> list[dict[str, Any]]:
    """Return one row per country at target_year, falling back to latest <= target_year."""
    by_country: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["year"] <= target_year:
            by_country.setdefault(r["country_code"], []).append(r)

    snapshot: list[dict[str, Any]] = []
    for code, c_rows in by_country.items():
        c_rows_sorted = sorted(c_rows, key=lambda x: x["year"], reverse=True)
        base = dict(c_rows_sorted[0])
        for metric in NUMERIC_METRICS:
            if base.get(metric) is None:
                for older in c_rows_sorted[1:]:
                    if older.get(metric) is not None:
                        base[metric] = older[metric]
                        break
        snapshot.append(base)
    return snapshot


def compute_composite_index(
    rows: list[dict[str, Any]], year: int = 2023
) -> list[dict[str, Any]]:
    """Compute 0-100 Development & Sustainability Index for each country.

    Combines min-max normalized GDP per capita (25%), Life Expectancy (30%),
    Internet Penetration (20%), and inverted CO2 per capita (25%).
    """
    snapshot = _latest_country_snapshot(rows, year)
    components = [
        ("gdp_per_capita", 0.25, False),
        ("life_expectancy", 0.30, False),
        ("internet_users_pct", 0.20, False),
        ("co2_per_capita", 0.25, True),
    ]

    bounds: dict[str, tuple[float, float]] = {}
    for col, _, _ in components:
        vals = [r[col] for r in snapshot if r.get(col) is not None]
        bounds[col] = (min(vals), max(vals)) if vals else (0.0, 1.0)

    results: list[dict[str, Any]] = []
    for r in snapshot:
        score = 0.0
        total_weight = 0.0
        for col, weight, invert in components:
            val = r.get(col)
            if val is None:
                continue
            lo, hi = bounds[col]
            norm = (val - lo) / (hi - lo) if hi > lo else 0.5
            if invert:
                norm = 1.0 - norm
            score += norm * weight
            total_weight += weight

        final_score = round((score / total_weight) * 100.0, 2) if total_weight > 0 else 0.0
        results.append(
            {
                "country_code": r["country_code"],
                "country_name": r["country_name"],
                "region": r["region"],
                "year": r["year"],
                "composite_score": final_score,
            }
        )

    return sorted(results, key=lambda x: x["composite_score"], reverse=True)


def forecast_linear_trend(
    rows: list[dict[str, Any]],
    country_code: str,
    metric: str,
    horizon: int = 5,
) -> dict[str, Any]:
    """Fit OLS linear trend over historical years and project `horizon` years ahead."""
    series = sorted(
        [
            (r["year"], r[metric])
            for r in rows
            if r["country_code"] == country_code and r.get(metric) is not None
        ],
        key=lambda x: x[0],
    )
    if len(series) < 2:
        return {
            "years": [],
            "predicted": [],
            "lower_band": [],
            "upper_band": [],
            "slope_per_year": 0.0,
            "r_squared": 0.0,
        }

    x = np.array([p[0] for p in series], dtype=float)
    y = np.array([p[1] for p in series], dtype=float)

    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept
    residuals = y - y_fit
    std_err = float(np.std(residuals, ddof=1)) if len(series) > 2 else 0.0

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    last_year = int(x[-1])
    future_years = list(range(last_year + 1, last_year + horizon + 1))
    future_x = np.array(future_years, dtype=float)
    future_pred = slope * future_x + intercept
    band = 1.96 * std_err

    return {
        "years": future_years,
        "predicted": [round(float(v), 4) for v in future_pred],
        "lower_band": [round(float(v - band), 4) for v in future_pred],
        "upper_band": [round(float(v + band), 4) for v in future_pred],
        "slope_per_year": round(float(slope), 4),
        "r_squared": round(r_squared, 4),
    }
