"""Generate publication-grade dark-slate SVG charts from real World Bank data.

Outputs 3 GitHub-compatible SVG files (strict XML, no <script> or <foreignObject>):
  1. assets/preston_curve.svg
  2. assets/co2_trajectories.svg
  3. assets/correlation_heatmap.svg
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analytics import (
    NUMERIC_METRICS,
    compute_correlation_matrix,
    fit_log_linear_regression,
    load_dataset,
)

FONT_FAMILY = "'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def generate_preston_curve_svg(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Generate Preston Curve: GDP per Capita (log10) vs Life Expectancy (2023)."""
    latest_rows = [
        r
        for r in rows
        if r["year"] == 2023
        and r.get("gdp_per_capita") is not None
        and r.get("life_expectancy") is not None
    ]
    reg = fit_log_linear_regression(latest_rows, "gdp_per_capita", "life_expectancy")

    width, height = 960, 480
    pad_l, pad_r, pad_t, pad_b = 85, 45, 78, 65
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    log_min, log_max = 3.2, 5.0  # ~$1,585 to $100,000
    y_min, y_max = 68.0, 86.0

    def sx(gdp: float) -> float:
        lx = math.log10(gdp)
        return pad_l + ((lx - log_min) / (log_max - log_min)) * plot_w

    def sy(le: float) -> float:
        return pad_t + plot_h - ((le - y_min) / (y_max - y_min)) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Preston Curve 2023">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="#0D1117" />',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="11.5" fill="none" stroke="#1E293B" />',
        f'  <text x="{pad_l}" y="38" fill="#F8FAFC" font-family="{FONT_FAMILY}" font-size="20" font-weight="700">Preston Curve: GDP per Capita vs. Life Expectancy (2023)</text>',
        f'  <text x="{pad_l}" y="58" fill="#94A3B8" font-family="{FONT_FAMILY}" font-size="13">World Bank Open Data  ·  Log-linear OLS fit across 12 ASEAN &amp; Global Major economies</text>',
        f'  <rect x="{width - 185}" y="22" width="140" height="28" rx="14" fill="#1E293B" stroke="#334155" />',
        f'  <text x="{width - 115}" y="40" text-anchor="middle" fill="#38BDF8" font-family="{FONT_FAMILY}" font-size="12" font-weight="700">R² = {reg["r_squared"]:.3f}</text>',
    ]

    # Gridlines
    for y_val in range(70, 87, 4):
        yy = sy(float(y_val))
        lines.append(f'  <line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#1E293B" stroke-width="1" />')
        lines.append(f'  <text x="{pad_l - 12}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748B" font-family="{FONT_FAMILY}" font-size="11">{y_val} yr</text>')

    for gdp_tick, label in [(2000, "$2k"), (5000, "$5k"), (10000, "$10k"), (25000, "$25k"), (50000, "$50k"), (90000, "$90k")]:
        xx = sx(float(gdp_tick))
        lines.append(f'  <line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{height - pad_b}" stroke="#1E293B" stroke-width="1" />')
        lines.append(f'  <text x="{xx:.1f}" y="{height - pad_b + 20}" text-anchor="middle" fill="#64748B" font-family="{FONT_FAMILY}" font-size="11">{label}</text>')

    # Regression line
    x1_gdp = 10 ** log_min
    x2_gdp = 10 ** log_max
    y1_pred = reg["slope"] * log_min + reg["intercept"]
    y2_pred = reg["slope"] * log_max + reg["intercept"]
    lines.append(
        f'  <line x1="{sx(x1_gdp):.1f}" y1="{sy(y1_pred):.1f}" x2="{sx(x2_gdp):.1f}" y2="{sy(y2_pred):.1f}" '
        f'stroke="#34D399" stroke-width="2.5" stroke-dasharray="6,5" opacity="0.9" />'
    )

    # Points
    for r in latest_rows:
        cx = sx(float(r["gdp_per_capita"]))
        cy = sy(float(r["life_expectancy"]))
        color = "#38BDF8" if r["region"] == "ASEAN" else "#818CF8"
        lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{color}" stroke="#0D1117" stroke-width="2" />')
        dx = 9
        dy = -8 if r["country_code"] not in ("JPN", "GBR") else 13
        lines.append(
            f'  <text x="{cx + dx:.1f}" y="{cy + dy:.1f}" fill="#E2E8F0" font-family="{FONT_FAMILY}" font-size="11" font-weight="600">{_esc(r["country_code"])}</text>'
        )

    # Legend
    lines.append(f'  <circle cx="{pad_l + 10}" cy="{height - 20}" r="5" fill="#38BDF8" />')
    lines.append(f'  <text x="{pad_l + 22}" y="{height - 16}" fill="#CBD5E1" font-family="{FONT_FAMILY}" font-size="12">ASEAN</text>')
    lines.append(f'  <circle cx="{pad_l + 95}" cy="{height - 20}" r="5" fill="#818CF8" />')
    lines.append(f'  <text x="{pad_l + 107}" y="{height - 16}" fill="#CBD5E1" font-family="{FONT_FAMILY}" font-size="12">Global Majors</text>')
    lines.append(f'  <line x1="{pad_l + 215}" y1="{height - 20}" x2="{pad_l + 245}" y2="{height - 20}" stroke="#34D399" stroke-width="2.5" stroke-dasharray="5,4" />')
    lines.append(f'  <text x="{pad_l + 253}" y="{height - 16}" fill="#CBD5E1" font-family="{FONT_FAMILY}" font-size="12">OLS Log-Linear Fit</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_co2_trajectories_svg(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Generate CO2 Emissions per Capita (2000-2023) multi-line chart."""
    focus = {
        "USA": ("United States", "#818CF8"),
        "SGP": ("Singapore", "#38BDF8"),
        "CHN": ("China", "#F59E0B"),
        "DEU": ("Germany", "#A78BFA"),
        "IDN": ("Indonesia", "#34D399"),
        "IND": ("India", "#F472B6"),
    }

    width, height = 960, 480
    pad_l, pad_r, pad_t, pad_b = 75, 115, 78, 55
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    y_min, y_max = 0.0, 22.0

    def sx(year: int) -> float:
        return pad_l + ((year - 2000) / 23.0) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_min) / (y_max - y_min)) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="CO2 Emissions per Capita 2000-2023">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="#0D1117" />',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="11.5" fill="none" stroke="#1E293B" />',
        f'  <text x="{pad_l}" y="38" fill="#F8FAFC" font-family="{FONT_FAMILY}" font-size="20" font-weight="700">CO₂ Emissions per Capita Trajectories (2000–2023)</text>',
        f'  <text x="{pad_l}" y="58" fill="#94A3B8" font-family="{FONT_FAMILY}" font-size="13">Metric tons per capita  ·  Comparing ASEAN &amp; Global Major economies</text>',
    ]

    for y_val in range(0, 23, 5):
        yy = sy(float(y_val))
        lines.append(f'  <line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#1E293B" stroke-width="1" />')
        lines.append(f'  <text x="{pad_l - 12}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748B" font-family="{FONT_FAMILY}" font-size="11">{y_val} t</text>')

    for yr in (2000, 2005, 2010, 2015, 2020, 2023):
        xx = sx(yr)
        lines.append(f'  <line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{height - pad_b}" stroke="#1E293B" stroke-width="1" />')
        lines.append(f'  <text x="{xx:.1f}" y="{height - pad_b + 20}" text-anchor="middle" fill="#64748B" font-family="{FONT_FAMILY}" font-size="11">{yr}</text>')

    for code, (name, color) in focus.items():
        pts = sorted(
            [(r["year"], r["co2_per_capita"]) for r in rows if r["country_code"] == code and r.get("co2_per_capita") is not None],
            key=lambda x: x[0],
        )
        if not pts:
            continue
        path_d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(yr):.1f} {sy(val):.1f}"
            for i, (yr, val) in enumerate(pts)
        )
        lines.append(f'  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />')
        last_yr, last_val = pts[-1]
        lx, ly = sx(last_yr), sy(last_val)
        lines.append(f'  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="4" fill="{color}" />')
        lines.append(
            f'  <text x="{lx + 8:.1f}" y="{ly + 4:.1f}" fill="{color}" font-family="{FONT_FAMILY}" font-size="11.5" font-weight="600">{_esc(code)} ({last_val:.1f}t)</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_correlation_heatmap_svg(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Generate 5x5 Pearson Correlation Matrix Heatmap SVG."""
    corr = compute_correlation_matrix(rows, NUMERIC_METRICS)
    labels = {
        "gdp_per_capita": "GDP / Capita",
        "life_expectancy": "Life Expectancy",
        "renewable_energy_pct": "Renewable %",
        "internet_users_pct": "Internet %",
        "co2_per_capita": "CO₂ / Capita",
    }

    width, height = 960, 480
    cell_w, cell_h = 112, 58
    start_x, start_y = 220, 105

    def cell_color(val: float) -> str:
        # Interpolate betweenrose-red (-1), slate (#1E293B, 0), and cyan (#0284C7 / #38BDF8, +1)
        if val >= 0:
            t = min(1.0, val)
            r = int(30 + (14 - 30) * t)
            g = int(41 + (165 - 41) * t)
            b = int(59 + (233 - 59) * t)
        else:
            t = min(1.0, abs(val))
            r = int(30 + (225 - 30) * t)
            g = int(41 + (29 - 41) * t)
            b = int(59 + (72 - 59) * t)
        return f"#{r:02X}{g:02X}{b:02X}"

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Pearson Correlation Matrix">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="#0D1117" />',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="11.5" fill="none" stroke="#1E293B" />',
        f'  <text x="65" y="38" fill="#F8FAFC" font-family="{FONT_FAMILY}" font-size="20" font-weight="700">Cross-Indicator Pearson Correlation Matrix (2000–2023)</text>',
        f'  <text x="65" y="58" fill="#94A3B8" font-family="{FONT_FAMILY}" font-size="13">Pairwise linear correlation (r) across all 12 countries and 24 years</text>',
    ]

    for j, col in enumerate(NUMERIC_METRICS):
        cx = start_x + j * cell_w + cell_w / 2
        lines.append(
            f'  <text x="{cx:.1f}" y="{start_y - 14}" text-anchor="middle" fill="#CBD5E1" font-family="{FONT_FAMILY}" font-size="12" font-weight="600">{_esc(labels[col])}</text>'
        )

    for i, m1 in enumerate(NUMERIC_METRICS):
        ry = start_y + i * cell_h
        lines.append(
            f'  <text x="{start_x - 14}" y="{ry + cell_h / 2 + 4:.1f}" text-anchor="end" fill="#CBD5E1" font-family="{FONT_FAMILY}" font-size="12" font-weight="600">{_esc(labels[m1])}</text>'
        )
        for j, m2 in enumerate(NUMERIC_METRICS):
            rx = start_x + j * cell_w
            val = corr[m1][m2]
            bg = cell_color(val)
            lines.append(
                f'  <rect x="{rx + 2}" y="{ry + 2}" width="{cell_w - 4}" height="{cell_h - 4}" rx="6" fill="{bg}" stroke="#0D1117" stroke-width="1" />'
            )
            lines.append(
                f'  <text x="{rx + cell_w / 2:.1f}" y="{ry + cell_h / 2 + 5:.1f}" text-anchor="middle" fill="#F8FAFC" font-family="{FONT_FAMILY}" font-size="13" font-weight="700">{val:+.2f}</text>'
            )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    data_path = ROOT / "data" / "global_indicators.csv"
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    rows = load_dataset(data_path)
    generate_preston_curve_svg(rows, assets_dir / "preston_curve.svg")
    generate_co2_trajectories_svg(rows, assets_dir / "co2_trajectories.svg")
    generate_correlation_heatmap_svg(rows, assets_dir / "correlation_heatmap.svg")
    print("Generated 3 SVG charts in assets/")


if __name__ == "__main__":
    main()
