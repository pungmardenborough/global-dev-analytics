"""World Bank Open Data API v2 ETL script.

Fetches 2000-2023 development, health, energy, digital, and emissions indicators
for 12 ASEAN and Global Major economies, writing a tidy CSV and metadata JSON.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

COUNTRIES: dict[str, tuple[str, str]] = {
    # ASEAN
    "IDN": ("Indonesia", "ASEAN"),
    "SGP": ("Singapore", "ASEAN"),
    "MYS": ("Malaysia", "ASEAN"),
    "THA": ("Thailand", "ASEAN"),
    "VNM": ("Vietnam", "ASEAN"),
    # Global Majors
    "USA": ("United States", "Global Majors"),
    "JPN": ("Japan", "Global Majors"),
    "DEU": ("Germany", "Global Majors"),
    "GBR": ("United Kingdom", "Global Majors"),
    "CHN": ("China", "Global Majors"),
    "IND": ("India", "Global Majors"),
    "BRA": ("Brazil", "Global Majors"),
}

INDICATORS: dict[str, str] = {
    "NY.GDP.PCAP.CD": "gdp_per_capita",
    "SP.DYN.LE00.IN": "life_expectancy",
    "EG.FEC.RNEW.ZS": "renewable_energy_pct",
    "IT.NET.USER.ZS": "internet_users_pct",
    "EN.GHG.CO2.PC.CE.AR5": "co2_per_capita",
}

START_YEAR = 2000
END_YEAR = 2023
BASE_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"


def fetch_indicator(indicator_code: str, countries: list[str]) -> list[dict[str, Any]]:
    """Fetch all pages for a single World Bank indicator."""
    country_param = ";".join(countries)
    url = BASE_URL.format(countries=country_param, indicator=indicator_code)
    records: list[dict[str, Any]] = []
    page = 1

    while True:
        params = {
            "format": "json",
            "date": f"{START_YEAR}:{END_YEAR}",
            "per_page": 1000,
            "page": page,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            break

        meta, data = payload[0], payload[1]
        records.extend(data)

        total_pages = int(meta.get("pages", 1))
        if page >= total_pages:
            break
        page += 1

    return records


def run_etl(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Run full ETL pipeline and write global_indicators.csv + metadata.json."""
    root = output_dir or Path(__file__).resolve().parent.parent / "data"
    root.mkdir(parents=True, exist_ok=True)

    country_codes = list(COUNTRIES.keys())
    grid: dict[tuple[str, int], dict[str, Any]] = {}

    for code, (name, region) in COUNTRIES.items():
        for year in range(START_YEAR, END_YEAR + 1):
            grid[(code, year)] = {
                "country_code": code,
                "country_name": name,
                "region": region,
                "year": year,
                "gdp_per_capita": None,
                "life_expectancy": None,
                "renewable_energy_pct": None,
                "internet_users_pct": None,
                "co2_per_capita": None,
            }

    source_urls: dict[str, str] = {}
    for wb_code, col_name in INDICATORS.items():
        source_urls[col_name] = (
            f"https://api.worldbank.org/v2/country/{';'.join(country_codes)}"
            f"/indicator/{wb_code}?format=json&date={START_YEAR}:{END_YEAR}"
        )
        rows = fetch_indicator(wb_code, country_codes)
        for item in rows:
            iso3 = item.get("countryiso3code")
            year_str = item.get("date")
            val = item.get("value")
            if not iso3 or not year_str:
                continue
            key = (iso3, int(year_str))
            if key in grid and val is not None:
                grid[key][col_name] = round(float(val), 4)

    fieldnames = [
        "country_code",
        "country_name",
        "region",
        "year",
        "gdp_per_capita",
        "life_expectancy",
        "renewable_energy_pct",
        "internet_users_pct",
        "co2_per_capita",
    ]

    sorted_rows = sorted(grid.values(), key=lambda r: (r["country_code"], r["year"]))
    csv_path = root / "global_indicators.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow(
                {k: ("" if row[k] is None else row[k]) for k in fieldnames}
            )

    total_rows = len(sorted_rows)
    completeness: dict[str, float] = {}
    for col in INDICATORS.values():
        non_null = sum(1 for r in sorted_rows if r[col] is not None)
        completeness[col] = round(100.0 * non_null / total_rows, 2) if total_rows else 0.0

    metadata = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "World Bank Open Data API v2",
        "year_range": [START_YEAR, END_YEAR],
        "countries": len(COUNTRIES),
        "row_count": total_rows,
        "completeness_pct": completeness,
        "indicators": INDICATORS,
        "source_urls": source_urls,
    }
    meta_path = root / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return csv_path, meta_path


if __name__ == "__main__":
    csv_file, meta_file = run_etl()
    print(f"Wrote {csv_file} and {meta_file}")
