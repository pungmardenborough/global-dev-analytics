# Global Development & Sustainability Analytics

[![CI](https://github.com/pungmardenborough/global-dev-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/pungmardenborough/global-dev-analytics/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-38BDF8?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34D399.svg)](LICENSE)

An interactive Data Science & Visualization project analyzing economic growth, public health, digital adoption, and CO₂ emissions across **12 ASEAN and Global Major economies (2000–2023)** using live **World Bank Open Data API v2**.

---

## Visual Insights (Generated from Live World Bank Data)

### 1. Preston Curve: GDP per Capita vs. Life Expectancy (2023)
<p align="center">
  <img src="./assets/preston_curve.svg" alt="Preston Curve 2023" width="100%" />
</p>

### 2. CO₂ Emissions per Capita Trajectories (2000–2023)
<p align="center">
  <img src="./assets/co2_trajectories.svg" alt="CO2 Emissions per Capita Trajectories" width="100%" />
</p>

### 3. Cross-Indicator Pearson Correlation Matrix
<p align="center">
  <img src="./assets/correlation_heatmap.svg" alt="Pearson Correlation Matrix" width="100%" />
</p>

---

## Dashboard Features (`app.py`)

- **Live World Bank ETL**: Refresh 2000–2023 indicators directly from `api.worldbank.org/v2` (`NY.GDP.PCAP.CD`, `SP.DYN.LE00.IN`, `EG.FEC.RNEW.ZS`, `IT.NET.USER.ZS`, `EN.GHG.CO2.PC.CE.AR5`).
- **Preston Curve & OLS Regression**: Interactive log-scale scatter plot with fitted log-linear regression and $R^2$ evaluation.
- **Emissions & Energy Transition**: Multi-country time-series comparison of CO₂ per capita and renewable energy share.
- **Composite Development & Sustainability Index**: Min-max normalized 0–100 score balancing economic output, life expectancy, digital access, and carbon footprint.
- **5-Year Linear Trend Forecast**: Historical trajectory + 5-year projection with 95% residual confidence band and CSV export.

---

## Project Structure

```text
global-dev-analytics/
├── .github/workflows/ci.yml   # Automated syntax & unittest CI
├── assets/                    # Publication-grade SVG charts
├── data/                      # Tidy CSV dataset & ETL metadata
├── scripts/
│   ├── fetch_data.py          # World Bank Open Data API v2 ETL
│   └── generate_charts.py     # Data-driven SVG chart generator
├── src/
│   └── analytics.py           # Stats, correlation, OLS, index, forecasting
├── tests/
│   └── test_analytics.py      # Unit tests for analytics module
├── app.py                     # Interactive Streamlit + Plotly dashboard
├── Dockerfile
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Refresh live data from World Bank API & regenerate SVGs
python scripts/fetch_data.py
python scripts/generate_charts.py

# 3. Launch the interactive dashboard
streamlit run app.py
```

### Run with Docker

```bash
docker build -t global-dev-analytics .
docker run -p 8501:8501 global-dev-analytics
```
