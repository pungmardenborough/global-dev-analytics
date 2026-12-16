"""Interactive Streamlit + Plotly Dashboard for Global Development Analytics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scripts.fetch_data import run_etl
from src.analytics import (
    NUMERIC_METRICS,
    compute_composite_index,
    compute_correlation_matrix,
    fit_log_linear_regression,
    forecast_linear_trend,
    load_dataset,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "global_indicators.csv"
META_PATH = ROOT / "data" / "metadata.json"

METRIC_LABELS = {
    "gdp_per_capita": "GDP per Capita (USD)",
    "life_expectancy": "Life Expectancy (Years)",
    "renewable_energy_pct": "Renewable Energy (%)",
    "internet_users_pct": "Internet Penetration (%)",
    "co2_per_capita": "CO₂ Emissions (t / capita)",
}

st.set_page_config(
    page_title="Global Development & Sustainability Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_data() -> tuple[list[dict], pd.DataFrame, dict]:
    if not DATA_PATH.exists():
        run_etl(DATA_PATH.parent)
    rows = load_dataset(DATA_PATH)
    df = pd.DataFrame(rows)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return rows, df, meta


rows, df, meta = get_data()

# Sidebar
st.sidebar.title("🌍 Controls")
if st.sidebar.button("🔄 Refresh Live World Bank Data", use_container_width=True):
    with st.spinner("Fetching latest World Bank indicators..."):
        run_etl(DATA_PATH.parent)
        st.cache_data.clear()
        st.rerun()

regions = sorted(df["region"].unique().tolist())
selected_regions = st.sidebar.multiselect("Regions", regions, default=regions)

filtered_countries = sorted(
    df[df["region"].isin(selected_regions)]["country_name"].unique().tolist()
)
selected_countries = st.sidebar.multiselect(
    "Countries", filtered_countries, default=filtered_countries
)

year_range = st.sidebar.slider("Year Range", 2000, 2023, (2000, 2023))

focus_country_name = st.sidebar.selectbox(
    "Focus Country (KPIs & Forecast)",
    options=selected_countries or filtered_countries,
    index=0,
)

if meta:
    st.sidebar.caption(
        f"Source: {meta.get('source', 'World Bank API')}\n\n"
        f"Rows: {meta.get('row_count', len(df))}"
    )

# Header
st.title("Global Development & Sustainability Analytics")
st.markdown(
    "Interactive data science dashboard analyzing economic growth, public health, "
    "digital adoption, and CO₂ emissions across **12 ASEAN & Global Major economies** "
    "using live **World Bank Open Data API v2**."
)

# KPI Row for Focus Country
focus_df = df[df["country_name"] == focus_country_name].sort_values("year")
latest_year = year_range[1]
prev_year = max(year_range[0], latest_year - 1)


def _latest_val(sub: pd.DataFrame, col: str, yr: int) -> tuple[float | None, float | None]:
    cur = sub[(sub["year"] <= yr) & (sub[col].notna())]
    if cur.empty:
        return None, None
    cur_val = float(cur.iloc[-1][col])
    prev = sub[(sub["year"] < cur.iloc[-1]["year"]) & (sub[col].notna())]
    delta = cur_val - float(prev.iloc[-1][col]) if not prev.empty else None
    return cur_val, delta


k1, k2, k3, k4 = st.columns(4)
gdp_v, gdp_d = _latest_val(focus_df, "gdp_per_capita", latest_year)
le_v, le_d = _latest_val(focus_df, "life_expectancy", latest_year)
co2_v, co2_d = _latest_val(focus_df, "co2_per_capita", latest_year)
net_v, net_d = _latest_val(focus_df, "internet_users_pct", latest_year)

k1.metric(f"{focus_country_name} · GDP/Capita", f"${gdp_v:,.0f}" if gdp_v else "N/A", f"{gdp_d:+,.0f}" if gdp_d is not None else None)
k2.metric("Life Expectancy", f"{le_v:.1f} yr" if le_v else "N/A", f"{le_d:+.2f} yr" if le_d is not None else None)
k3.metric("CO₂ / Capita", f"{co2_v:.2f} t" if co2_v else "N/A", f"{co2_d:+.2f} t" if co2_d is not None else None, delta_color="inverse")
k4.metric("Internet Penetration", f"{net_v:.1f}%" if net_v else "N/A", f"{net_d:+.1f}%" if net_d is not None else None)

view_df = df[
    (df["region"].isin(selected_regions))
    & (df["country_name"].isin(selected_countries))
    & (df["year"].between(year_range[0], year_range[1]))
]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Preston Curve & Overview",
        "🌱 Emissions & Energy",
        "🧮 Correlations & Index",
        "🔮 5-Year Forecast & Data",
    ]
)

with tab1:
    snap_year = year_range[1]
    snap_df = view_df[view_df["year"] == snap_year].dropna(
        subset=["gdp_per_capita", "life_expectancy"]
    )
    snap_rows = snap_df.to_dict("records")
    reg = fit_log_linear_regression(snap_rows, "gdp_per_capita", "life_expectancy")

    fig_preston = px.scatter(
        snap_df,
        x="gdp_per_capita",
        y="life_expectancy",
        color="region",
        size="internet_users_pct" if snap_df["internet_users_pct"].notna().all() else None,
        hover_name="country_name",
        text="country_code",
        log_x=True,
        template="plotly_dark",
        title=f"Preston Curve ({snap_year}) · Log-Linear OLS R² = {reg['r_squared']:.3f}",
        labels=METRIC_LABELS,
    )
    fig_preston.update_traces(textposition="top center")
    if reg["n"] >= 2:
        xs = np.geomspace(snap_df["gdp_per_capita"].min(), snap_df["gdp_per_capita"].max(), 60)
        ys = reg["slope"] * np.log10(xs) + reg["intercept"]
        fig_preston.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", name="OLS Log-Linear Fit", line=dict(dash="dash", color="#34D399"))
        )
    st.plotly_chart(fig_preston, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig_co2 = px.line(
            view_df.dropna(subset=["co2_per_capita"]),
            x="year",
            y="co2_per_capita",
            color="country_name",
            template="plotly_dark",
            title="CO₂ Emissions per Capita",
            labels=METRIC_LABELS,
        )
        st.plotly_chart(fig_co2, use_container_width=True)
    with c2:
        fig_ren = px.line(
            view_df.dropna(subset=["renewable_energy_pct"]),
            x="year",
            y="renewable_energy_pct",
            color="country_name",
            template="plotly_dark",
            title="Renewable Energy Share (%)",
            labels=METRIC_LABELS,
        )
        st.plotly_chart(fig_ren, use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        corr_dict = compute_correlation_matrix(view_df.to_dict("records"), NUMERIC_METRICS)
        corr_df = pd.DataFrame(corr_dict).loc[list(NUMERIC_METRICS), list(NUMERIC_METRICS)]
        fig_heat = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            template="plotly_dark",
            title="Pearson Correlation Matrix",
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    with c2:
        idx_rows = compute_composite_index(view_df.to_dict("records"), year=year_range[1])
        idx_df = pd.DataFrame(idx_rows)
        fig_idx = px.bar(
            idx_df.sort_values("composite_score"),
            x="composite_score",
            y="country_name",
            color="region",
            orientation="h",
            template="plotly_dark",
            title=f"Development & Sustainability Index ({year_range[1]})",
            labels={"composite_score": "Composite Score (0–100)", "country_name": ""},
        )
        st.plotly_chart(fig_idx, use_container_width=True)

with tab4:
    forecast_metric = st.selectbox(
        "Select Metric to Forecast (5-Year Linear Trend)",
        options=list(NUMERIC_METRICS),
        format_func=lambda m: METRIC_LABELS[m],
    )
    focus_code = focus_df["country_code"].iloc[0]
    fc = forecast_linear_trend(rows, focus_code, forecast_metric, horizon=5)
    hist = focus_df.dropna(subset=[forecast_metric])

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(x=hist["year"], y=hist[forecast_metric], mode="lines+markers", name="Historical", line=dict(color="#38BDF8"))
    )
    if fc["years"]:
        fig_fc.add_trace(
            go.Scatter(x=fc["years"], y=fc["predicted"], mode="lines+markers", name="5-Year Forecast", line=dict(color="#34D399", dash="dash"))
        )
        fig_fc.add_trace(
            go.Scatter(
                x=fc["years"] + fc["years"][::-1],
                y=fc["upper_band"] + fc["lower_band"][::-1],
                fill="toself",
                fillcolor="rgba(52, 211, 153, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Residual Band",
            )
        )
    fig_fc.update_layout(
        template="plotly_dark",
        title=f"{focus_country_name} — {METRIC_LABELS[forecast_metric]} (Slope: {fc['slope_per_year']:+.3f}/yr, R² = {fc['r_squared']:.3f})",
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader("Dataset Explorer")
    st.dataframe(view_df, use_container_width=True, height=300)
    st.download_button(
        "⬇️ Download Filtered CSV",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="global_indicators_filtered.csv",
        mime="text/csv",
    )
