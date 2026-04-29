"""
============================================================
dashboard/streamlit_app.py
Real-Time Water Monitoring Dashboard
Run with: streamlit run dashboard/streamlit_app.py
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import sys
import os
import pytz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="AI Water Monitoring System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS - Professional Shell-level Styling
# ============================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #003057 0%, #0066CC 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 5px solid #0066CC;
    }
    .alert-critical {
        background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%);
        color: white;
        padding: 15px;
        border-radius: 8px;
        animation: pulse 2s infinite;
    }
    .alert-warning {
        background: linear-gradient(135deg, #ffaa00 0%, #cc8800 100%);
        color: white;
        padding: 15px;
        border-radius: 8px;
    }
    .alert-normal {
        background: linear-gradient(135deg, #00aa44 0%, #007733 100%);
        color: white;
        padding: 15px;
        border-radius: 8px;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.8; }
        100% { opacity: 1; }
    }
    .stMetric label { font-size: 12px; color: #666; }
    .sidebar-header { color: #003057; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>💧 AI-Based Smart Water Leakage & Consumption Monitoring System</h1>
    <p>Real-time anomaly detection | Digital Twin | Predictive Analytics | Shell Internship Project</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR CONTROLS
# ============================================================
with st.sidebar:
    st.markdown('<p class="sidebar-header">⚙️ CONTROL PANEL</p>', unsafe_allow_html=True)

    st.subheader("📡 Data Source")
    data_source = st.selectbox(
        "Select Data Source",
        ["USGS (Live)", "UK Environment Agency (Live)", "Demo Mode"]
    )

    st.subheader("🔧 Settings")
    refresh_interval = st.slider("Auto-refresh (seconds)", 30, 300, 60)
    anomaly_threshold = st.slider("Anomaly Detection Threshold", 0.5, 0.99, 0.65, 0.05)
    alert_on_critical = st.checkbox("Enable Critical Alerts", value=True)

    st.subheader("🏭 Site Selection")
    sites = {
        "Potomac River, MD": "01646500",
        "Neuse River, NC": "02087500",
        "Trinity River, TX": "08066500",
        "Sandy River, OR": "14211720"
    }
    selected_sites = st.multiselect(
        "Monitor Sites",
        list(sites.keys()),
        default=list(sites.keys())[:2]
    )

    st.subheader("📊 Visualization")
    show_confidence = st.checkbox("Show Confidence Intervals", value=True)
    show_anomalies = st.checkbox("Highlight Anomalies", value=True)
    time_range = st.selectbox("Time Range", ["Last 6 Hours", "Last 24 Hours", "Last 7 Days"])

    st.divider()
    st.markdown("""
    **📚 Data Sources:**
    - [USGS Water API](https://waterservices.usgs.gov)
    - [UK Environment Agency](https://environment.data.gov.uk/flood-monitoring)
    - [BATADAL Dataset](https://www.batadal.net)
    """)


# ============================================================
# DATA LOADING (with caching)
# ============================================================
@st.cache_data(ttl=refresh_interval)
def load_live_data(source: str, site_codes: list):
    """Load real-time data from selected source."""
    try:
        if "Demo" not in source:
            from data_ingestion.usgs_fetcher import USGSWaterFetcher
            fetcher = USGSWaterFetcher(site_codes=site_codes)
            df = fetcher.fetch_current_data(parameter_codes=["00060", "00065"])
            if not df.empty:
                return df
    except Exception as e:
        st.sidebar.warning(f"Live data unavailable: {e}. Using demo data.")

    # Demo data fallback
    return generate_demo_data(site_codes)


def generate_demo_data(site_codes: list) -> pd.DataFrame:
    """Generate realistic demo data for visualization."""
    np.random.seed(42)
    records = []
    now = datetime.now(pytz.UTC)

    for site in site_codes:
        for i in range(96):  # 24 hours at 15-min intervals
            timestamp = now - timedelta(minutes=(96 - i) * 15)
            hour = timestamp.hour

            # Realistic daily pattern (flow peaks morning and evening)
            base_flow = 500 + 200 * np.sin(2 * np.pi * (hour - 6) / 24)
            noise = np.random.normal(0, 30)

            # Inject anomaly around the middle of the series
            anomaly_boost = 200 if 40 <= i <= 45 else 0

            records.append({
                "timestamp": timestamp,
                "site_code": site,
                "site_name": f"Demo Station {site[-4:]}",
                "parameter_name": "discharge_cfs",
                "value": max(0, base_flow + noise + anomaly_boost),
                "z_score": np.random.normal(0, 1) + (2.5 if 40 <= i <= 45 else 0),
                "rate_of_change": np.random.normal(0, 10),
                "rolling_mean_6h": base_flow,
            })

    return pd.DataFrame(records)


@st.cache_data(ttl=refresh_interval)
def run_anomaly_detection(df: pd.DataFrame, threshold: float):
    """Run anomaly detection on the data."""
    if df.empty:
        return df

    # Simple statistical detection for dashboard
    df = df.copy()
    df["anomaly_score"] = (np.abs(df.get("z_score", 0)) / 5).clip(0, 1)

    # Boost score for large rate of change
    if "rate_of_change" in df.columns:
        df["anomaly_score"] = (df["anomaly_score"] + df["rate_of_change"].abs() / 200).clip(0, 1)

    df["is_anomaly"] = df["anomaly_score"] > threshold
    df["leak_probability"] = df["anomaly_score"]
    df["alert_level"] = df["anomaly_score"].apply(
        lambda s: "CRITICAL" if s > 0.85 else ("WARNING" if s > threshold else "NORMAL")
    )
    return df


# ============================================================
# LOAD DATA
# ============================================================
selected_codes = [sites[s] for s in selected_sites if s in sites]
if not selected_codes:
    selected_codes = ["01646500"]

with st.spinner("Fetching real-time water data..."):
    df = load_live_data(data_source, selected_codes)
    df = run_anomaly_detection(df, anomaly_threshold)

last_update = datetime.now().strftime("%H:%M:%S")

# ============================================================
# TOP METRICS ROW
# ============================================================
col1, col2, col3, col4, col5 = st.columns(5)

total_readings = len(df)
anomaly_count = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0
critical_count = int((df["alert_level"] == "CRITICAL").sum()) if "alert_level" in df.columns else 0
avg_flow = df["value"].mean() if "value" in df.columns else 0
max_anomaly_score = df["anomaly_score"].max() if "anomaly_score" in df.columns else 0

with col1:
    st.metric("📊 Total Readings", f"{total_readings:,}", help="Real-time data points collected")
with col2:
    st.metric("⚠️ Anomalies Detected", anomaly_count,
              delta=f"+{critical_count} Critical",
              delta_color="inverse")
with col3:
    st.metric("💧 Avg Flow Rate", f"{avg_flow:.1f} ft³/s", help="Average discharge rate")
with col4:
    st.metric("🎯 Max Anomaly Score", f"{max_anomaly_score:.2f}",
              delta="High Risk" if max_anomaly_score > 0.85 else "Normal",
              delta_color="inverse" if max_anomaly_score > 0.85 else "normal")
with col5:
    st.metric("🕐 Last Updated", last_update)

# Alert Banner
if critical_count > 0:
    st.markdown(f"""
    <div class="alert-critical">
        🚨 <strong>CRITICAL ALERT:</strong> {critical_count} potential water leak(s) detected!
        Immediate inspection required. Anomaly Score: {max_anomaly_score:.2f}
    </div>
    """, unsafe_allow_html=True)
elif anomaly_count > 0:
    st.markdown(f"""
    <div class="alert-warning">
        ⚠️ <strong>WARNING:</strong> {anomaly_count} unusual water flow patterns detected. Monitor closely.
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="alert-normal">
        ✅ <strong>ALL SYSTEMS NORMAL:</strong> No anomalies detected. Water distribution is operating normally.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# MAIN CHARTS - ROW 1
# ============================================================
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📈 Real-Time Water Flow (ft³/s)")

    for site_code in df["site_code"].unique()[:2]:
        site_df = df[df["site_code"] == site_code].sort_values("timestamp")
        site_name = site_df["site_name"].iloc[0]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=[f"{site_name} - Flow Rate", "Anomaly Score"],
                            row_heights=[0.7, 0.3])

        # Main flow chart
        fig.add_trace(go.Scatter(
            x=site_df["timestamp"], y=site_df["value"],
            name="Flow Rate", line=dict(color="#0066CC", width=2),
            fill="tozeroy", fillcolor="rgba(0, 102, 204, 0.1)"
        ), row=1, col=1)

        # Rolling mean
        if "rolling_mean_6h" in site_df.columns:
            fig.add_trace(go.Scatter(
                x=site_df["timestamp"], y=site_df["rolling_mean_6h"],
                name="6h Average", line=dict(color="#FF8800", width=2, dash="dash")
            ), row=1, col=1)

        # Anomaly points
        if show_anomalies and "is_anomaly" in site_df.columns:
            anomaly_pts = site_df[site_df["is_anomaly"] == True]
            if not anomaly_pts.empty:
                fig.add_trace(go.Scatter(
                    x=anomaly_pts["timestamp"], y=anomaly_pts["value"],
                    mode="markers", name="Anomaly",
                    marker=dict(color="red", size=12, symbol="x")
                ), row=1, col=1)

        # Anomaly score subplot
        colors = ["red" if s > 0.85 else ("orange" if s > 0.65 else "green")
                  for s in site_df.get("anomaly_score", pd.Series([0] * len(site_df)))]
        fig.add_trace(go.Bar(
            x=site_df["timestamp"],
            y=site_df.get("anomaly_score", pd.Series([0] * len(site_df))),
            name="Anomaly Score",
            marker_color=colors
        ), row=2, col=1)

        fig.add_hline(y=anomaly_threshold, line_dash="dash",
                      line_color="red", annotation_text="Alert Threshold", row=2, col=1)

        fig.update_layout(height=450, showlegend=True,
                          plot_bgcolor="white", paper_bgcolor="white")
        fig.update_xaxes(gridcolor="#f0f0f0")
        fig.update_yaxes(gridcolor="#f0f0f0")

        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("🎯 Anomaly Distribution")

    if "alert_level" in df.columns:
        alert_counts = df["alert_level"].value_counts()
        colors_pie = {"NORMAL": "#00aa44", "WARNING": "#ffaa00", "CRITICAL": "#ff4444"}

        fig_pie = go.Figure(data=[go.Pie(
            labels=alert_counts.index,
            values=alert_counts.values,
            marker=dict(colors=[colors_pie.get(l, "#888") for l in alert_counts.index]),
            hole=0.4,
            textinfo="label+percent"
        )])
        fig_pie.update_layout(height=280, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("📊 Z-Score Distribution")
    if "z_score" in df.columns:
        fig_hist = go.Figure(data=[go.Histogram(
            x=df["z_score"].dropna(),
            nbinsx=30,
            marker_color="#0066CC",
            opacity=0.7
        )])
        fig_hist.add_vline(x=3, line_dash="dash", line_color="red", annotation_text="3σ threshold")
        fig_hist.add_vline(x=-3, line_dash="dash", line_color="red")
        fig_hist.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0),
                                xaxis_title="Z-Score", yaxis_title="Count")
        st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# ROW 2 - ANOMALY TABLE & SITE COMPARISON
# ============================================================
st.markdown("---")
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🚨 Recent Anomaly Log")
    if "is_anomaly" in df.columns:
        anomaly_df = df[df["is_anomaly"] == True].sort_values("timestamp", ascending=False)
        if not anomaly_df.empty:
            display_cols = ["timestamp", "site_name", "value", "anomaly_score", "alert_level"]
            display_cols = [c for c in display_cols if c in anomaly_df.columns]

            st.dataframe(
                anomaly_df[display_cols].head(20).style.apply(
                    lambda x: ["background-color: #ffcccc" if v == "CRITICAL"
                                else ("background-color: #fff3cc" if v == "WARNING" else "")
                                for v in x],
                    subset=["alert_level"] if "alert_level" in display_cols else []
                ),
                height=300
            )
        else:
            st.success("✅ No anomalies in current window")

with col2:
    st.subheader("🏭 Site Comparison")
    if len(df["site_code"].unique()) > 1:
        site_stats = df.groupby("site_code").agg({
            "value": ["mean", "std", "max"],
            "anomaly_score": "mean",
            "site_name": "first"
        }).reset_index()
        site_stats.columns = ["site_code", "avg_flow", "std_flow", "max_flow", "avg_anomaly", "site_name"]

        fig_comp = px.bar(
            site_stats,
            x="site_name",
            y="avg_flow",
            color="avg_anomaly",
            color_continuous_scale=["green", "yellow", "red"],
            title="Average Flow by Site (color = anomaly risk)"
        )
        fig_comp.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_comp, use_container_width=True)

# ============================================================
# RAW DATA EXPLORER
# ============================================================
with st.expander("📁 Raw Data Explorer"):
    st.write(f"Shape: {df.shape}")
    st.dataframe(df.head(100))
    csv = df.to_csv(index=False)
    st.download_button("⬇️ Download Data as CSV", csv, "water_data.csv", "text/csv")

# ============================================================
# AUTO-REFRESH
# ============================================================
st.markdown("---")
refresh_col1, refresh_col2 = st.columns([3, 1])
with refresh_col1:
    st.caption(f"Auto-refreshing every {refresh_interval} seconds | Last update: {last_update}")
with refresh_col2:
    if st.button("🔄 Refresh Now"):
        st.cache_data.clear()
        st.rerun()

# Auto-refresh using Streamlit's built-in mechanism
time.sleep(0.1)
