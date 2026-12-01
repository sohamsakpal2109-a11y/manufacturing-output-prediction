
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
sys.path.insert(0, str(BASE_DIR))

from backend.model_pipeline import (
    load_dataset,
    load_artifact,
    predict_output,
    classify_underperformance,
    recommendations_for_input,
    dataset_summary,
)

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Manufacturing Output Prediction | TNS Capstone",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# THEME TOKENS + GLOBAL CSS
# ============================================================================
ACCENT = "#14b8a6"       # teal
ACCENT_SOFT = "#0d9488"
DANGER = "#f87171"
WARNING = "#fbbf24"
SUCCESS = "#34d399"
INK = "#e5edf5"
MUTED = "#94a3b8"
SURFACE = "#121a2b"
SURFACE_2 = "#0f1626"
BORDER = "rgba(148, 163, 184, 0.14)"

PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_PAPER = "rgba(0,0,0,0)"
PLOTLY_FONT = dict(family="Inter, sans-serif", color=INK, size=13)
ACCENT_SCALE = ["#0f2a2a", "#0d9488", "#14b8a6", "#5eead4"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

/* ---------- App background ---------- */
.stApp {{
    background:
        radial-gradient(1100px 500px at 15% -10%, rgba(20,184,166,0.10), transparent 60%),
        radial-gradient(900px 500px at 100% 0%, rgba(56,189,248,0.06), transparent 55%),
        #0b1220;
}}

/* ---------- Hide default chrome ---------- */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}

/* ---------- Hero header ---------- */
.hero {{
    background: linear-gradient(120deg, rgba(20,184,166,0.16) 0%, rgba(15,23,42,0.0) 60%),
                linear-gradient(180deg, #101a2e 0%, #0d1526 100%);
    border: 1px solid {BORDER};
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    position: relative;
    overflow: hidden;
}}
.hero::after {{
    content: "";
    position: absolute;
    right: -60px; top: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(20,184,166,0.25), transparent 70%);
    border-radius: 50%;
}}
.hero-eyebrow {{
    color: {ACCENT};
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 8px;
}}
.hero-title {{
    font-size: 30px;
    font-weight: 800;
    color: {INK};
    margin: 0 0 6px 0;
    letter-spacing: -0.01em;
}}
.hero-subtitle {{
    color: {MUTED};
    font-size: 14.5px;
    max-width: 640px;
    line-height: 1.55;
}}
.badge-row {{ margin-top: 16px; display:flex; gap:8px; flex-wrap: wrap; }}
.badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(20,184,166,0.10);
    border: 1px solid rgba(20,184,166,0.35);
    color: #5eead4;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}}
.badge.muted {{
    background: rgba(148,163,184,0.08);
    border-color: {BORDER};
    color: {MUTED};
}}

/* ---------- Section labels ---------- */
.section-label {{
    color: {MUTED};
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin: 6px 0 12px 0;
    border-left: 3px solid {ACCENT};
    padding-left: 10px;
}}

/* ---------- Card container ---------- */
.card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.18);
}}

/* ---------- Streamlit metric cards ---------- */
div[data-testid="stMetric"] {{
    background: linear-gradient(180deg, {SURFACE} 0%, {SURFACE_2} 100%);
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 16px 18px 12px 18px;
    box-shadow: 0 6px 16px rgba(0,0,0,0.20);
    transition: border-color 0.2s ease, transform 0.15s ease;
}}
div[data-testid="stMetric"]:hover {{
    border-color: rgba(20,184,166,0.45);
    transform: translateY(-2px);
}}
div[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
div[data-testid="stMetricValue"] {{
    color: {INK} !important;
    font-weight: 800 !important;
}}

/* ---------- Tabs ---------- */
button[data-baseweb="tab"] {{
    font-weight: 600;
    font-size: 14.5px;
    color: {MUTED};
    padding: 10px 4px;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {ACCENT} !important;
}}
div[data-baseweb="tab-highlight"] {{
    background-color: {ACCENT} !important;
}}
div[data-baseweb="tab-border"] {{
    background-color: {BORDER} !important;
}}

/* ---------- Buttons ---------- */
.stButton > button {{
    background: linear-gradient(135deg, {ACCENT} 0%, {ACCENT_SOFT} 100%);
    color: #06201d;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    box-shadow: 0 8px 20px rgba(20,184,166,0.28);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}}
.stButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(20,184,166,0.4);
    color: #06201d;
}}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0d1526 0%, #0a0f1c 100%);
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] label {{
    color: {MUTED} !important;
    font-size: 13px;
    font-weight: 500;
}}

/* ---------- Recommendation / alert rows ---------- */
.rec-item {{
    display: flex;
    gap: 10px;
    align-items: flex-start;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 13.8px;
    color: {INK};
    line-height: 1.5;
}}
.rec-item.critical {{ border-left-color: {DANGER}; }}
.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13.5px;
    letter-spacing: 0.02em;
}}
.status-pill.good {{
    background: rgba(52,211,153,0.12);
    border: 1px solid rgba(52,211,153,0.4);
    color: {SUCCESS};
}}
.status-pill.bad {{
    background: rgba(248,113,113,0.12);
    border: 1px solid rgba(248,113,113,0.4);
    color: {DANGER};
}}

hr.soft {{
    border: none;
    border-top: 1px solid {BORDER};
    margin: 18px 0;
}}

.footer-note {{
    color: {MUTED};
    font-size: 12px;
    text-align: center;
    padding: 18px 0 4px 0;
}}
</style>
""", unsafe_allow_html=True)


def plotly_style(fig, height=None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PLOTLY_PAPER,
        plot_bgcolor=PLOTLY_PAPER,
        font=PLOTLY_FONT,
        margin=dict(l=10, r=10, t=48, b=10),
        title_font=dict(size=15, color=INK),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)", zerolinecolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", zerolinecolor="rgba(148,163,184,0.12)")
    return fig


artifact = load_artifact()
df = load_dataset()

# ============================================================================
# SIDEBAR — Equipment Parameters, grouped into clean expanders
# ============================================================================
st.sidebar.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:2px;">
        <div style="font-size:26px;">⚙️</div>
        <div>
            <div style="font-weight:800;font-size:16px;color:{INK};">Equipment Parameters</div>
            <div style="font-size:11.5px;color:{MUTED};">All 17 capstone input features</div>
        </div>
    </div>
    <hr class="soft" style="margin:10px 0 14px 0;">
    """,
    unsafe_allow_html=True,
)

with st.sidebar.expander("🌡️ Process Conditions", expanded=True):
    temp = st.number_input("Injection Temperature (°C)", value=215.0)
    pressure = st.number_input("Injection Pressure", value=116.0)
    cycle = st.number_input("Cycle Time", value=35.0)
    cooling = st.number_input("Cooling Time", value=12.0)
    viscosity = st.number_input("Material Viscosity", value=250.0)
    ambient = st.number_input("Ambient Temperature", value=23.0)

with st.sidebar.expander("🛠️ Machine & Operator", expanded=False):
    machine_age = st.number_input("Machine Age (years)", value=7.0)
    operator_exp = st.number_input("Operator Experience", value=30.0)
    maintenance = st.number_input("Maintenance Hours", value=50.0)

with st.sidebar.expander("🏷️ Categorical Context", expanded=False):
    shift = st.selectbox("Shift", ["Day", "Evening", "Night"])
    machine_type = st.selectbox("Machine Type", ["Type_A", "Type_B", "Type_C"])
    material_grade = st.selectbox("Material Grade", ["Economy", "Standard", "Premium"])
    day_of_week = st.selectbox(
        "Day of Week",
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    )

with st.sidebar.expander("📐 Derived Metrics", expanded=False):
    ratio = st.number_input("Temperature / Pressure Ratio", value=1.88)
    total_cycle = st.number_input("Total Cycle Time", value=47.0)
    efficiency = st.number_input("Efficiency Score", value=0.20, min_value=0.0, max_value=1.0)
    utilization = st.number_input("Machine Utilization", value=0.35, min_value=0.0, max_value=1.0)

with st.sidebar.expander("🕒 Time Context", expanded=False):
    hour = st.slider("Hour", 0, 23, 12)
    month = st.slider("Month", 1, 12, 1)

payload = {
    "Injection_Temperature": temp,
    "Injection_Pressure": pressure,
    "Cycle_Time": cycle,
    "Cooling_Time": cooling,
    "Material_Viscosity": viscosity,
    "Ambient_Temperature": ambient,
    "Machine_Age": machine_age,
    "Operator_Experience": operator_exp,
    "Maintenance_Hours": maintenance,
    "Shift": shift,
    "Machine_Type": machine_type,
    "Material_Grade": material_grade,
    "Day_of_Week": day_of_week,
    "Temperature_Pressure_Ratio": ratio,
    "Total_Cycle_Time": total_cycle,
    "Efficiency_Score": efficiency,
    "Machine_Utilization": utilization,
    "Hour": hour,
    "Month": month,
}

st.sidebar.markdown("<hr class='soft'>", unsafe_allow_html=True)
st.sidebar.markdown(
    f"""
    <div style="font-size:12px;color:{MUTED};line-height:1.6;">
        <b style="color:{INK};">TNS India Foundation</b><br>
        AI/ML Capstone Project<br>
        Supervised Learning • Regression
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# HERO HEADER
# ============================================================================
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-eyebrow">Manufacturing Analytics · Predictive Maintenance</div>
        <div class="hero-title">🏭 Manufacturing Equipment Output Prediction</div>
        <div class="hero-subtitle">
            Estimate hourly production output from live equipment and process parameters,
            flag underperformance risk early, and get targeted operating recommendations —
            powered by a regression model trained on 17 engineered manufacturing features.
        </div>
        <div class="badge-row">
            <span class="badge">📊 Linear Regression</span>
            <span class="badge">🧮 17 Features</span>
            <span class="badge muted">R² {artifact["metrics"]["testing"]["R2"]:.3f}</span>
            <span class="badge muted">TNS Capstone</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_dashboard, tab_predict, tab_eda, tab_monitor = st.tabs([
    "📊  Dashboard",
    "🔮  Predict Output",
    "🔎  EDA & Feature Analysis",
    "🚨  Underperformance & Recommendations",
])

# ============================================================================
# TAB 1 — DASHBOARD
# ============================================================================
with tab_dashboard:
    s = dataset_summary()

    st.markdown('<div class="section-label">Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", f"{s['rows']:,}")
    c2.metric("Average Output", f"{s['target']['mean']:.2f}", help="Mean Parts Per Hour")
    c3.metric("Minimum Output", f"{s['target']['min']:.2f}")
    c4.metric("Maximum Output", f"{s['target']['max']:.2f}")

    st.markdown('<div class="section-label" style="margin-top:22px;">Linear Regression Evaluation</div>', unsafe_allow_html=True)
    test = artifact["metrics"]["testing"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²", f"{test['R2']:.4f}")
    m2.metric("RMSE", f"{test['RMSE']:.4f}")
    m3.metric("MSE", f"{test['MSE']:.4f}")
    m4.metric("MAE", f"{test['MAE']:.4f}")

    st.markdown('<div class="section-label" style="margin-top:22px;">Underperformance Detection</div>', unsafe_allow_html=True)
    u = artifact["metrics"]["underperformance"]
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.metric("Threshold", f"{u['threshold_parts_per_hour']:.2f}")
    u2.metric("Precision", f"{u['precision']:.3f}")
    u3.metric("Recall", f"{u['recall']:.3f}")
    u4.metric("F1", f"{u['f1_score']:.3f}")
    u5.metric("Accuracy", f"{u['accuracy']:.3f}")

    st.markdown('<div class="section-label" style="margin-top:22px;">Production Trend</div>', unsafe_allow_html=True)
    raw = pd.read_csv(BASE_DIR / "data" / "manufacturing_dataset_1000_samples.csv")
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], format="%d-%m-%Y %H:%M", errors="coerce")

    fig = px.line(raw, x="Timestamp", y="Parts_Per_Hour")
    fig.update_traces(line=dict(color=ACCENT, width=1.4))
    fig.add_hline(
        y=u["threshold_parts_per_hour"], line_dash="dot", line_color=DANGER,
        annotation_text="Underperformance threshold", annotation_font_color=DANGER,
    )
    fig.update_layout(title="Hourly Production Output Over Time")
    st.plotly_chart(plotly_style(fig, height=380), use_container_width=True)

# ============================================================================
# TAB 2 — PREDICT
# ============================================================================
with tab_predict:
    st.markdown('<div class="section-label">Current Input Parameters</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown(
            f"""
            <div class="card">
            <b style="color:{ACCENT};">Process & Machine</b><br><br>
            • Temperature: <b>{temp}</b> °C<br>
            • Pressure: <b>{pressure}</b><br>
            • Cycle Time: <b>{cycle}</b><br>
            • Cooling Time: <b>{cooling}</b><br>
            • Viscosity: <b>{viscosity}</b><br>
            • Ambient Temperature: <b>{ambient}</b><br>
            • Machine Age: <b>{machine_age}</b><br>
            • Operator Experience: <b>{operator_exp}</b><br>
            • Maintenance Hours: <b>{maintenance}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="card">
            <b style="color:{ACCENT};">Context & Derived</b><br><br>
            • Shift: <b>{shift}</b><br>
            • Machine Type: <b>{machine_type}</b><br>
            • Material Grade: <b>{material_grade}</b><br>
            • Day: <b>{day_of_week}</b><br>
            • Temperature/Pressure Ratio: <b>{ratio}</b><br>
            • Total Cycle Time: <b>{total_cycle}</b><br>
            • Efficiency Score: <b>{efficiency}</b><br>
            • Machine Utilization: <b>{utilization}</b><br>
            • Hour / Month: <b>{hour} / {month}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    predict_clicked = st.button("🔮 Predict Output", type="primary")

    if predict_clicked:
        result = predict_output(payload, artifact)
        status = classify_underperformance(result, artifact["threshold"])
        threshold = artifact["threshold"]
        is_good = status != "Underperforming"

        st.markdown("<hr class='soft'>", unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1.4])

        with r1:
            st.metric("Predicted Parts Produced / Hour", f"{result:.2f}")
            pill_class = "good" if is_good else "bad"
            pill_icon = "✅" if is_good else "⚠️"
            st.markdown(
                f"""<span class="status-pill {pill_class}">{pill_icon} {status}</span>""",
                unsafe_allow_html=True,
            )
            st.caption(f"Underperformance threshold: {threshold:.2f} parts/hour")

        with r2:
            gauge_max = max(result, threshold) * 1.4 if max(result, threshold) > 0 else 1
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result,
                number={"suffix": " pph", "font": {"color": INK, "size": 30}},
                gauge={
                    "axis": {"range": [0, gauge_max], "tickcolor": MUTED},
                    "bar": {"color": SUCCESS if is_good else DANGER},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, threshold], "color": "rgba(248,113,113,0.18)"},
                        {"range": [threshold, gauge_max], "color": "rgba(52,211,153,0.12)"},
                    ],
                    "threshold": {
                        "line": {"color": DANGER, "width": 3},
                        "thickness": 0.85,
                        "value": threshold,
                    },
                },
            ))
            st.plotly_chart(plotly_style(fig, height=230), use_container_width=True)

        st.markdown('<div class="section-label" style="margin-top:8px;">Recommendations</div>', unsafe_allow_html=True)
        for rec in recommendations_for_input(payload, result, artifact):
            css_class = "critical" if ("below the underperformance threshold" in rec) else ""
            st.markdown(f'<div class="rec-item {css_class}">💡 {rec}</div>', unsafe_allow_html=True)

# ============================================================================
# TAB 3 — EDA
# ============================================================================
with tab_eda:
    st.markdown('<div class="section-label">Missing Values</div>', unsafe_allow_html=True)
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        st.dataframe(missing.rename("Missing Count").to_frame(), use_container_width=True)
    else:
        st.success("✅ No missing values found in the dataset.")

    st.markdown('<div class="section-label" style="margin-top:20px;">Correlation with Parts Per Hour</div>', unsafe_allow_html=True)
    numeric = df.select_dtypes(include=np.number)
    corr_series = numeric.corr()["Parts_Per_Hour"].sort_values(ascending=False)

    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.dataframe(corr_series.rename("Correlation").to_frame(), use_container_width=True, height=380)
    with col_b:
        bar_df = corr_series.drop("Parts_Per_Hour").reset_index()
        bar_df.columns = ["Feature", "Correlation"]
        fig = px.bar(
            bar_df.sort_values("Correlation"), x="Correlation", y="Feature", orientation="h",
            color="Correlation", color_continuous_scale=["#f87171", "#1f2937", ACCENT],
        )
        fig.update_layout(title="Feature Correlation with Output", coloraxis_showscale=False)
        st.plotly_chart(plotly_style(fig, height=380), use_container_width=True)

    st.markdown('<div class="section-label" style="margin-top:20px;">Numerical Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr_matrix = numeric.corr()
    fig = px.imshow(
        corr_matrix, zmin=-1, zmax=1, color_continuous_scale="teal",
        aspect="auto",
    )
    fig.update_layout(title="Correlation Heatmap", height=560)
    st.plotly_chart(plotly_style(fig, height=560), use_container_width=True)

    st.markdown('<div class="section-label" style="margin-top:20px;">Categorical Feature Analysis</div>', unsafe_allow_html=True)
    category = st.selectbox(
        "Choose categorical feature",
        ["Shift", "Machine_Type", "Material_Grade", "Day_of_Week"],
    )
    grouped = df.groupby(category)["Parts_Per_Hour"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(grouped, x=category, y="Parts_Per_Hour", color="Parts_Per_Hour",
                 color_continuous_scale=ACCENT_SCALE)
    fig.update_layout(title=f"Average Output by {category}", coloraxis_showscale=False)
    st.plotly_chart(plotly_style(fig, height=360), use_container_width=True)

    st.markdown('<div class="section-label" style="margin-top:20px;">Numerical Feature vs Output</div>', unsafe_allow_html=True)
    parameter = st.selectbox(
        "Choose numerical feature",
        [
            "Injection_Temperature", "Injection_Pressure", "Cycle_Time",
            "Cooling_Time", "Material_Viscosity", "Ambient_Temperature",
            "Machine_Age", "Operator_Experience", "Maintenance_Hours",
            "Temperature_Pressure_Ratio", "Total_Cycle_Time",
            "Efficiency_Score", "Machine_Utilization",
        ],
    )
    fig = px.scatter(
        df, x=parameter, y="Parts_Per_Hour", opacity=0.55,
        color_discrete_sequence=[ACCENT],
        trendline="ols",
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(title=f"{parameter} vs Parts Per Hour")
    st.plotly_chart(plotly_style(fig, height=380), use_container_width=True)

    st.markdown('<div class="section-label" style="margin-top:20px;">Model Feature Influence</div>', unsafe_allow_html=True)
    fi = pd.DataFrame(artifact["feature_importance"]).head(15)
    col_c, col_d = st.columns([1, 1.3])
    with col_c:
        st.dataframe(fi, use_container_width=True, height=420)
    with col_d:
        fig = px.bar(
            fi.sort_values("Absolute_Coefficient"),
            x="Absolute_Coefficient", y="Feature", orientation="h",
            color="Absolute_Coefficient", color_continuous_scale=ACCENT_SCALE,
        )
        fig.update_layout(title="Top 15 Features by |Coefficient|", coloraxis_showscale=False)
        st.plotly_chart(plotly_style(fig, height=420), use_container_width=True)

# ============================================================================
# TAB 4 — MONITORING
# ============================================================================
with tab_monitor:
    threshold = float(artifact["threshold"])
    st.markdown(
        f"""
        <div class="card" style="border-left:3px solid {ACCENT};">
        ℹ️ Underperformance is defined as predicted Parts Per Hour below
        <b>{threshold:.2f}</b>, the 25th percentile of training outputs.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    prediction = predict_output(payload, artifact)
    status = classify_underperformance(prediction, threshold)
    is_good = status != "Underperforming"

    pill_class = "good" if is_good else "bad"
    pill_icon = "✅" if is_good else "⚠️"
    st.markdown(
        f"""
        <div class="card">
        <span class="status-pill {pill_class}">{pill_icon} Current configuration:
        {prediction:.2f} parts/hour → {"NORMAL / GOOD" if is_good else "UNDERPERFORMING"}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label" style="margin-top:20px;">Operating-Range Checks</div>', unsafe_allow_html=True)
    alerts = []
    ranges = artifact["operating_ranges"]
    for col, info in ranges.items():
        value = payload.get(col)
        if value is None:
            continue
        if value < info["lower"] or value > info["upper"]:
            alerts.append(
                f"{col}: {value:.2f} is outside the training-data IQR "
                f"reference ({info['lower']:.2f}–{info['upper']:.2f})."
            )

    if alerts:
        for alert in alerts:
            st.markdown(f'<div class="rec-item critical">⚠️ {alert}</div>', unsafe_allow_html=True)
    else:
        st.success("✅ All monitored numerical parameters are inside their IQR reference ranges.")

    st.markdown('<div class="section-label" style="margin-top:20px;">Recommendations</div>', unsafe_allow_html=True)
    for rec in recommendations_for_input(payload, prediction, artifact):
        css_class = "critical" if ("below the underperformance threshold" in rec) else ""
        st.markdown(f'<div class="rec-item {css_class}">💡 {rec}</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">TNS India Foundation · AI/ML Capstone · Manufacturing Output Prediction</div>',
    unsafe_allow_html=True,
)
