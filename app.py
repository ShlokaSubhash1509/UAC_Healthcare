"""
app.py - Streamlit dashboard for Care Transition Efficiency & Placement Outcome Analytics.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from metrics import (load_data, add_metrics, kpi_summary, stagnation_periods,
                     monthly_summary)

st.set_page_config(page_title="UAC Care Pipeline Analytics", page_icon="📊", layout="wide")

BLUE, ORANGE, GREEN, RED, GREY = "#2a6fdb", "#e8833a", "#2f9e6e", "#d64545", "#8a8f98"
DEFAULT_DATA = Path(__file__).parent / "data" / "HHS_Unaccompanied_Alien_Children_Program.csv"


@st.cache_data
def get_data(file):
    return load_data(file)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Controls")
upload = st.sidebar.file_uploader("Upload a newer CSV (optional)", type="csv")
raw = get_data(upload if upload else DEFAULT_DATA)

min_d, max_d = raw["date"].min().date(), raw["date"].max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
else:
    start, end = min_d, max_d

window_days = st.sidebar.select_slider("Rolling window (days)", options=[7, 14, 28, 56, 90], value=28)
exclude_suspect = st.sidebar.toggle("Exclude suspected copied CBP records", value=True,
                                    help="252 CBP-side rows repeat a later date's exact values. Excluding them is recommended.")

st.sidebar.subheader("Alert thresholds")
th_transfer = st.sidebar.slider("Transfer efficiency below", 0.0, 1.5, 0.50, 0.05)
th_discharge = st.sidebar.slider("Discharge effectiveness below (% per day)", 0.0, 4.0, 1.0, 0.1) / 100
th_backlog = st.sidebar.slider("Backlog growing for at least (days)", 7, 60, 14, 1)

# metrics are computed on the full history (so rolling windows are correct), then filtered
full = add_metrics(raw, window=f"{window_days}D")
d = full[(full["date"].dt.date >= start) & (full["date"].dt.date <= end)].copy()
if len(d) < 3:
    st.warning("Select a wider date range (at least 3 reporting days).")
    st.stop()
cbp = d[~d["cbp_suspect"]] if exclude_suspect else d
k = kpi_summary(d, exclude_suspect)

# ---------------------------------------------------------------- header + KPIs
st.title("UAC Care Pipeline: Transition Efficiency & Placement Outcomes")
st.caption(f"HHS Unaccompanied Alien Children Program data · {start:%d %b %Y} – {end:%d %b %Y} · {len(d)} reporting days")


def fmt(v, kind):
    if pd.isna(v):
        return "n/a"
    return {"ratio": f"{v:.2f}", "pct": f"{v*100:.2f}%", "num": f"{v:+.1f}/day", "score": f"{v:.0f}/100"}[kind]


c = st.columns(5)
c[0].metric("Transfer Efficiency Ratio", fmt(k["Transfer Efficiency Ratio"], "ratio"),
            help="Transfers out of CBP ÷ children in CBP custody. Higher = faster CBP → HHS movement.")
c[1].metric("Discharge Effectiveness", fmt(k["Discharge Effectiveness Index"], "pct"),
            help="Discharges ÷ children in HHS care, per day. Higher = faster sponsor placement.")
c[2].metric("Pipeline Throughput", fmt(k["Pipeline Throughput"], "ratio"),
            help="Total discharges ÷ total apprehensions. Above 1 = system draining, below 1 = filling up.")
c[3].metric("Backlog Accumulation", fmt(k["Backlog Accumulation Rate"], "num"),
            help="Change in total children (CBP + HHS) per calendar day. Positive = backlog growing.",
            delta_color="inverse")
c[4].metric("Outcome Stability", fmt(k["Outcome Stability Score"], "score"),
            help="100 × (1 − coefficient of variation) of discharge effectiveness over the rolling window.")

c2 = st.columns(3)
c2[0].metric("Implied avg days in HHS care", f"{k['Implied avg days in HHS care']:.0f}" if pd.notna(k['Implied avg days in HHS care']) else "n/a")
c2[1].metric("Implied avg days in CBP custody", f"{k['Implied avg days in CBP custody']:.1f}" if pd.notna(k['Implied avg days in CBP custody']) else "n/a")
c2[2].metric("Children in system (latest)", f"{int(d['total_load'].iloc[-1]):,}")

# ---------------------------------------------------------------- alerts
alerts = []
latest = d.tail(10)
latest_cbp = cbp.tail(10)
if len(latest_cbp) and latest_cbp["transfer_eff"].mean() < th_transfer:
    alerts.append(f"Transfer efficiency over the last 10 reports averages **{latest_cbp['transfer_eff'].mean():.2f}**, below {th_transfer:.2f}.")
if latest["discharge_eff"].mean() < th_discharge:
    alerts.append(f"Discharge effectiveness over the last 10 reports averages **{latest['discharge_eff'].mean()*100:.2f}%/day**, below {th_discharge*100:.1f}%.")
stag = stagnation_periods(d, min_days=th_backlog)
if len(stag):
    last = stag.iloc[-1]
    alerts.append(f"{len(stag)} backlog-growth period(s) of {th_backlog}+ days in range; latest **{last['start']} → {last['end']}** (+{last['children_added']:,} children).")
if alerts:
    for a in alerts:
        st.error("⚠️ " + a)
else:
    st.success("No thresholds breached in the selected range.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Pipeline flow", "Efficiency panels", "Bottlenecks", "Outcome trends", "Data & quality"])

# ---------------------------------------------------------------- 1. pipeline
with tab1:
    st.subheader("Care pipeline: CBP custody → HHS care → sponsor placement")
    # Stage-by-stage view: flow INTO each stage (bars) and children WAITING in each stage (cards)
    stages = ["1. Apprehended → CBP custody", "2. Transferred CBP → HHS", "3. Discharged HHS → sponsor"]
    flows = [cbp[c].astype(float).mean() for c in ["apprehended", "transferred", "discharged"]]  # same rows for a fair comparison
    fig = go.Figure(go.Bar(x=flows, y=stages, orientation="h", marker_color=[ORANGE, BLUE, GREEN],
                           text=[f"{v:,.0f} / day" for v in flows], textposition="outside"))
    fig.update_layout(title="Average flow per reporting day at each pipeline stage", height=280,
                      yaxis=dict(autorange="reversed"), xaxis_title="Children per reporting day",
                      margin=dict(l=10, r=40, t=50, b=10), xaxis_range=[0, max(flows) * 1.2])
    st.plotly_chart(fig, width='stretch')
    s1, s2, s3 = st.columns(3)
    s1.metric("Waiting in CBP custody (avg)", f"{cbp['cbp_custody'].astype(float).mean():,.0f}")
    s2.metric("In HHS care (avg)", f"{d['hhs_care'].astype(float).mean():,.0f}")
    s3.metric("Placed with sponsors (total in range)", f"{int(d['discharged'].sum()):,}")
    st.caption("Exits above entries mean the system is draining; entries above exits mean a backlog is building. "
               "Dataset totals only cover reporting days (Sun–Thu).")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["date"], y=d["hhs_care"], name="In HHS care", stackgroup="one", line=dict(color=BLUE)))
    fig.add_trace(go.Scatter(x=d["date"], y=d["cbp_custody"], name="In CBP custody", stackgroup="one", line=dict(color=ORANGE)))
    fig.update_layout(title="Active care load", height=360, yaxis_title="Children", hovermode="x unified")
    st.plotly_chart(fig, width='stretch')

# ---------------------------------------------------------------- 2. efficiency
with tab2:
    choice = st.radio("Metric", ["Transfer Efficiency Ratio", "Discharge Effectiveness", "Pipeline Throughput (7-day)"], horizontal=True)
    col, src, thr, scale = {
        "Transfer Efficiency Ratio": ("transfer_eff", cbp, th_transfer, 1),
        "Discharge Effectiveness": ("discharge_eff", d, th_discharge, 100),
        "Pipeline Throughput (7-day)": ("throughput_7d", cbp, 1.0, 1),
    }[choice]
    s = src.set_index("date")[col] * scale
    roll = s.rolling(f"{window_days}D").mean()
    below = s[s < thr * scale]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s, mode="markers", name="Daily", marker=dict(size=4, color=GREY, opacity=.5)))
    fig.add_trace(go.Scatter(x=roll.index, y=roll, name=f"{window_days}-day mean", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=below.index, y=below, mode="markers", name="Below threshold", marker=dict(size=6, color=RED)))
    fig.add_hline(y=thr * scale, line_dash="dash", line_color=RED, annotation_text="threshold")
    fig.update_layout(height=420, yaxis_title=choice + (" (%)" if scale == 100 else ""), hovermode="x unified")
    st.plotly_chart(fig, width='stretch')
    st.caption(f"{len(below)} of {s.notna().sum()} reporting days below threshold ({len(below)/max(s.notna().sum(),1):.0%}).")

# ---------------------------------------------------------------- 3. bottlenecks
with tab3:
    st.subheader("Inflow vs successful exits")
    r = d.set_index("date")[["transferred", "discharged"]].astype(float)
    if exclude_suspect:
        r.loc[d.set_index("date")["cbp_suspect"], "transferred"] = None
    r = r.rolling(f"{window_days}D").mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.index, y=r["transferred"], name="Transfers into HHS", line=dict(color=ORANGE, width=2.5)))
    fig.add_trace(go.Scatter(x=r.index, y=r["discharged"], name="Discharges to sponsors", line=dict(color=GREEN, width=2.5)))
    fig.update_layout(height=360, yaxis_title=f"Children per report ({window_days}-day mean)", hovermode="x unified")
    st.plotly_chart(fig, width='stretch')

    br = d.set_index("date")["backlog_rate"].rolling(f"{window_days}D").mean()
    fig = go.Figure(go.Bar(x=br.index, y=br, marker_color=[RED if v > 0 else GREEN for v in br.fillna(0)]))
    fig.update_layout(title="Backlog accumulation rate (red = growing)", height=320, yaxis_title="Children per day")
    st.plotly_chart(fig, width='stretch')

    st.markdown(f"**Backlog-growth periods ({th_backlog}+ days)**")
    st.dataframe(stag, width='stretch', hide_index=True)

# ---------------------------------------------------------------- 4. trends
with tab4:
    m = monthly_summary(d, exclude_suspect)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m["month"], y=m["discharge_eff"] * 100, name="Discharge effectiveness (%/day)", line=dict(color=GREEN, width=3)))
    fig.add_trace(go.Scatter(x=m["month"], y=1 / m["discharge_eff"], name="Implied avg days in care", yaxis="y2", line=dict(color=GREY, dash="dash")))
    fig.update_layout(title="Month-over-month placement trend", height=400, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15),
                      yaxis=dict(title="% discharged per day"), yaxis2=dict(title="Implied days in care", overlaying="y", side="right", tickformat=".0f", rangemode="tozero"))
    st.plotly_chart(fig, width='stretch')

    a, b = st.columns(2)
    order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
    wk = d[d["weekday"].isin(order)]
    a.plotly_chart(px.box(wk, x="weekday", y="discharged", category_orders={"weekday": order},
                          title="Discharges by reporting day", color_discrete_sequence=[GREEN]), width='stretch')
    a.caption("No Friday/Saturday reports exist; Sunday may include weekend activity.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["date"], y=d["stability_score"], name="Stability score", line=dict(color=BLUE)))
    dr = d[d["discharge_drop"]]
    fig.add_trace(go.Scatter(x=dr["date"], y=[3] * len(dr), mode="markers", name="Sudden drop", marker=dict(color=RED, symbol="triangle-down", size=10)))
    fig.update_layout(title="Outcome Stability Score", yaxis_range=[0, 100], height=420)
    b.plotly_chart(fig, width='stretch')

# ---------------------------------------------------------------- 5. data
with tab5:
    st.markdown(f"- **{int(full['cbp_suspect'].sum())}** CBP-side rows repeat a later date's exact values (mostly 2023) and are "
                f"{'excluded from' if exclude_suspect else 'included in'} CBP-based metrics.\n"
                "- Data is reported Sunday–Thursday; Friday/Saturday are missing, so rolling windows use calendar days.")
    show = d[["date", "apprehended", "cbp_custody", "transferred", "hhs_care", "discharged",
              "transfer_eff", "discharge_eff", "backlog_rate", "stability_score", "cbp_suspect"]]
    st.dataframe(show.sort_values("date", ascending=False), width='stretch', hide_index=True)
    st.download_button("Download filtered data with metrics (CSV)", show.to_csv(index=False), "uac_metrics.csv", "text/csv")
