import html
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core
from core import FEATURES, FRIENDLY

st.set_page_config(page_title="NetPulse · Outage Prediction", page_icon="📡", layout="wide")

BLUE, RED, AMBER, GREEN, MUTED = "#38BDF8", "#F87171", "#FBBF24", "#34D399", "#94A3B8"
SERIES = [BLUE, "#A78BFA", AMBER, GREEN, RED, "#F472B6"]
LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=48, b=10),
              font=dict(color="#E5ECF6"), legend=dict(orientation="h", y=-0.18))

st.markdown(
    """
<style>
.block-container { padding-top: 2rem; max-width: 1320px; }
.hero { background: radial-gradient(1000px 260px at 0% -30%, #38BDF833, transparent),
        linear-gradient(135deg, #17223A, #101827 70%); border: 1px solid #24324F; border-radius: 20px;
        padding: 30px 34px; margin-bottom: 18px; }
.hero h1 { margin: 0 0 6px; font-size: 2.1rem; letter-spacing: -0.02em; }
.hero p { color: #94A3B8; margin: 0; max-width: 800px; font-size: 1.02rem; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
        border: 1px solid #24324F; color: #94A3B8; margin: 12px 6px 0 0; }
.card { background: #17223A; border: 1px solid #24324F; border-radius: 16px; padding: 16px 18px; height: 100%; }
.card .k { color: #94A3B8; font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; }
.card .v { font-size: 1.8rem; font-weight: 700; margin-top: 2px; }
.card .s { color: #94A3B8; font-size: .82rem; }
.site { margin-bottom: 14px; background: #17223A; border: 1px solid #24324F; border-radius: 16px; padding: 16px 18px; }
.site .name { font-weight: 700; font-size: 1.05rem; }
.site .score { font-size: 2.4rem; font-weight: 800; line-height: 1.1; }
.site .bar { height: 6px; background: #24324F; border-radius: 6px; margin: 8px 0 6px; overflow: hidden; }
.site .bar > div { height: 100%; border-radius: 6px; }
.site .meta { color: #94A3B8; font-size: .82rem; }
.badge { float: right; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 700; }
.alert { background: #1F1A2E; border: 1px solid #3B2A3F; border-left: 4px solid #F87171; border-radius: 12px;
         padding: 12px 16px; margin-bottom: 8px; }
.alert.ok { background: #132A26; border-color: #1E4A3F; border-left-color: #34D399; }
.muted { color: #94A3B8; }
button[kind="primary"] { color: #0B1220 !important; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


def card(label, value, sub="", color=None):
    style = f"color:{color}" if color else ""
    st.markdown(f"<div class='card'><div class='k'>{label}</div><div class='v' style='{style}'>{value}</div>"
                f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def chart(fig, **kw):
    fig.update_layout(**{**LAYOUT, **kw})
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


@st.cache_resource
def models():
    return core.load_models()


@st.cache_data(show_spinner="Reading the KPI file and scoring every hour…")
def prepare(raw: bytes):
    return core.score(core.load_data(raw), models())


@st.cache_data(show_spinner="Forecasting congestion with Prophet…")
def forecast(series: pd.DataFrame, days: int):
    from prophet import Prophet

    m = Prophet(daily_seasonality=True, weekly_seasonality=True)
    m.fit(series)
    fut = m.make_future_dataframe(periods=days * 24, freq="h")
    out = m.predict(fut)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(0, 100)
    return out


def report_html(health, inc, threshold, period, sample):
    rows = "".join(
        f"<tr><td>{html.escape(str(r.Site))}</td><td style='color:{core.status(r.Health)[1]}'><b>{r.Health}</b> "
        f"{core.status(r.Health)[0]}</td><td>{r._3}</td><td>{r._4}</td></tr>"
        for r in health.itertuples())
    incs = "".join(
        f"<tr><td>{html.escape(str(r.Site))}</td><td>{r.Start:%d %b %H:00} – {r.End:%d %b %H:00}</td>"
        f"<td>{r.Hours}</td><td>{r._5:.0%}</td><td>{html.escape(r._6)}</td></tr>" for r in inc.head(20).itertuples()
    ) or "<tr><td colspan=5>No incidents at this threshold.</td></tr>"
    note = "<p><b>Note:</b> generated from synthetic sample data.</p>" if sample else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>NetPulse report</title><style>
body{{font-family:system-ui,sans-serif;background:#101827;color:#E5ECF6;max-width:900px;margin:40px auto;padding:0 20px}}
h1{{color:#38BDF8}} table{{width:100%;border-collapse:collapse;margin:12px 0 28px}}
td,th{{border-bottom:1px solid #24324F;padding:8px;text-align:left}} th{{color:#94A3B8;font-weight:600}}
</style></head><body><h1>📡 NetPulse network report</h1><p>{period} · alert threshold {threshold:.0%}</p>{note}
<h2>Site health</h2><table><tr><th>Site</th><th>Health</th><th>Alert hours</th><th>Avg congestion %</th></tr>
{rows}</table><h2>Incidents</h2><table><tr><th>Site</th><th>When</th><th>Hours</th><th>Peak risk</th>
<th>Likely cause</th></tr>{incs}</table>
<p style="color:#94A3B8">Health starts at 100, loses 10 points per alert hour per week (max 70) and up to 30 points
for the highest risk in the last 7 days. Outage risk comes from a Random Forest model trained on one operator's data.
</p></body></html>"""


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 📡 NetPulse")
    st.caption("Outage prediction and congestion forecasting for LTE cell sites.")
    uploaded = st.file_uploader("Upload your KPI export (.xlsx)", type=["xlsx"],
                                help="Hourly KPIs per site. See **How it works** for the column list.")
    if uploaded is None:
        st.info("Showing built-in **sample data**: 3 sites, 30 days, with a stressed period on SITE_B.", icon="✨")
    st.divider()
    threshold = st.slider("Alert sensitivity (risk threshold)", 0.1, 0.9, 0.5, 0.05,
                          help="Lower = more alerts, catch more problems. Higher = fewer, more certain alerts.")
    horizon = st.slider("Forecast horizon (days)", 3, 30, 7)
    st.divider()
    st.caption("Built by Muhammad Naeem Akhtar · [GitHub](https://github.com/naeemakhtartheai/outage-prediction-app)")

st.markdown(
    """<div class="hero"><h1>Spot network outages before your customers do.</h1>
<p>NetPulse reads hourly KPI data from your LTE sites, scores every hour for outage risk, tells you in plain words
which sites need attention and why, and forecasts congestion ahead so engineers can act early.</p>
<span class="pill">🌲 Random Forest risk model</span><span class="pill">🔮 Prophet forecasting</span>
<span class="pill">🗂️ Excel in, report out</span></div>""",
    unsafe_allow_html=True,
)

if uploaded is not None:
    raw = uploaded.getvalue()
else:
    with open(core.SAMPLE, "rb") as f:
        raw = f.read()

try:
    data = prepare(raw).copy()
except ValueError as e:
    st.error(f"**We couldn't read this file.** {e}", icon="🚫")
    st.caption("Required columns: FRAGMENT_DATE plus " + ", ".join(FEATURES) + ". Remove the upload to go back to sample data.")
    st.stop()

site_col = core.site_column(data)
data["Alert"] = data["Outage risk"] >= threshold
health = core.health(data, threshold, site_col)
inc = core.incidents(data, threshold, site_col)
period = f"{data['FRAGMENT_DATE'].min():%d %b %Y} – {data['FRAGMENT_DATE'].max():%d %b %Y}"

# ---------------------------------------------------------------- site status board
st.markdown(f"#### Site health <span class='muted' style='font-size:.85rem;font-weight:400'>· {period}</span>",
            unsafe_allow_html=True)
cols = st.columns(min(len(health), 4) or 1)
for i, r in enumerate(health.head(8).itertuples()):
    label, color = core.status(r.Health)
    with cols[i % len(cols)]:
        st.markdown(
            f"<div class='site'><span class='badge' style='background:{color}22;color:{color}'>{label}</span>"
            f"<div class='name'>{html.escape(str(r.Site))}</div>"
            f"<div class='score' style='color:{color}'>{r.Health}</div>"
            f"<div class='bar'><div style='width:{r.Health}%;background:{color}'></div></div>"
            f"<div class='meta'>{r._3} alert hours · {r._4}% avg congestion</div></div>",
            unsafe_allow_html=True)
if len(health) > 8:
    st.caption(f"Showing the 8 sites with the lowest health of {len(health)}. See **Sites** for all.")

# ---------------------------------------------------------------- plain-language summary
st.markdown("#### What needs attention")
if inc.empty:
    st.markdown("<div class='alert ok'>✅ <b>All clear.</b> No hour reached the alert threshold in this period."
                "</div>", unsafe_allow_html=True)
else:
    for r in inc.head(3).itertuples():
        st.markdown(
            f"<div class='alert'>⚠️ <b>{html.escape(str(r.Site))}</b> had a likely outage window on "
            f"<b>{r.Start:%a %d %b, %H:00}</b> lasting <b>{r.Hours} h</b> (peak risk {r._5:.0%}). "
            f"<span class='muted'>Driven by {html.escape(r._6)}.</span></div>", unsafe_allow_html=True)
    if len(inc) > 3:
        st.caption(f"Plus {len(inc) - 3} more in the **Incidents** tab.")

st.write("")
a, b, c, d = st.columns(4)
alerts = int(data["Alert"].sum())
with a:
    n_sites = data[site_col].nunique() if site_col else 1
    card("Hours analyzed", f"{len(data):,}", f"{n_sites} site{'s' if n_sites != 1 else ''}")
with b:
    card("Alert hours", f"{alerts}", f"risk ≥ {threshold:.0%}", RED if alerts else GREEN)
with c:
    card("Incidents", f"{len(inc)}", "grouped alert windows", RED if len(inc) else GREEN)
with d:
    card("Peak risk", f"{data['Outage risk'].max():.0%}", f"{data.loc[data['Outage risk'].idxmax(), 'FRAGMENT_DATE']:%d %b %H:00}")

st.write("")
t_over, t_inc, t_site, t_fc, t_how, t_data = st.tabs(
    ["📈 Overview", "🚨 Incidents", "🛰️ Sites", "🔮 Forecast", "🧠 How it works", "🗂️ Data & export"])

with t_over:
    hourly = data.set_index("FRAGMENT_DATE")
    grp = [pd.Grouper(freq="6h")] + ([site_col] if site_col else [])
    risk = hourly.groupby(grp)["Outage risk"].max().reset_index()
    fig = px.line(risk, x="FRAGMENT_DATE", y="Outage risk", color=site_col, color_discrete_sequence=SERIES)
    fig.add_hline(y=threshold, line_dash="dot", line_color=RED, annotation_text="alert threshold")
    chart(fig, title="Outage risk over time (6-hour peak per site)", height=380, yaxis_tickformat=".0%",
          xaxis_title=None, yaxis_title=None)

    by_hour = data.assign(Hour=data["FRAGMENT_DATE"].dt.hour, Day=data["FRAGMENT_DATE"].dt.day_name())
    pivot = by_hour.pivot_table(index="Day", columns="Hour", values="CONGESTION (%)", aggfunc="mean").reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale=["#101827", "#1E3A5F", BLUE, "#FDE68A"],
                    labels=dict(color="Congestion %"))
    chart(fig, title="When is the network busiest? (average congestion by weekday and hour)", height=320)

with t_inc:
    if inc.empty:
        st.success("No incidents at this sensitivity. Try lowering the threshold in the sidebar.", icon="✅")
    else:
        st.caption("Consecutive alert hours on the same site are grouped into one incident. "
                   "“Likely cause” names the KPIs furthest from that site's normal level at the peak hour.")
        st.dataframe(inc, width="stretch", hide_index=True, column_config={
            "Start": st.column_config.DatetimeColumn(format="ddd DD MMM, HH:00"),
            "End": st.column_config.DatetimeColumn(format="ddd DD MMM, HH:00"),
            "Peak risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        tl = inc.assign(Finish=inc["End"] + pd.Timedelta(hours=1))
        fig = px.timeline(tl, x_start="Start", x_end="Finish", y="Site", color="Peak risk",
                          color_continuous_scale=[[0, AMBER], [1, RED]], range_color=[threshold, 1])
        chart(fig, title="Incident timeline (darker red = higher peak risk)", height=140 + 50 * tl["Site"].nunique(),
              yaxis_title=None, coloraxis_showscale=False)

with t_site:
    site = st.selectbox("Site", health["Site"].tolist()) if site_col else None
    sd = data[data[site_col] == site] if site_col else data
    kpi = st.selectbox("KPI", FEATURES, format_func=lambda f: f"{FRIENDLY[f].capitalize()}  ({f})")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sd["FRAGMENT_DATE"], y=sd[kpi], name=FRIENDLY[kpi], line=dict(color=BLUE, width=1.6)))
    flagged = sd[sd["Alert"]]
    fig.add_trace(go.Scatter(x=flagged["FRAGMENT_DATE"], y=flagged[kpi], mode="markers", name="Outage alert",
                             marker=dict(color=RED, size=9, symbol="x")))
    chart(fig, title=f"{FRIENDLY[kpi].capitalize()} · {site or 'all data'}", height=380)

    corr = sd[FEATURES].corr().rename(index=FRIENDLY, columns=FRIENDLY)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=[RED, "#101827", BLUE], zmin=-1, zmax=1)
    chart(fig, title="How the KPIs move together", height=460)

with t_fc:
    fsite = st.selectbox("Site to forecast", health["Site"].tolist(), key="fsite") if site_col else None
    fd = data[data[site_col] == fsite] if site_col else data
    series = fd[["FRAGMENT_DATE", "CONGESTION (%)"]].rename(columns={"FRAGMENT_DATE": "ds", "CONGESTION (%)": "y"})
    if len(series) < 48:
        st.warning("At least 48 hours of data are needed to forecast.")
    else:
        fc = forecast(series, horizon)
        future = fc[fc["ds"] > series["ds"].max()]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series["ds"], y=series["y"], name="Observed", line=dict(color=MUTED, width=1)))
        fig.add_trace(go.Scatter(x=future["ds"], y=future["yhat_upper"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=future["ds"], y=future["yhat_lower"], fill="tonexty", fillcolor="#38BDF833",
                                 line=dict(width=0), name="Likely range"))
        fig.add_trace(go.Scatter(x=future["ds"], y=future["yhat"], name="Forecast", line=dict(color=BLUE, width=2.5)))
        chart(fig, title=f"Congestion forecast · next {horizon} days", height=420, yaxis_title="%")
        peak = future.loc[future["yhat"].idxmax()]
        st.info(f"Expected peak: **{peak['yhat']:.1f}% congestion** around **{peak['ds']:%a %d %b, %H:00}**. "
                "Plan capacity or maintenance outside that window.", icon="🔮")

with t_how:
    l, r = st.columns([3, 2])
    with l:
        st.markdown("""
**1. Read.** Your Excel export is parsed; dates are read from `FRAGMENT_DATE` and zero readings are treated as missing.

**2. Score.** A Random Forest classifier (scikit-learn, with a fitted imputer for gaps) gives every hour an
outage risk from 0 to 100% based on six KPIs.

**3. Group.** Alert hours that follow each other on the same site become one incident. The likely cause is the
KPIs that were furthest from that site's normal level at the incident's peak.

**4. Score sites.** Health starts at 100, loses 10 points per alert hour per week (up to 70) and up to 30 points
for the highest risk seen in the last 7 days. 85+ is *Healthy*, 60–84 *Watch*, below 60 *At risk*.

**5. Forecast.** Prophet learns daily and weekly patterns in congestion and projects them forward, with a likely range.
""")
        st.markdown("**Required columns:** `FRAGMENT_DATE` (e.g. `01-Jan-25 13`), " +
                    ", ".join(f"`{f}`" for f in FEATURES) +
                    ". Optional site column: `SITE`, `SITE_ID`, `CELL_CODE` or `CELL_NAME`.")
    with r:
        imp = core.importance(models())
        fig = px.bar(imp, x="Influence", y="KPI", orientation="h", color_discrete_sequence=[BLUE])
        chart(fig, title="What the model pays attention to", height=330, xaxis_tickformat=".0%", yaxis_title=None)
        st.caption("Feature importance of the trained model. It relies mostly on drop rate and congestion.")
    st.warning("**Limitations.** The model was trained on one operator's data, which isn't public, so its accuracy "
               "can't be reproduced here. Treat risk scores as an early-warning signal, not a diagnosis.", icon="⚖️")

with t_data:
    cols = ["FRAGMENT_DATE"] + ([site_col] if site_col else []) + FEATURES + ["Outage risk", "Alert"]
    only = st.toggle("Show only alert hours")
    view = data[data["Alert"]] if only else data
    st.dataframe(view[cols], width="stretch", hide_index=True, column_config={
        "Outage risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    x, y = st.columns(2)
    with x:
        st.download_button("⬇️ Scored data (CSV)", view[cols].to_csv(index=False), "netpulse_scored.csv",
                           "text/csv", width="stretch")
    with y:
        st.download_button("📄 Network report (HTML)", report_html(health, inc, threshold, period, uploaded is None),
                           "netpulse_report.html", "text/html", width="stretch", type="primary")
