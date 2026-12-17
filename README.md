# 📡 NetPulse: Network Outage Prediction & Forecasting

**Spot network outages before your customers do.** NetPulse reads hourly KPI exports from LTE cell sites, scores every hour for outage risk, tells you in plain words which sites need attention and why, and forecasts congestion ahead.

![NetPulse dashboard](docs/screenshot.png)

## What you get

- **Site health board.** Every site gets a 0–100 health score and a *Healthy / Watch / At risk* badge, readable at a glance by anyone.
- **"What needs attention".** Plain-language alerts such as *"SITE_B had a likely outage window on Sat 18 Jan, 21:00 lasting 4 h. Driven by high call/data drop rate and low connection success rate."*
- **Incidents.** Consecutive alert hours are grouped into incidents with a likely cause and a timeline.
- **Site deep-dive.** Any KPI over time with alert hours marked, plus a KPI correlation heatmap.
- **Forecast.** Prophet projects congestion up to 30 days ahead, with a likely range and the expected peak.
- **How it works.** The pipeline, the model's feature importance and its limitations, inside the app.
- **Export.** Scored data as CSV, and a shareable one-page HTML network report.
- **Adjustable alert sensitivity.** One slider trades more alerts for more certain ones.

![Incidents tab](docs/incidents.png)

## Try it in one step

Built-in **synthetic sample data** (3 sites, 30 days, with a stressed period on SITE_B) loads automatically, so the app works before you upload anything.

**Windows:** double-click `run.bat`. **macOS / Linux:** `./run.sh`.

Or by hand:

```bash
git clone https://github.com/naeemakhtartheai/outage-prediction-app.git
cd outage-prediction-app
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Use **Python 3.10, 3.11 or 3.12**. The trained models were saved with scikit-learn 1.4.2, which is pinned and has no wheels for Python 3.13.

## How it works

```mermaid
flowchart LR
    X[Excel KPI export] --> P[Parse dates<br/>clean zeros]
    P --> I[Imputer] --> RF[Random Forest<br/>outage risk per hour]
    RF --> G[Group alert hours<br/>into incidents]
    RF --> H[Site health score]
    G --> C[Likely cause:<br/>KPIs furthest from normal]
    P --> PR[Prophet<br/>congestion forecast]
    H --> UI[Dashboard + report]
    C --> UI
    PR --> UI
```

- **Outage risk:** a scikit-learn Random Forest classifier, with a fitted imputer for gaps, scores each hour from six KPIs. It relies mostly on drop rate (≈87% importance) and congestion (≈12%).
- **Likely cause:** at an incident's peak hour, the KPIs furthest from that site's normal level, in the direction that hurts (for example, *high* drop rate or *low* success rate).
- **Health score:** starts at 100, loses 10 points per alert hour per week (up to 70) and up to 30 points for the highest risk in the last 7 days. 85+ is Healthy, 60–84 Watch, below 60 At risk.
- **Forecast:** Prophet with daily and weekly seasonality, clipped to 0–100%.

## Input format

| Column | Required | Notes |
|---|---|---|
| `FRAGMENT_DATE` | yes | `DD-Mon-YY HH`, e.g. `01-Jan-25 13`; other standard date formats also work |
| `CONGESTION (%)` | yes | |
| `DL_AVG_THRPT_PER_USER-Mbps` | yes | |
| `ERAB_Drop rate` | yes | |
| `CELL_THRPT-Mbps` | yes | |
| `ERAB Success Rate` | yes | |
| `Average LTE Connected Users` | yes | |
| `SITE`, `SITE_ID`, `CELL_CODE` or `CELL_NAME` | optional | Enables per-site health, incidents and forecasts |

Files with missing columns or that aren't Excel get a clear message instead of a crash.

## Project layout

```
app.py            Streamlit UI
core.py           loading, scoring, incidents, health score (no UI, unit-tested)
models/           trained Random Forest + imputer (scikit-learn 1.4.2)
sample_data/      synthetic sample KPIs
tests/            pytest suite, including a headless run of the whole app
```

Run the tests with `pip install pytest && pytest -q`.

## Tech

Streamlit · pandas · scikit-learn (Random Forest) · Prophet · Plotly

## Limitations

- The training data and notebook are not public (operator data), so the model's accuracy can't be reproduced here. Treat risk scores as an early-warning signal, not a diagnosis.
- Zero readings are treated as missing, which can hide real zero values.
- Column names follow one operator's export format.
- The health score and likely-cause rules are simple, transparent heuristics, not learned models.
- Prophet refits on each site/horizon change (results are cached), which takes a few seconds on large files.

## License

MIT
