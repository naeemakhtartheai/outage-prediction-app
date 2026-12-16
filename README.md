# Network Outage Prediction & Forecasting

A Streamlit app for telecom engineers: upload hourly cell-site KPI data and get **outage predictions**, **KPI trends**, a **correlation heatmap**, and a **90-day congestion forecast**, filtered per site.

## How it works

```mermaid
flowchart LR
    X[Excel KPI export] --> P[Parse dates<br/>time features]
    P --> S{Site filter}
    S --> I[Imputer] --> RF[Random Forest<br/>outage classifier]
    S --> T[Trends + heatmap]
    S --> PR[Prophet<br/>congestion forecast]
    RF --> UI[Streamlit dashboard]
    T --> UI
    PR --> UI
```

- **Outage prediction:** a scikit-learn Random Forest classifier (with a fitted imputer for missing values) flags hours as potential outages from six KPIs.
- **Trends:** hourly, daily, weekly, or monthly averages of any KPI.
- **Correlation heatmap:** how the KPIs move together for the selected site.
- **Forecast:** Prophet projects congestion % 90 days ahead with trend and seasonality components.

## Try it

```bash
git clone https://github.com/naeemakhtartheai/outage-prediction-app.git
cd outage-prediction-app
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then upload `sample_data/sample_kpis.xlsx`: **synthetic** data for three sites over 30 days, with a stressed period on SITE_B so some outages are flagged.

Python 3.9–3.11 recommended. The trained models in `models/` were saved with scikit-learn 1.4.2, which is pinned; other versions may fail to load them.

## Input format

| Column | Required | Notes |
|---|---|---|
| `FRAGMENT_DATE` | yes | Format `DD-Mon-YY HH`, e.g. `01-Jan-25 13` |
| `CONGESTION (%)` | yes | |
| `DL_AVG_THRPT_PER_USER-Mbps` | yes | |
| `ERAB_Drop rate` | yes | |
| `CELL_THRPT-Mbps` | yes | |
| `ERAB Success Rate` | yes | |
| `Average LTE Connected Users` | yes | |
| `SITE`, `SITE_ID`, `CELL_CODE` or `CELL_NAME` | optional | Enables per-site filtering |

## Tech

Streamlit · pandas · scikit-learn (Random Forest) · Prophet · Matplotlib · Seaborn

## Limitations

- The training data and notebook are not public (operator data), so the model's accuracy can't be reproduced here.
- Zero values are treated as missing, which can hide real zero readings.
- Column names follow one operator's export format.
- The forecast refits Prophet on every run, which is slow on large files.

## License

MIT
