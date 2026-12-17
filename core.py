"""Data loading, scoring and plain-language explanations. No Streamlit here, so it can be tested."""
import io
import os

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ['CONGESTION (%)', 'DL_AVG_THRPT_PER_USER-Mbps', 'ERAB_Drop rate',
            'CELL_THRPT-Mbps', 'ERAB Success Rate', 'Average LTE Connected Users']
FRIENDLY = {
    'CONGESTION (%)': "congestion",
    'DL_AVG_THRPT_PER_USER-Mbps': "download speed per user",
    'ERAB_Drop rate': "call/data drop rate",
    'CELL_THRPT-Mbps': "cell throughput",
    'ERAB Success Rate': "connection success rate",
    'Average LTE Connected Users': "connected users",
}
# Direction in which a KPI gets worse: +1 = higher is worse, -1 = lower is worse.
WORSE = {'CONGESTION (%)': 1, 'DL_AVG_THRPT_PER_USER-Mbps': -1, 'ERAB_Drop rate': 1,
         'CELL_THRPT-Mbps': -1, 'ERAB Success Rate': -1, 'Average LTE Connected Users': 1}
SITE_COLUMNS = ['SITE', 'SITE_ID', 'CELL_CODE', 'CELL_NAME']
SAMPLE = os.path.join(HERE, "sample_data", "sample_kpis.xlsx")


def load_models():
    return (joblib.load(os.path.join(HERE, "models", "outage_predictor.pkl")),
            joblib.load(os.path.join(HERE, "models", "imputer.pkl")))


def load_data(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_excel(io.BytesIO(raw))
    except Exception as e:
        raise ValueError("This doesn't look like a valid Excel (.xlsx) file.") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ["FRAGMENT_DATE"] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError("This file is missing required columns: " + ", ".join(missing))
    dates = pd.to_datetime(df["FRAGMENT_DATE"], errors="coerce", format="%d-%b-%y %H")
    if dates.isna().all():  # fall back to any date format pandas understands
        dates = pd.to_datetime(df["FRAGMENT_DATE"], errors="coerce")
    df["FRAGMENT_DATE"] = dates
    df = df.dropna(subset=["FRAGMENT_DATE"]).sort_values("FRAGMENT_DATE").reset_index(drop=True)
    if df.empty:
        raise ValueError("No rows with a readable FRAGMENT_DATE (expected e.g. 01-Jan-25 13).")
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[FEATURES] = df[FEATURES].replace(0, np.nan)
    df["CONGESTION (%)"] = df["CONGESTION (%)"].fillna(0)
    df["ERAB_Drop rate"] = df["ERAB_Drop rate"].fillna(0)
    return df


def site_column(df):
    return next((c for c in SITE_COLUMNS if c in df.columns), None)


def score(df: pd.DataFrame, models=None) -> pd.DataFrame:
    model, imputer = models or load_models()
    X = imputer.transform(df[FEATURES])
    out = df.copy()
    out["Outage risk"] = model.predict_proba(X)[:, 1]
    return out


def importance(models=None) -> pd.DataFrame:
    model, _ = models or load_models()
    return (pd.DataFrame({"KPI": [FRIENDLY[f].capitalize() for f in FEATURES],
                          "Influence": model.feature_importances_})
            .sort_values("Influence"))


def reasons(row: pd.Series, baseline: pd.DataFrame, top: int = 2) -> str:
    """Name the KPIs that are furthest from normal, in the direction that hurts."""
    z = {}
    for f in FEATURES:
        mu, sd = baseline[f].mean(), baseline[f].std()
        if pd.notna(row[f]) and sd and sd > 0:
            z[f] = WORSE[f] * (row[f] - mu) / sd
    bad = sorted((k for k in z if z[k] > 1), key=z.get, reverse=True)[:top]
    if not bad:
        return "a combination of small changes"
    return " and ".join(f"{'high' if WORSE[f] > 0 else 'low'} {FRIENDLY[f]}" for f in bad)


def incidents(data: pd.DataFrame, threshold: float, site_col=None, gap_hours: int = 2) -> pd.DataFrame:
    """Group consecutive alert hours per site into incidents, worst first."""
    rows = []
    groups = data.groupby(site_col) if site_col else [("All data", data)]
    for site, g in groups:
        g = g.sort_values("FRAGMENT_DATE")
        alert = g[g["Outage risk"] >= threshold]
        if alert.empty:
            continue
        new = alert["FRAGMENT_DATE"].diff() > pd.Timedelta(hours=gap_hours)
        for _, inc in alert.groupby(new.cumsum()):
            peak = inc.loc[inc["Outage risk"].idxmax()]
            rows.append({"Site": site, "Start": inc["FRAGMENT_DATE"].min(), "End": inc["FRAGMENT_DATE"].max(),
                         "Hours": len(inc), "Peak risk": float(inc["Outage risk"].max()),
                         "Likely cause": reasons(peak, g)})
    cols = ["Site", "Start", "End", "Hours", "Peak risk", "Likely cause"]
    return pd.DataFrame(rows, columns=cols).sort_values(["Peak risk", "Hours"], ascending=False).reset_index(drop=True)


def health(data: pd.DataFrame, threshold: float, site_col=None) -> pd.DataFrame:
    """One row per site with a 0-100 health score.

    Starts at 100, loses 10 points per alert hour per week (up to 70) and up to 30 points
    for the highest risk seen in the most recent 7 days.
    """
    groups = data.groupby(site_col) if site_col else [("All data", data)]
    rows = []
    for site, g in groups:
        alert_hours = int((g["Outage risk"] >= threshold).sum())
        weeks = max((g["FRAGMENT_DATE"].max() - g["FRAGMENT_DATE"].min()) / pd.Timedelta(days=7), 1)
        recent = g[g["FRAGMENT_DATE"] > g["FRAGMENT_DATE"].max() - pd.Timedelta(days=7)]
        h = 100 - min(70, 10 * alert_hours / weeks) - 30 * float(recent["Outage risk"].max())
        rows.append({"Site": site, "Health": int(max(0, min(100, round(h)))), "Alert hours": alert_hours,
                     "Avg congestion %": round(float(g["CONGESTION (%)"].mean()), 1),
                     "Avg drop rate": round(float(g["ERAB_Drop rate"].mean()), 3)})
    return pd.DataFrame(rows).sort_values("Health").reset_index(drop=True)


def status(h: int) -> tuple:
    if h >= 85:
        return "Healthy", "#34D399"
    if h >= 60:
        return "Watch", "#FBBF24"
    return "At risk", "#F87171"
