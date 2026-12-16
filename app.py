import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
import joblib

# --- Title & File Upload ---
st.title("📡 Outage Prediction & Forecasting App")
st.write("Upload your KPI Excel file to predict and forecast outages. Site-level filtering is now supported!")

uploaded_file = st.file_uploader("📂 Upload Excel File", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    # Show columns for debug
    st.write("📋 Columns detected:", df.columns.tolist())

    # Parse date
    df['FRAGMENT_DATE'] = pd.to_datetime(df['FRAGMENT_DATE'], errors='coerce', format='%d-%b-%y %H')

    # Add time features
    df['DATE'] = df['FRAGMENT_DATE'].dt.date
    df['HOUR'] = df['FRAGMENT_DATE'].dt.hour
    df['DAY'] = df['FRAGMENT_DATE'].dt.day_name()
    df['WEEK'] = df['FRAGMENT_DATE'].dt.to_period('W').astype(str)
    df['MONTH'] = df['FRAGMENT_DATE'].dt.month_name()

    # Replace missing values
    df.replace(0, np.nan, inplace=True)
    df['CONGESTION (%)'] = df['CONGESTION (%)'].fillna(0)
    df['ERAB_Drop rate'] = df['ERAB_Drop rate'].fillna(0)

    # Detect site column
    site_col = None
    for col in ['SITE', 'SITE_ID', 'CELL_CODE', 'CELL_NAME']:
        if col in df.columns:
            site_col = col
            break

    # Site-specific filtering
    if site_col:
        site_selected = st.selectbox(f"🏷️ Select Site ({site_col}) to Analyze", df[site_col].unique())
        df = df[df[site_col] == site_selected]
        st.success(f"🔍 Analyzing data for site: `{site_selected}`")
    else:
        st.warning("⚠️ No site/cell column detected. Site-specific filtering will be disabled.")

    # Load model and imputer
    model = joblib.load('models/outage_predictor.pkl')
    imputer = joblib.load('models/imputer.pkl')

    # Feature columns for model
    features = ['CONGESTION (%)', 'DL_AVG_THRPT_PER_USER-Mbps', 'ERAB_Drop rate',
                'CELL_THRPT-Mbps', 'ERAB Success Rate', 'Average LTE Connected Users']

    # Prediction
    X_imputed = imputer.transform(df[features])
    df['Potential_Outage'] = model.predict(X_imputed)

    # Show sample predictions
    st.subheader("📊 Sample Data with Predictions")
    st.dataframe(df[['FRAGMENT_DATE'] + ([site_col] if site_col else []) + features + ['Potential_Outage']].head(20))

    # KPI Trend Plot
    st.subheader("📈 KPI Trend Over Time")
    kpi = st.selectbox("Select KPI to Plot", features)
    granularity = st.selectbox("View Trend by", ["Hourly", "Daily", "Weekly", "Monthly"])

    if granularity == "Hourly":
        group_col = "HOUR"
    elif granularity == "Daily":
        group_col = "DATE"
    elif granularity == "Weekly":
        group_col = "WEEK"
    else:
        group_col = "MONTH"

    fig, ax = plt.subplots()
    df.groupby(group_col)[kpi].mean().plot(kind='line', marker='o', ax=ax)
    ax.set_title(f"{granularity} Trend of {kpi}")
    ax.set_xlabel(group_col)
    ax.set_ylabel(kpi)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("📉 Correlation Heatmap (Filtered Site Data)")
    fig, ax = plt.subplots()
    sns.heatmap(df[features].corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

    # Forecasting Congestion
    st.subheader("🔮 Forecasting Congestion (%)")
    df_prophet = df[['FRAGMENT_DATE', 'CONGESTION (%)']].dropna().rename(columns={'FRAGMENT_DATE': 'ds', 'CONGESTION (%)': 'y'})

    if not df_prophet.empty:
        m = Prophet()
        m.fit(df_prophet)

        future = m.make_future_dataframe(periods=90)
        forecast = m.predict(future)

        st.write("### Forecast Plot")
        st.pyplot(m.plot(forecast))

        st.write("### Forecast Components")
        st.pyplot(m.plot_components(forecast))
    else:
        st.error("Not enough data available for forecasting.")

    st.success("✅ Outage Prediction & Forecast Completed!")

else:
    st.info("📂 Please upload an Excel file with network KPI data.")
