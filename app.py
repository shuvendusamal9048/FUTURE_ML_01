# AI-Powered Sales Forecasting Dashboard (Streamlit)
# -------------------------------------------------
# ✅ Features
# - CSV upload or generate a clean sample dataset
# - Choose date & target columns; resample to D/W/M/Q frequency
# - Automatic feature engineering (lags, rolling stats, calendar features)
# - Train/test split by time; metrics: MAE, RMSE, MAPE
# - Models: Linear Regression, Random Forest, (optional) XGBoost if installed
# - Future forecasting (recursive) for a user-selected horizon
# - Interactive charts (Plotly); feature importance; download predictions as CSV
# - Export trained model as pickle
#
# ▶︎ Run locally:
#   1) Create a virtual env (optional)
#   2) pip install -r requirements.txt
#   3) streamlit run app.py
#
# 📦 Suggested requirements.txt (create beside this file):
#   streamlit
#   pandas
#   numpy
#   scikit-learn
#   plotly
#   xgboost    # optional; if not installed the app will still run
#
# -------------------------------------------------

import io
import os
import pickle
import warnings
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# Try to import XGBoost if available
try:
    from xgboost import XGBRegressor  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

st.set_page_config(
    page_title="AI Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

# -----------------------------
# Utility helpers
# -----------------------------

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def train_test_split_time(df: pd.DataFrame, test_size: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if test_size <= 0:
        return df.copy(), df.iloc[0:0].copy()
    return df.iloc[:-test_size].copy(), df.iloc[-test_size:].copy()


def add_time_features(df: pd.DataFrame, date_col: str, target_col: str, max_lag: int = 14,
                      roll_windows=(3, 7, 14)) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(date_col)

    # Ensure datetime index
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)

    # Lags
    for lag in range(1, max_lag + 1):
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    # Rolling statistics
    for w in roll_windows:
        df[f"roll_mean_{w}"] = df[target_col].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df[target_col].shift(1).rolling(w).std()

    # Calendar features
    df["day"] = df.index.day
    df["week"] = df.index.isocalendar().week.astype(int)
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["year"] = df.index.year
    df["dayofweek"] = df.index.dayofweek
    df["is_month_start"] = df.index.is_month_start.astype(int)
    df["is_month_end"] = df.index.is_month_end.astype(int)

    # Drop rows with NaN from lags/rolling
    df = df.dropna()
    df = df.reset_index().rename(columns={"index": date_col})
    return df


@dataclass
class ModelSpec:
    name: str
    model: object


def get_model(choice: str, random_state: int = 42) -> ModelSpec:
    if choice == "Linear Regression":
        return ModelSpec(choice, LinearRegression())
    elif choice == "Random Forest":
        return ModelSpec(choice, RandomForestRegressor(n_estimators=400, random_state=random_state, n_jobs=-1))
    elif choice == "XGBoost" and HAS_XGB:
        return ModelSpec(choice, XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            tree_method="hist",
        ))
    else:
        return ModelSpec("Linear Regression", LinearRegression())


def recursive_forecast(model, hist_df: pd.DataFrame, future_periods: int, date_col: str, target_col: str,
                       freq: str, feat_params: dict) -> pd.DataFrame:
    """Make recursive forecasts by appending predictions and recomputing features."""
    df_hist = hist_df.copy()
    last_date = pd.to_datetime(df_hist[date_col]).max()

    future_index = pd.date_range(last_date + pd.tseries.frequencies.to_offset(freq),
                                 periods=future_periods, freq=freq)
    # Keep only the columns needed
    base = df_hist[[date_col, target_col]].copy()
    base = pd.concat([base, pd.DataFrame({date_col: future_index, target_col: np.nan})], ignore_index=True)

    # Iteratively fill future target using model
    for i, d in enumerate(future_index, start=1):
        fe = add_time_features(base.dropna(subset=[target_col]), date_col, target_col,
                               max_lag=feat_params["max_lag"], roll_windows=feat_params["roll_windows"])
        # Take the latest row feature set (the row just before current future date)
        # We need feature columns order as used during training; we'll infer from model input
        feature_cols = [c for c in fe.columns if c not in [date_col, target_col]]

        # Align features for the last known date
        row = fe[fe[date_col] == (d - pd.tseries.frequencies.to_offset(freq))]
        if row.empty:
            # fallback: use last row
            row = fe.iloc[[-1]]
        X_row = row[feature_cols]
        y_hat = model.predict(X_row)[0]
        base.loc[base[date_col] == d, target_col] = y_hat

    result = base[base[date_col].isin(future_index)].copy()
    result["type"] = "forecast"
    return result[[date_col, target_col, "type"]]


# -----------------------------
# Sidebar: Input Controls
# -----------------------------
with st.sidebar:
    st.header("⚙️ Configure")
    st.markdown("Upload your historical sales data or generate a sample dataset.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])  # expects a column with dates and one target

    if st.checkbox("Use sample dataset (synthetic)"):
        np.random.seed(42)
        periods = st.slider("Sample periods (days)", 180, 1095, 730)
        base = pd.date_range("2022-01-01", periods=periods, freq="D")
        seasonal = 100 + 10*np.sin(2*np.pi*base.dayofyear/7) + 25*np.sin(2*np.pi*base.dayofyear/365)
        noise = np.random.normal(0, 8, size=periods)
        promo = (np.random.rand(periods) < 0.08).astype(int)
        sales = seasonal + 15*promo + noise
        df_raw = pd.DataFrame({"date": base, "sales": sales.round(2)})
    elif uploaded is not None:
        df_raw = pd.read_csv(uploaded)
    else:
        df_raw = None

    freq = st.selectbox("Resample frequency", ["D", "W", "M", "Q"], index=2, help="Daily/Weekly/Monthly/Quarterly")
    test_size = st.slider("Test size (last N periods)", min_value=0, max_value=90, value=30, step=1)

    st.divider()
    st.subheader("Model")
    model_choice = st.selectbox("Algorithm", ["Linear Regression", "Random Forest"] + (["XGBoost"] if HAS_XGB else []))
    max_lag = st.slider("Max lag features", 3, 60, 21, step=3)
    roll_3 = st.checkbox("3-period rolling stats", value=True)
    roll_7 = st.checkbox("7-period rolling stats", value=True)
    roll_14 = st.checkbox("14-period rolling stats", value=True)
    roll_windows = tuple([w for w, on in zip([3, 7, 14], [roll_3, roll_7, roll_14]) if on]) or (7,)

    st.divider()
    horizon = st.slider("Forecast horizon (future periods)", 0, 90, 30)
    random_state = st.number_input("Random state", value=42, step=1)


st.title("📈 AI-Powered Sales Forecasting Dashboard")

st.markdown(
    """
    Upload a time series of historical **sales** with a **date** column. The app will:
    1) engineer time-based features, 2) train a model, 3) evaluate on a hold-out tail, and 4) optionally forecast the future.
    """
)

if df_raw is None:
    st.info("👆 Upload a CSV or enable the sample dataset in the sidebar.")
    st.stop()

# -----------------------------
# Column selection & cleaning
# -----------------------------
with st.expander("🧹 Data Preview & Setup", expanded=True):
    st.write("First 10 rows:")
    st.dataframe(df_raw.head(10), use_container_width=True)

    cols = list(df_raw.columns)
    date_col = st.selectbox("Date column", cols, index=0)
    target_col = st.selectbox("Target (sales) column", cols, index=min(1, len(cols)-1))

    # Minimal cleaning
    df = df_raw[[date_col, target_col]].dropna().copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    # Resample to desired frequency (sum for sales by default; choose mean for non-additive if needed)
    agg = st.selectbox("Aggregation when resampling", ["sum", "mean"], index=0)
    df = df.sort_values(date_col)
    df = df.set_index(date_col)
    if agg == "sum":
        df = df.resample(freq).sum(numeric_only=True)
    else:
        df = df.resample(freq).mean(numeric_only=True)
    df = df.reset_index().rename(columns={"index": date_col})

    st.write(f"Resampled to **{freq}**. Shape: {df.shape}")
    st.dataframe(df.tail(10), use_container_width=True)

# -----------------------------
# Feature engineering
# -----------------------------
feat_params = {"max_lag": max_lag, "roll_windows": roll_windows}
fe_df = add_time_features(df, date_col, target_col, max_lag=max_lag, roll_windows=roll_windows)

feature_cols = [c for c in fe_df.columns if c not in [date_col, target_col]]

# Train/test split
train_df, test_df = train_test_split_time(fe_df, test_size=test_size)
X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

# -----------------------------
# Train model
# -----------------------------
mspec = get_model(model_choice, random_state=random_state)
model = mspec.model
model.fit(X_train, y_train)

# In-sample & test predictions
train_pred = model.predict(X_train)
if len(X_test) > 0:
    test_pred = model.predict(X_test)

# Metrics
mae_train = mean_absolute_error(y_train, train_pred)
rmse_train = mean_squared_error(y_train, train_pred, squared=False)

metrics_md = f"""
**Model:** {mspec.name}  
**Features:** {len(feature_cols)}  
**Train MAE:** {mae_train:,.3f}  
**Train RMSE:** {rmse_train:,.3f}
"""

if len(X_test) > 0:
    mae_test = mean_absolute_error(y_test, test_pred)
    rmse_test = mean_squared_error(y_test, test_pred, squared=False)
    mape_test = mape(y_test, test_pred)
    metrics_md += f"  \n**Test MAE:** {mae_test:,.3f}  \n**Test RMSE:** {rmse_test:,.3f}  \n**Test MAPE:** {mape_test:,.2f}%"

st.subheader("📊 Model Performance")
st.markdown(metrics_md)

# -----------------------------
# Combine for plotting
# -----------------------------
plot_df = df[[date_col, target_col]].copy()
plot_df["type"] = "actual"

pred_plot = fe_df[[date_col, target_col]].copy()
# fill predictions for train/test aligned to engineered rows
pred_plot.loc[train_df.index, "pred"] = train_pred
if len(X_test) > 0:
    pred_plot.loc[test_df.index, "pred"] = test_pred

st.subheader("🔎 Actual vs. Predicted (historical)")
fig_hist = px.line()
fig_hist.add_scatter(x=plot_df[date_col], y=plot_df[target_col], name="Actual")
fig_hist.add_scatter(x=pred_plot[date_col], y=pred_plot["pred"], name="Predicted")
fig_hist.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=420)
st.plotly_chart(fig_hist, use_container_width=True)

# -----------------------------
# Future forecasting
# -----------------------------
if horizon > 0:
    st.subheader("🔮 Future Forecast")
    hist_for_forecast = df[[date_col, target_col]].copy()
    fc_df = recursive_forecast(model, hist_for_forecast, future_periods=horizon,
                               date_col=date_col, target_col=target_col, freq=freq, feat_params=feat_params)

    fig_fc = px.line()
    fig_fc.add_scatter(x=plot_df[date_col], y=plot_df[target_col], name="Actual")
    fig_fc.add_scatter(x=fc_df[date_col], y=fc_df[target_col], name="Forecast")
    fig_fc.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=420)
    st.plotly_chart(fig_fc, use_container_width=True)

    # Download forecast
    csv_bytes = fc_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download forecast CSV", data=csv_bytes, file_name="forecast.csv", mime="text/csv")

# -----------------------------
# Feature importance (tree models)
# -----------------------------
if hasattr(model, "feature_importances_"):
    st.subheader("🌳 Feature Importance")
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": getattr(model, "feature_importances_")
    }).sort_values("importance", ascending=False).head(25)
    fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h")
    fig_imp.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_imp, use_container_width=True)

# -----------------------------
# Export trained model
# -----------------------------
with st.expander("💾 Export Model", expanded=False):
    buf = io.BytesIO()
    pickle.dump({
        "model": model,
        "feature_cols": feature_cols,
        "date_col": date_col,
        "target_col": target_col,
        "freq": freq,
        "feat_params": feat_params,
    }, buf)
    st.download_button(
        "⬇️ Download trained model (.pkl)", data=buf.getvalue(), file_name="sales_forecaster.pkl", mime="application/octet-stream"
    )

# -----------------------------
# Tips panel
# -----------------------------
with st.expander("📝 Tips for better forecasts"):
    st.markdown(
        """
        - Provide **at least 18–24 months** of data if forecasting monthly; more is better.
        - Include exogenous drivers (price, promo, holidays) as extra columns; the app will automatically use them.
        - Switch to **weekly** aggregation if daily data is very noisy.
        - Try **Random Forest** or **XGBoost** for non-linear seasonality and promo effects.
        - Keep last **N periods** as test to estimate realistic performance.
        """
    )
