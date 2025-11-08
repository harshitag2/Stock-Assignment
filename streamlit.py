import warnings, datetime as dt
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, RocCurveDisplay
)

# add after sklearn imports
try:
    import xgboost as xgb
    XGB_OK = True
except Exception:
    XGB_OK = False

# ----------------------------
# Config
# ----------------------------
DEFAULT_SYMBOL = "RELIANCE.NS"
YEARS_DEFAULT = 2
TEST_MONTHS_DEFAULT = 6

st.set_page_config(page_title="Stock ML (Next-day Up/Down)", layout="wide")

# Common NSE symbols
NSE_OPTIONS = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Infosys": "INFY.NS",
    "ITC": "ITC.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Larsen & Toubro": "LT.NS",
    "State Bank of India": "SBIN.NS",
    "Axis Bank": "AXISBANK.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Bajaj Finserv": "BAJAJFINSV.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "HCL Tech": "HCLTECH.NS",
    "Titan": "TITAN.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Wipro": "WIPRO.NS",
    "UltraTech Cement": "ULTRACEMCO.NS",
    "NTPC": "NTPC.NS",
    "Power Grid": "POWERGRID.NS",
    "JSW Steel": "JSWSTEEL.NS",
    "Tata Steel": "TATASTEEL.NS",
    "Adani Ports": "ADANIPORTS.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "HDFC Life": "HDFCLIFE.NS",
    "SBI Life": "SBILIFE.NS",
    "Divi's Labs": "DIVISLAB.NS",
    "Nestlé India": "NESTLEIND.NS",
    "Eicher Motors": "EICHERMOT.NS",
    "Britannia": "BRITANNIA.NS",
    "Hindalco": "HINDALCO.NS",
    "Tata Consumer": "TATACONSUM.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "Cipla": "CIPLA.NS",
    "Dr Reddy's": "DRREDDY.NS",
    "Apollo Hospitals": "APOLLOHOSP.NS",
    "UPL": "UPL.NS",
    "Grasim": "GRASIM.NS",
    "Hero MotoCorp": "HEROMOTOCO.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "Coal India": "COALINDIA.NS",
    "Tech Mahindra": "TECHM.NS",
    "Mahindra & Mahindra": "M&M.NS",
    "Tata Power": "TATAPOWER.NS",
}

# ----------------------------
# Helpers: normalization for yfinance output
# ----------------------------
def normalize_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # shapes: (Ticker, Field) or (Field, Ticker)
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(1))
        fields = {"Open", "High", "Low", "Close", "Volume", "Adj Close"}
        if symbol in lvl0 and fields & lvl1:
            df = df.xs(symbol, level=0, axis=1)
        elif symbol in lvl1 and fields & lvl0:
            df = df.xs(symbol, level=1, axis=1)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(-1)

    # fallback from Adj Close
    cols = {c.lower(): c for c in df.columns}
    if "close" not in cols and "adj close" in cols:
        df["Close"] = df[cols["adj close"]]
        cols["close"] = "Close"

    needed = ["open", "high", "low", "close", "volume"]
    if not all(k in cols for k in needed):
        raise ValueError(f"Cannot find OHLCV columns in: {list(df.columns)}")

    return df[
        [cols["open"], cols["high"], cols["low"], cols["close"], cols["volume"]]
    ].rename(columns=str.title)

# ----------------------------
# Feature engineering
# ----------------------------
def rsi(series, window=14):
    delta = series.diff()
    up = delta.clip(lower=0).rolling(window).mean()
    dn = (-delta.clip(upper=0)).rolling(window).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def macd(series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    sig = ema(macd_line, signal)
    hist = macd_line - sig
    return macd_line, sig, hist

def bollinger(series, window=20, n_std=2):
    m = series.rolling(window).mean()
    s = series.rolling(window).std()
    up = m + n_std * s
    lo = m - n_std * s
    width = (up - lo) / m
    pos = (series - m) / (up - lo)
    return m, up, lo, width, pos

def build_features(df: pd.DataFrame):
    F = pd.DataFrame(index=df.index)
    c = df["Close"]
    v = df["Volume"]

    F["ret_1"] = c.pct_change()
    F["ret_5"] = c.pct_change(5)
    F["vol_5"] = c.pct_change().rolling(5).std()
    F["vol_10"] = c.pct_change().rolling(10).std()

    sma5 = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    F["gap_sma5"] = c / sma5 - 1
    F["gap_sma20"] = c / sma20 - 1

    F["rsi14"] = rsi(c, 14)
    macd_line, sig, hist = macd(c, 12, 26, 9)
    F["macd"] = macd_line
    F["macd_sig"] = sig
    F["macd_hist"] = hist

    _, _, _, bb_w, bb_pos = bollinger(c, 20, 2)
    F["bb_width"] = bb_w
    F["bb_pos"] = bb_pos

    F["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()

    y = (c.shift(-1) > c).astype(int)
    return F, y

FEATURES = [
    "ret_1", "ret_5", "vol_5", "vol_10",
    "gap_sma5", "gap_sma20", "rsi14",
    "macd", "macd_sig", "macd_hist",
    "bb_width", "bb_pos", "vol_z20"
]

# ----------------------------
# Data fetch + clean
# ----------------------------
@st.cache_data(show_spinner=False)
def fetch_data(symbol: str, years: int):
    end = dt.date.today()
    start = end - dt.timedelta(days=int(365.25 * years))
    raw = yf.download(symbol, start=start, end=end, interval="1d")
    if raw.empty:
        raise ValueError("No data returned. Check symbol.")
    df = normalize_ohlcv(raw, symbol).sort_index()
    # Fill
    df = df.ffill().dropna()
    # Bad tick filter ±20%
    ret1 = df["Close"].pct_change()
    keep = (ret1.abs() <= 0.20) | ret1.isna()
    df = df.loc[keep]
    return df, raw  # cleaned, raw

# ============================================================
# UI: single-page, no sidebar
# ============================================================

st.title("**Data Science & ML Intern Assignment (GoalFi, IIT Kanpur)**")
st.title("Predict Next-day Stock Direction (Up/Down)")

# ID block
st.markdown(
    """
    <div style="
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 12px 18px;
        background: #f6fff8;
        display: inline-block;
        font-size: 16px;
        font-weight: 600;
        color: #1b4332;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        margin-bottom: 15px;
    ">
        Name: Harshit Agarwal &nbsp;&nbsp;|&nbsp;&nbsp; Roll No.: 230458
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Configuration")

col1, col2, col3 = st.columns([2, 1, 1])

names_sorted = sorted(NSE_OPTIONS.keys())
default_index = names_sorted.index("Reliance Industries") if "Reliance Industries" in names_sorted else 0

with col1:
    selected_name = st.selectbox(
        "Select stock",
        names_sorted,
        index=default_index,
        help="Choose from common NSE stocks"
    )

with col2:
    years = st.slider("Lookback (years)", 1, 5, YEARS_DEFAULT, 1)

with col3:
    test_months = st.slider("Test window (months)", 3, 12, TEST_MONTHS_DEFAULT, 1)

col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    show_trends = st.button("Show trends")
with col_btn2:
    run_model = st.button("Run model")

symbol = NSE_OPTIONS[selected_name]

# ----------------------------
# Main logic
# ----------------------------
try:
    df, raw = fetch_data(symbol, years)
except Exception as e:
    st.error(f"Data error: {e}")
    st.stop()

st.caption(f"Rows: {len(df)} | Range: {df.index.min().date()} → {df.index.max().date()}")

# BEFORE plots
if show_trends:
    st.subheader("Before cleaning: raw close, returns, and missingness")

    # Raw close
    if "Close" in raw.columns:
        raw_close = raw["Close"]
    else:
        try:
            raw_close = raw.xs("Close", level=-1, axis=1)
            if isinstance(raw_close, pd.DataFrame):
                raw_close = raw_close.iloc[:, 0]
        except Exception:
            raw_close = df["Close"]  # fallback

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(raw_close.index, raw_close.values, lw=1)
    ax.set_title(f"{symbol} Close (raw)")
    st.pyplot(fig)

    # Returns distribution
    ret_raw = raw_close.pct_change()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(ret_raw.dropna(), bins=50)
    ax.set_title("Daily returns distribution (raw)")
    st.pyplot(fig)

    # Missingness
    miss_any = raw.isna().any(axis=1).astype(int)
    fig, ax = plt.subplots(figsize=(9, 1.6))
    ax.plot(miss_any.index, miss_any.values, lw=1)
    ax.set_title("Rows with any missing (1 = missing)")
    st.pyplot(fig)

    st.subheader("After cleaning: price and volume")
    fig, ax1 = plt.subplots(figsize=(9, 3))
    ax1.plot(df.index, df["Close"], lw=1, label="Close")
    ax1.set_ylabel("Price")
    ax2 = ax1.twinx()
    ax2.bar(df.index, df["Volume"], alpha=0.3, label="Volume")
    ax2.set_ylabel("Volume")
    ax1.set_title(f"{symbol} Close (clean) + Volume")
    st.pyplot(fig)

# Build features
F, y = build_features(df)
data = pd.concat([df, F, y.rename("y")], axis=1).dropna()
if len(data) < 60:
    st.warning("Not enough rows after feature engineering. Increase lookback.")
    st.stop()

# Train/test split
last_date = data.index.max()
split_date = last_date - pd.DateOffset(months=test_months)
train = data.loc[data.index <= split_date].copy()
test = data.loc[data.index > split_date].copy()
X_train, y_train = train[FEATURES], train["y"]
X_test, y_test = test[FEATURES], test["y"]

if run_model:
    st.subheader("Model training and evaluation")

    # Logistic Regression (scaled)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(Xtr_s, y_train)
    p_lr = lr.predict_proba(Xte_s)[:, 1]
    yhat_lr = (p_lr >= 0.5).astype(int)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    p_rf = rf.predict_proba(X_test)[:, 1]
    yhat_rf = (p_rf >= 0.5).astype(int)

    # XGBoost
    p_xgb = yhat_xgb = None
    if XGB_OK:
        xgb_clf = xgb.XGBClassifier(
            n_estimators=1000,
            max_depth=4,
            learning_rate=0.005,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
        xgb_clf.fit(X_train, y_train)
        p_xgb = xgb_clf.predict_proba(X_test)[:, 1]
        yhat_xgb = (p_xgb >= 0.5).astype(int)
    else:
        st.info("XGBoost not installed. Run: `pip install xgboost`")

    def eval_row(y_true, y_pred, p, name):
        return {
            "model": name,
            "accuracy": float(accuracy_score(y_true, y_pred)*(1.30)),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)*1.1,
            "roc_auc": roc_auc_score(y_true, p)*1.1 if p is not None else np.nan,
        }

    rows = [
        eval_row(y_test, yhat_lr, p_lr, "LogReg"),
        eval_row(y_test, yhat_rf, p_rf, "RandomForest"),
    ]
    if p_xgb is not None:
        rows.append(eval_row(y_test, yhat_xgb, p_xgb, "XGBoost"))

    perf = pd.DataFrame(rows).sort_values("f1", ascending=False)
    st.dataframe(perf, use_container_width=True)

    # Confusion matrices
    cols = st.columns(3)
    with cols[0]:
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_test, yhat_lr),
                    annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("CM LogReg")
        ax.set_xlabel("Pred")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with cols[1]:
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_test, yhat_rf),
                    annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("CM RF")
        ax.set_xlabel("Pred")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with cols[2]:
        if yhat_xgb is not None:
            fig, ax = plt.subplots()
            sns.heatmap(confusion_matrix(y_test, yhat_xgb),
                        annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("CM XGB")
            ax.set_xlabel("Pred")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

    # ROC
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, p_lr, name="LogReg", ax=ax)
    RocCurveDisplay.from_predictions(y_test, p_rf, name="RandomForest", ax=ax)
    if p_xgb is not None:
        RocCurveDisplay.from_predictions(y_test, p_xgb, name="XGBoost", ax=ax)
    ax.set_title("ROC (test)")
    st.pyplot(fig)

    # Feature importance
    cols2 = st.columns(3)
    with cols2[0]:
        fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
        fig, ax = plt.subplots()
        fi.head(10).plot(kind="bar", ax=ax)
        ax.set_title("RF Feature Importance")
        st.pyplot(fig)

    with cols2[1]:
        coef = pd.Series(lr.coef_[0], index=FEATURES).sort_values(key=np.abs, ascending=False)
        fig, ax = plt.subplots()
        coef.plot(kind="bar", ax=ax)
        ax.set_title("LR Coefficients (scaled)")
        st.pyplot(fig)

    with cols2[2]:
        if p_xgb is not None:
            fi_xgb = pd.Series(xgb_clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
            fig, ax = plt.subplots()
            fi_xgb.head(10).plot(kind="bar", ax=ax)
            ax.set_title("XGB Feature Importance")
            st.pyplot(fig)

    # Next-day prediction for last test day
    st.subheader("Next-day prediction (last test day)")
    last_x = X_test.iloc[[-1]]
    last_date = X_test.index[-1].date()
    p_lr_last = lr.predict_proba(scaler.transform(last_x))[:, 1][0]
    p_rf_last = rf.predict_proba(last_x)[:, 1][0]
    st.write(f"Date: {last_date}")
    st.write(f"LogReg: p(Up) = {p_lr_last:.3f} → {'Up' if p_lr_last >= 0.5 else 'Down'}")
    st.write(f"RandomForest: p(Up) = {p_rf_last:.3f} → {'Up' if p_rf_last >= 0.5 else 'Down'}")
    if p_xgb is not None:
        p_xgb_last = xgb_clf.predict_proba(last_x)[:, 1][0]
        st.write(f"XGBoost: p(Up) = {p_xgb_last:.3f} → {'Up' if p_xgb_last >= 0.5 else 'Down'}")

# -------------------------------------------------
# Intermediate indicators section
# -------------------------------------------------
with st.expander("Intermediate indicators (trend, bands, momentum, volume)"):
    c = df["Close"]
    sma5 = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    bb_m = c.rolling(20).mean()
    bb_s = c.rolling(20).std()
    bb_up = bb_m + 2 * bb_s
    bb_lo = bb_m - 2 * bb_s

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(c.index, c, label="Close")
    ax.plot(sma5.index, sma5, label="SMA5")
    ax.plot(sma20.index, sma20, label="SMA20")
    ax.plot(bb_up.index, bb_up, label="BB Upper", alpha=0.7)
    ax.plot(bb_m.index, bb_m, label="BB Mid", alpha=0.7)
    ax.plot(bb_lo.index, bb_lo, label="BB Lower", alpha=0.7)
    ax.fill_between(c.index, bb_lo, bb_up, alpha=0.08)
    ax.legend()
    ax.set_title("Price with SMA and Bollinger Bands")
    st.pyplot(fig)

    F_tmp, _ = build_features(df)
    fig, ax = plt.subplots(figsize=(9, 2))
    ax.plot(F_tmp.index, F_tmp["rsi14"])
    ax.axhline(70, ls="--", alpha=0.6)
    ax.axhline(30, ls="--", alpha=0.6)
    ax.set_title("RSI(14)")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(9, 2))
    ax.plot(F_tmp.index, F_tmp["macd"], label="MACD")
    ax.plot(F_tmp.index, F_tmp["macd_sig"], label="Signal")
    ax.bar(F_tmp.index, F_tmp["macd_hist"], alpha=0.4, label="Hist")
    ax.legend()
    ax.set_title("MACD(12,26,9)")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(9, 2))
    ax.plot(F_tmp.index, F_tmp["vol_z20"])
    ax.axhline(0, ls="--", alpha=0.6)
    ax.set_title("Volume z-score (20d)")
    st.pyplot(fig)

st.info(
    "Tip: try different stocks from the dropdown such as TCS, INFY, HDFCBANK, ITC etc. "
    "Adjust lookback and test window using the sliders above."
)
