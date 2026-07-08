
"""
Gold Arbitrage Dashboard — UAE ↔ India
======================================
A reproducible Streamlit dashboard for a retail gold investor/trader.

Purpose:
  • Track live gold price per 10 gram in UAE (AED) and India (INR)
  • Compare arbitrage spread (buy UAE ↔ sell India)  [Customs/GST NOT modeled]
  • Show historical trend (up to 15 years)
  • Short-term forecast (6 months) using Prophet / SARIMAX / Holt-Winters
  • Long-term forecast (5 / 10 / 15 years) using blended CAGR + analyst consensus
  • One-click "Refresh Now" to pull fresh data whenever you open the app

HOW TO RUN
----------
1. Install dependencies (one-time):
       pip install streamlit yfinance pandas numpy plotly requests statsmodels
       # Optional but recommended for best short-term forecast:
       pip install prophet

2. Launch:
       streamlit run gold_dashboard.py

3. Open the URL that Streamlit prints (usually http://localhost:8501)
   and click "🔄 Refresh Now" in the sidebar whenever you want fresh data.

DISCLAIMER
----------
This tool is for personal decision support only. It does NOT account for
UAE VAT, India customs duty (currently ~15% incl. cess on gold), GST on
sale, jeweller making charges, or currency conversion spreads. Always
verify with your bank/jeweller before transacting.
"""

import io
import math
import json
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Gold Arbitrage Dashboard — UAE ↔ India",
    layout="wide",
    initial_sidebar_state="expanded",
)

TROY_OZ_TO_GRAM = 31.1034768
AED_USD_PEG = 3.6725      # AED is pegged to USD
PURITY_MAP = {"24K (999)": 0.999, "22K (916)": 0.916, "21K (875)": 0.875, "18K (750)": 0.750}

# ------------------------------------------------------------------
# Data fetchers (cached)
# ------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_spot_usd_per_oz():
    """Live XAU/USD spot from gold-api.com (free, no key)."""
    try:
        r = requests.get("https://api.gold-api.com/price/XAU", timeout=10)
        r.raise_for_status()
        data = r.json()
        return float(data["price"]), data.get("updatedAt", datetime.now(timezone.utc).isoformat())
    except Exception as e:
        # Fallback: try xaus.com
        try:
            r = requests.get("https://xaus.com/api/v1/spot", timeout=10)
            r.raise_for_status()
            d = r.json()
            return float(d["spot_usd_oz"]), d.get("updated_at", "")
        except Exception as e2:
            raise RuntimeError(f"Both gold price APIs failed: {e} | {e2}")


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fx_rates():
    """USD -> {INR, AED} from open.er-api.com (free, no key)."""
    try:
        r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=10)
        r.raise_for_status()
        rates = r.json()["rates"]
        return {"INR": float(rates["INR"]), "AED": float(rates.get("AED", AED_USD_PEG))}
    except Exception:
        # Sensible fallback (AED is pegged; INR approx)
        return {"INR": 87.0, "AED": AED_USD_PEG}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(years: int = 15):
    """Historical daily data via yfinance."""
    try:
        import yfinance as yf
    except ImportError:
        st.error("yfinance not installed. Run: pip install yfinance")
        return pd.DataFrame()

    end = datetime.utcnow()
    start = end - timedelta(days=int(years * 365.25))

    gold = yf.download("GC=F", start=start, end=end, progress=False, auto_adjust=True)
    if gold.empty:
        # fallback to gold ETF
        gold = yf.download("GLD", start=start, end=end, progress=False, auto_adjust=True)

    inr = yf.download("INR=X", start=start, end=end, progress=False, auto_adjust=True)

    if gold.empty or inr.empty:
        return pd.DataFrame()

    # Handle multiindex columns
    gold_close = gold["Close"].squeeze()
    inr_close = inr["Close"].squeeze()

    df = pd.DataFrame({"gold_usd_oz": gold_close, "usd_inr": inr_close}).dropna()
    df["gold_usd_gram"] = df["gold_usd_oz"] / TROY_OZ_TO_GRAM
    df["gold_inr_10g"] = df["gold_usd_gram"] * df["usd_inr"] * 10
    df["gold_aed_10g"] = df["gold_usd_gram"] * AED_USD_PEG * 10
    return df


# ------------------------------------------------------------------
# Forecasting helpers
# ------------------------------------------------------------------
def short_term_forecast(series: pd.Series, days: int = 180):
    """Return (forecast_df, method_used). forecast_df has cols: ds, yhat, yhat_lower, yhat_upper."""
    s = series.dropna().tail(365 * 3).copy()
    s.index = pd.to_datetime(s.index)

    # Try Prophet
    try:
        from prophet import Prophet
        df_p = pd.DataFrame({"ds": s.index, "y": s.values})
        m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True,
                    interval_width=0.80)
        m.fit(df_p)
        future = m.make_future_dataframe(periods=days, freq="D")
        fc = m.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days + 30)
        return fc, "Prophet"
    except Exception:
        pass

    # Try SARIMAX
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(s.values, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0),
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        fc_res = res.get_forecast(steps=days)
        mean = fc_res.predicted_mean
        ci = fc_res.conf_int(alpha=0.2)
        dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=days, freq="D")
        fc = pd.DataFrame({"ds": dates, "yhat": mean,
                           "yhat_lower": ci[:, 0], "yhat_upper": ci[:, 1]})
        return fc, "SARIMAX"
    except Exception:
        pass

    # Fallback: Holt-Winters
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(s.values, trend="add", seasonal=None).fit()
        mean = model.forecast(days)
        # rough CI = ±1.28*std of residuals
        resid_std = np.std(s.values[1:] - s.values[:-1])
        band = 1.28 * resid_std * np.sqrt(np.arange(1, days + 1))
        dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=days, freq="D")
        fc = pd.DataFrame({"ds": dates, "yhat": mean,
                           "yhat_lower": mean - band, "yhat_upper": mean + band})
        return fc, "Holt-Winters"
    except Exception as e:
        st.error(f"All forecast engines failed: {e}")
        return pd.DataFrame(), "none"


def cagr(series: pd.Series, years: int) -> float:
    s = series.dropna()
    if len(s) < years * 200:
        return np.nan
    start = s.iloc[-int(years * 252)] if len(s) >= years * 252 else s.iloc[0]
    end = s.iloc[-1]
    return (end / start) ** (1 / years) - 1


def long_term_projection(current_price: float, years_out: int, cagr_rate: float) -> float:
    return current_price * (1 + cagr_rate) ** years_out


# Analyst consensus targets (USD / troy oz). Sources cited in "Sources & Notes" tab.
ANALYST_CONSENSUS_USD_OZ = {
    "Coin Price Forecast (Jul 2026)": {2027: 5030, 2030: 8532, 2035: 12830, 2040: 15000},
    "Traders Union (2026 view)":      {2027: 4930, 2030: 6500, 2035: 9000,  2040: 12000},
    "InvestingCube (2025 view)":      {2027: 4600, 2030: 6000, 2035: 6800,  2040: 7200},
    "Axi (2026 view)":                {2027: 5200, 2030: 6500, 2035: 8500,  2040: 10000},
}


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.title("⚙️ Controls")

if st.sidebar.button("🔄 Refresh Now (clear cache)", use_container_width=True, type="primary"):
    st.cache_data.clear()
    st.rerun()

purity_label = st.sidebar.selectbox("Purity", list(PURITY_MAP.keys()), index=0)
purity = PURITY_MAP[purity_label]

grams = st.sidebar.number_input("Quantity (grams)", min_value=1.0, max_value=1000.0, value=10.0, step=1.0)

spread_threshold = st.sidebar.slider(
    "Favorable spread threshold (%)", min_value=0.0, max_value=15.0, value=3.0, step=0.5,
    help="If (India price − UAE price in INR) / UAE price ≥ this %, dashboard flags a BUY-in-UAE opportunity."
)

st.sidebar.markdown("---")
st.sidebar.caption("Live sources: gold-api.com, open.er-api.com, Yahoo Finance (yfinance).")

# ------------------------------------------------------------------
# Header + How to run
# ------------------------------------------------------------------
st.title("🪙 Gold Arbitrage Dashboard — UAE ↔ India")
st.caption("Live prices • 15-year history • 6-month & 5/10/15-year forecasts • Reproducible with one click")

with st.expander("ℹ️ How to run / refresh this dashboard"):
    st.markdown("""
**Install (once):**
```
pip install streamlit yfinance pandas numpy plotly requests statsmodels
pip install prophet   # optional but recommended
```
**Launch:**
```
streamlit run gold_dashboard.py
```
**Refresh:** click **🔄 Refresh Now** in the sidebar any time to pull fresh live prices, FX, and history.
Live prices auto-refresh every 5 minutes; historical data every 1 hour.
""")

# ------------------------------------------------------------------
# Fetch data
# ------------------------------------------------------------------
try:
    spot_usd_oz, spot_ts = fetch_spot_usd_per_oz()
    fx = fetch_fx_rates()
    hist = fetch_history(15)
except Exception as e:
    st.error(f"Data fetch error: {e}")
    st.stop()

usd_inr = fx["INR"]
usd_aed = fx["AED"]

spot_usd_gram = spot_usd_oz / TROY_OZ_TO_GRAM
uae_aed_per_10g = spot_usd_gram * usd_aed * 10 * purity
india_inr_per_10g = spot_usd_gram * usd_inr * 10 * purity
uae_in_inr_per_10g = uae_aed_per_10g / usd_aed * usd_inr  # convert UAE price to INR
spread_inr = india_inr_per_10g - uae_in_inr_per_10g
spread_pct = spread_inr / uae_in_inr_per_10g * 100 if uae_in_inr_per_10g else 0

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_live, tab_hist, tab_short, tab_long, tab_decision, tab_src = st.tabs(
    ["💹 Live & Spread", "📈 Historical", "🔮 Short-Term (6M)", "🗓️ Long-Term (5/10/15Y)",
     "🎯 Decision Helper", "📚 Sources & Notes"]
)

# ============ LIVE & SPREAD ============
with tab_live:
    st.subheader(f"Live prices — {purity_label}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("XAU / USD (oz)", f"${spot_usd_oz:,.2f}")
    c2.metric("USD / INR", f"₹{usd_inr:,.3f}")
    c3.metric("UAE 10g", f"AED {uae_aed_per_10g:,.2f}")
    c4.metric("India 10g", f"₹{india_inr_per_10g:,.0f}")

    st.markdown("### 🔀 Arbitrage Spread (UAE buy → India sell)")
    c1, c2, c3 = st.columns(3)
    c1.metric("UAE price in ₹ (10g)", f"₹{uae_in_inr_per_10g:,.0f}")
    c2.metric("India price (10g)", f"₹{india_inr_per_10g:,.0f}")
    c3.metric("Raw spread", f"₹{spread_inr:,.0f}", f"{spread_pct:+.2f}%")

    if spread_pct >= spread_threshold:
        st.success(f"✅ **FAVORABLE** — Raw spread {spread_pct:.2f}% ≥ your threshold {spread_threshold:.1f}%. "
                   "Consider buying in UAE. (Verify net-of-duty math before transacting!)")
    else:
        st.warning(f"⏸️ **WAIT** — Raw spread {spread_pct:.2f}% < threshold {spread_threshold:.1f}%. "
                   "Not attractive after typical costs.")

    st.info(
        "⚠️ **Not modeled:** India customs duty on gold (~15% incl. cess), 3% GST on sale, "
        "jeweller making charges, airfare, currency conversion spread. "
        "Historically the *effective* profitable spread must exceed ~18–20% to cover duty alone."
    )

    st.caption(f"Spot timestamp: {spot_ts}  |  Last refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Your custom quantity
    st.markdown(f"### For your quantity: **{grams:g} g**")
    q_uae = uae_aed_per_10g / 10 * grams
    q_ind = india_inr_per_10g / 10 * grams
    q_spread = (india_inr_per_10g - uae_in_inr_per_10g) / 10 * grams
    a, b, c = st.columns(3)
    a.metric(f"Buy in UAE ({grams:g}g)", f"AED {q_uae:,.2f}")
    b.metric(f"Sell in India ({grams:g}g)", f"₹{q_ind:,.0f}")
    c.metric("Raw gross gap", f"₹{q_spread:,.0f}")

# ============ HISTORICAL ============
with tab_hist:
    st.subheader("Historical gold price — up to 15 years")

    if hist.empty:
        st.error("Historical data unavailable. Check internet or yfinance install.")
    else:
        h = hist.copy()
        h["gold_inr_10g_purity"] = h["gold_inr_10g"] * purity
        h["gold_aed_10g_purity"] = h["gold_aed_10g"] * purity
        h["MA50"]  = h["gold_inr_10g_purity"].rolling(50).mean()
        h["MA200"] = h["gold_inr_10g_purity"].rolling(200).mean()
        h["vol30"] = h["gold_inr_10g_purity"].pct_change().rolling(30).std() * np.sqrt(252) * 100

        window = st.radio("Time window", ["1M", "6M", "1Y", "5Y", "15Y"], index=2, horizontal=True)
        days_map = {"1M": 30, "6M": 182, "1Y": 365, "5Y": 365*5, "15Y": 365*15}
        cutoff = h.index.max() - pd.Timedelta(days=days_map[window])
        hh = h[h.index >= cutoff]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hh.index, y=hh["gold_inr_10g_purity"],
                                 name=f"India ₹/10g ({purity_label})", line=dict(color="#c9a227")))
        if window in ("6M", "1Y", "5Y", "15Y"):
            fig.add_trace(go.Scatter(x=hh.index, y=hh["MA50"],  name="MA-50",  line=dict(dash="dot")))
            fig.add_trace(go.Scatter(x=hh.index, y=hh["MA200"], name="MA-200", line=dict(dash="dash")))
        fig.update_layout(height=450, title=f"India 10g Gold — {window}",
                          yaxis_title="₹ per 10 g", xaxis_title="Date")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=hh.index, y=hh["gold_aed_10g_purity"],
                                  name=f"UAE AED/10g ({purity_label})", line=dict(color="#2e86ab")))
        fig2.update_layout(height=350, title=f"UAE 10g Gold — {window}",
                           yaxis_title="AED per 10 g", xaxis_title="Date")
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### 30-day annualised volatility (%)")
        st.plotly_chart(px.line(hh, x=hh.index, y="vol30", height=280), use_container_width=True)

        # Summary stats
        st.markdown("#### Summary statistics (India ₹/10g)")
        stats = {
            "All-time high": f"₹{h['gold_inr_10g_purity'].max():,.0f}",
            "All-time low":  f"₹{h['gold_inr_10g_purity'].min():,.0f}",
            "1Y return":     f"{(h['gold_inr_10g_purity'].iloc[-1]/h['gold_inr_10g_purity'].iloc[-252]-1)*100:+.1f}%"
                              if len(h) > 252 else "n/a",
            "5Y CAGR":       f"{cagr(h['gold_inr_10g_purity'], 5)*100:+.2f}%",
            "10Y CAGR":      f"{cagr(h['gold_inr_10g_purity'], 10)*100:+.2f}%",
            "15Y CAGR":      f"{cagr(h['gold_inr_10g_purity'], 15)*100:+.2f}%",
        }
        st.table(pd.DataFrame(stats, index=["Value"]).T)

# ============ SHORT-TERM FORECAST ============
with tab_short:
    st.subheader("Short-term forecast — next 6 months (180 days)")

    if hist.empty:
        st.error("Need historical data to forecast.")
    else:
        target = st.radio("Forecast which series?", ["India ₹/10g", "UAE AED/10g"], horizontal=True)
        col = "gold_inr_10g" if target.startswith("India") else "gold_aed_10g"
        series = hist[col] * purity

        with st.spinner("Fitting forecast model…"):
            fc, method = short_term_forecast(series, days=180)

        st.caption(f"Model used: **{method}**")

        if not fc.empty:
            actual = series.tail(365)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=actual.index, y=actual.values, name="Actual",
                                     line=dict(color="#c9a227")))
            fig.add_trace(go.Scatter(x=fc["ds"], y=fc["yhat"], name="Forecast",
                                     line=dict(color="#2e86ab")))
            fig.add_trace(go.Scatter(x=fc["ds"], y=fc["yhat_upper"], name="Upper 80%",
                                     line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=fc["ds"], y=fc["yhat_lower"], name="80% CI",
                                     fill="tonexty", fillcolor="rgba(46,134,171,0.2)",
                                     line=dict(width=0)))
            fig.update_layout(height=500, title=f"6-month forecast — {target}",
                              yaxis_title=target, xaxis_title="Date")
            st.plotly_chart(fig, use_container_width=True)

            # Key horizons
            horizons = {"1 month": 30, "3 months": 90, "6 months": 180}
            rows = []
            last_actual = float(series.iloc[-1])
            for label, d in horizons.items():
                if len(fc) >= d:
                    row = fc.iloc[d - 1]
                    rows.append({
                        "Horizon": label,
                        "Forecast": f"{row['yhat']:,.0f}",
                        "Lower 80%": f"{row['yhat_lower']:,.0f}",
                        "Upper 80%": f"{row['yhat_upper']:,.0f}",
                        "vs today": f"{(row['yhat']/last_actual-1)*100:+.2f}%",
                    })
            st.table(pd.DataFrame(rows))

# ============ LONG-TERM FORECAST ============
with tab_long:
    st.subheader("Long-term projection — 5 / 10 / 15 years")

    if hist.empty:
        st.error("Need historical data.")
    else:
        target = st.radio("Project which series?", ["India ₹/10g", "UAE AED/10g"],
                          horizontal=True, key="lt_target")
        col = "gold_inr_10g" if target.startswith("India") else "gold_aed_10g"
        s = hist[col] * purity
        current = float(s.iloc[-1])

        # CAGR-based scenarios
        cagrs = {y: cagr(s, y) for y in [5, 10, 15, 20]}
        cagrs = {k: v for k, v in cagrs.items() if not np.isnan(v)}
        vals = list(cagrs.values())
        bearish = max(0.03, min(vals))
        base    = float(np.median(vals))
        bullish = min(0.12, max(vals))

        st.markdown("#### Historical CAGR (from real data)")
        st.table(pd.DataFrame({f"{k}Y CAGR": [f"{v*100:+.2f}%"] for k, v in cagrs.items()},
                              index=["Realised"]))

        st.markdown(f"#### Scenario CAGRs used  &nbsp;→&nbsp; "
                    f"Bearish **{bearish*100:.1f}%**, Base **{base*100:.1f}%**, "
                    f"Bullish **{bullish*100:.1f}%**")

        rows = []
        for years_out in [5, 10, 15]:
            rows.append({
                "Years out": years_out,
                "Target year": datetime.now().year + years_out,
                "Bearish": f"{long_term_projection(current, years_out, bearish):,.0f}",
                "Base":    f"{long_term_projection(current, years_out, base):,.0f}",
                "Bullish": f"{long_term_projection(current, years_out, bullish):,.0f}",
            })
        st.table(pd.DataFrame(rows))

        # Chart
        yrs = np.arange(0, 16)
        proj = pd.DataFrame({
            "Year": [datetime.now().year + y for y in yrs],
            "Bearish": [long_term_projection(current, y, bearish) for y in yrs],
            "Base":    [long_term_projection(current, y, base)    for y in yrs],
            "Bullish": [long_term_projection(current, y, bullish) for y in yrs],
        })
        fig = px.line(proj, x="Year", y=["Bearish", "Base", "Bullish"],
                      title=f"Long-term projection — {target}", height=420)
        st.plotly_chart(fig, use_container_width=True)

        # Analyst consensus overlay (INR only meaningful)
        st.markdown("#### Analyst consensus (USD/oz → converted to your unit)")
        rows = []
        for src, targets in ANALYST_CONSENSUS_USD_OZ.items():
            for yr, usd_oz in targets.items():
                usd_gram = usd_oz / TROY_OZ_TO_GRAM
                if target.startswith("India"):
                    val = usd_gram * usd_inr * 10 * purity
                    unit = "₹/10g"
                else:
                    val = usd_gram * usd_aed * 10 * purity
                    unit = "AED/10g"
                rows.append({"Source": src, "Year": yr, f"Target ({unit})": f"{val:,.0f}",
                             "USD/oz target": f"${usd_oz:,.0f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption("⚠️ Long-term forecasts are inherently uncertain. Treat scenarios as bands, not point estimates.")

# ============ DECISION HELPER ============
with tab_decision:
    st.subheader("🎯 Target-price decision helper")

    st.markdown("Set your **buy** (UAE) and **sell** (India) targets. "
                "We'll estimate the probability of hitting them in the next 6 months "
                "based on the last 90 days of volatility (log-normal assumption).")

    col1, col2 = st.columns(2)
    with col1:
        target_buy_aed = st.number_input("Target BUY price in UAE (AED / 10g)",
                                         value=float(round(uae_aed_per_10g * 0.97, 2)))
    with col2:
        target_sell_inr = st.number_input("Target SELL price in India (₹ / 10g)",
                                          value=float(round(india_inr_per_10g * 1.05, 0)))

    def hit_probability(series: pd.Series, target: float, days: int = 180) -> float:
        s = series.dropna().tail(90)
        if len(s) < 30 or s.iloc[-1] <= 0:
            return float("nan")
        rets = np.log(s / s.shift(1)).dropna()
        mu, sigma = rets.mean(), rets.std()
        current = s.iloc[-1]
        # Probability that max over next `days` days >= target (or <= target if below current)
        # Simple approximation: terminal log-normal at day=days
        drift = mu * days
        vol = sigma * math.sqrt(days)
        if vol == 0:
            return 0.0
        z = (math.log(target / current) - drift) / vol
        from math import erf
        # P(S_T >= target) if target > current, else P(S_T <= target)
        prob_ge = 0.5 * (1 - erf(z / math.sqrt(2)))
        return prob_ge if target >= current else 1 - prob_ge

    if not hist.empty:
        aed_series = hist["gold_aed_10g"] * purity
        inr_series = hist["gold_inr_10g"] * purity
        p_buy  = hit_probability(aed_series, target_buy_aed)
        p_sell = hit_probability(inr_series, target_sell_inr)

        c1, c2 = st.columns(2)
        c1.metric("P(UAE hits BUY target within 6M)",
                  f"{p_buy*100:.1f}%" if not math.isnan(p_buy) else "n/a")
        c2.metric("P(India hits SELL target within 6M)",
                  f"{p_sell*100:.1f}%" if not math.isnan(p_sell) else "n/a")

        # Combined
        if not math.isnan(p_buy) and not math.isnan(p_sell):
            combined = p_buy * p_sell
            st.metric("Joint probability (approx, independent)", f"{combined*100:.1f}%")
            if combined > 0.25:
                st.success("Reasonable chance both targets hit in 6M. Set price alerts.")
            else:
                st.info("Low joint probability. Consider widening targets or a longer horizon.")

# ============ SOURCES & NOTES ============
with tab_src:
    st.subheader("📚 Sources, methodology & caveats")

    st.markdown("""
### Live data
| Data | Source | Refresh |
|---|---|---|
| XAU/USD spot | [gold-api.com](https://api.gold-api.com/price/XAU) (fallback: [xaus.com](https://xaus.com/api)) | 5 min |
| USD → INR, USD → AED FX | [open.er-api.com](https://open.er-api.com/v6/latest/USD) | 5 min |
| Historical daily prices | Yahoo Finance via `yfinance` (`GC=F`, `INR=X`) | 1 hour |

### Forecast methodology
- **Short-term (6 M):** Facebook **Prophet** if installed; falls back to **SARIMAX(1,1,1)**;
  final fallback is **Holt-Winters exponential smoothing**. All fitted on last 3 years of daily data.
- **Long-term (5/10/15 Y):** blended **historical CAGR** across 5/10/15/20-year windows;
  bearish = min (floor 3%), base = median, bullish = max (cap 12%).
- **Analyst consensus** targets from public forecasts:
  - Coin Price Forecast — https://coinpriceforecast.com/gold
  - Traders Union — https://tradersunion.com/currencies/forecast/gold/
  - InvestingCube — https://www.investingcube.net/commodities/gold-price-forecast/
  - Axi — https://www.axi.com/int/blog/education/commodities/gold-price-forecasts

### What is NOT included in the arbitrage math
- India **customs duty** on gold imports (~15% incl. cess as of 2026)
- 3% **GST** on gold sale in India
- Jeweller **making charges** (5–15% typical) and **wastage** (5–8%)
- Currency conversion spread (bank / money-changer margin)
- Travel cost & duty-free allowance limits (₹50k for men, ₹1 lakh for women last known)

For a *true* profitable trade the raw spread typically needs to exceed **~18–22%**.

### Reproducibility
Click **🔄 Refresh Now** in the sidebar. All caches are cleared and the entire app re-fetches.
""")

st.markdown("---")
st.caption("Built for personal use by Jaydip. Not investment advice. "
           "© " + str(datetime.now().year))
