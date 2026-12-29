"""Run with:  streamlit run portfolio_app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

SAVE = Path(__file__).with_name("holdings.csv")
CASH_RATE = 0.035  # used for Sharpe, and as the return on a CASH row
START = {"EQWL": 1700, "URTH": 1500, "IXUS": 1400, "SCHD": 1000, "IXC": 700, "VYMI": 600,
         "IXJ": 400, "JXI": 300, "BOTZ": 200, "UFOX": 200, "FGDL": 500, "GLD": 500, "CASH": 1000}


def with_weights(df):
    df = df.copy()
    df["Ticker"] = df["Ticker"].fillna("").astype(str).str.upper().str.strip()
    df["Amount ($)"] = pd.to_numeric(df["Amount ($)"], errors="coerce").fillna(0.0).clip(lower=0).astype(float)
    total = df["Amount ($)"].sum()
    df["Weight (%)"] = (df["Amount ($)"] / total * 100).round(2) if total else 0.0
    return df.reset_index(drop=True)


def apply_edits(df, edits):
    """Apply the table editor's changes, then recalculate weights."""
    df = df.copy()
    for i, change in edits.get("edited_rows", {}).items():
        for col, value in change.items():
            df.loc[int(i), col] = value
    df = df.drop(index=edits.get("deleted_rows", []))
    added = edits.get("added_rows", [])  # keep blank rows so they can be filled in
    if added:
        df = pd.concat([df, pd.DataFrame(added)], ignore_index=True)
    return with_weights(df)


def on_edit():
    s = st.session_state
    s.table = apply_edits(s.table, s[f"editor{s.version}"])
    s.version += 1


@st.cache_data(ttl=3600, show_spinner="Fetching prices from Yahoo Finance...")
def fetch(tickers):
    raw = yf.download(list(tickers), period="6y", auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    missing = [t for t in tickers if t not in close or close[t].dropna().empty]
    if missing:  # raising means a failed download is not cached
        raise ValueError(f"No prices for: {', '.join(missing)}. Check the symbol or try again.")
    return close


def optimise(returns):
    """Long-only weights that add to 1, no other limits."""
    mu, cov, n = returns.mean().values * 252, returns.cov().values * 252, returns.shape[1]
    vol = lambda w: np.sqrt(w @ cov @ w)

    def parity(w):
        rc = w * (cov @ w)
        return np.sum((rc / rc.sum() - 1 / n) ** 2)

    goals = {"Min volatility": lambda w: (w @ cov @ w) * 100,
             "Max Sharpe": lambda w: -(w @ mu - CASH_RATE) / vol(w),
             "Risk parity": parity}
    out = {}
    for name, goal in goals.items():
        res = minimize(goal, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                       options={"ftol": 1e-12, "maxiter": 1000})
        if not res.success:
            raise ValueError(f"{name} could not be calculated: {res.message}")
        w = np.clip(res.x, 0, None)
        out[name] = pd.Series(w / w.sum(), index=returns.columns)
    return out


def metrics(daily):
    curve = (1 + daily).cumprod()
    peak = curve.cummax().clip(lower=1)
    vol = daily.std() * np.sqrt(252)
    return pd.DataFrame({"Return %": (curve.iloc[-1] - 1) * 100,
                         "Volatility %": vol * 100,
                         "Sharpe": (daily.mean() * 252 - CASH_RATE) / vol,
                         "Max drawdown %": (curve / peak - 1).min() * 100}).round(2)


def growth(daily):
    curve = ((1 + daily).cumprod() - 1) * 100
    start = pd.DataFrame(0.0, index=[daily.index[0] - pd.Timedelta(days=1)], columns=curve.columns)
    return pd.concat([start, curve])


st.set_page_config(page_title="My portfolio", layout="centered")
st.title("My portfolio")
s = st.session_state
if "table" not in s:
    saved = pd.read_csv(SAVE) if SAVE.exists() else pd.DataFrame(
        {"Ticker": list(START), "Amount ($)": list(START.values())})
    s.table, s.version = with_weights(saved), 0

@st.fragment  # editing the table now reruns only this block
def holdings():
    st.data_editor(s.table, key=f"editor{s.version}", on_change=on_edit, num_rows="dynamic", height="content",
                   hide_index=True, disabled=["Weight (%)"], width="stretch",
                   column_config={"Amount ($)": st.column_config.NumberColumn(min_value=0, format="%.2f"),
                                  "Weight (%)": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"Total: ${s.table['Amount ($)'].sum():,.2f}. Add a row at the bottom. Type CASH for cash.")
    if st.button("Go", type="primary"):
        held = s.table[(s.table["Ticker"] != "") & (s.table["Amount ($)"] > 0)]
        s.submitted = held.groupby("Ticker")["Amount ($)"].sum().to_dict()
        s.table[["Ticker", "Amount ($)"]].to_csv(SAVE, index=False)
        st.rerun()  # redraw the whole page with the new holdings


holdings()

if not s.get("submitted"):
    st.stop()

with st.form("settings"):  # nothing reruns until Update is pressed
    left, right = st.columns(2)
    index = left.text_input("Compare with", "SPY").upper().strip() or "SPY"
    years = right.selectbox("History", [1, 3, 5], format_func=lambda y: f"Last {y} year{'s' if y > 1 else ''}")
    st.form_submit_button("Update")

amounts = pd.Series(s.submitted)
weights = amounts / amounts.sum()
funds = [t for t in weights.index if t != "CASH"]
if not funds:
    st.warning("Add at least one ETF or stock.")
    st.stop()

tickers = tuple(sorted(set(funds + [index])))
try:
    close = fetch(tickers)
except Exception as e:
    st.error(str(e))
    st.stop()

wanted = close.index[-1] - pd.DateOffset(years=years)
first = max(close[t].first_valid_index() for t in tickers)
prices = close.loc[close.index >= max(wanted, first), list(tickers)].ffill().dropna()
returns = prices.pct_change().dropna()
if len(returns) < 30:
    st.error("Less than 30 days of shared price history.")
    st.stop()
if first > wanted + pd.Timedelta(days=7):
    young = max(tickers, key=lambda t: close[t].first_valid_index())
    st.warning(f"{young} only has prices from {first:%d %b %Y}, so everything starts there.")
if "CASH" in weights:
    returns["CASH"] = CASH_RATE / 252

mine = returns[weights.index] @ weights
compare = pd.DataFrame({"My portfolio": mine, index: returns[index]})

st.subheader(f"My portfolio vs {index}")
st.line_chart(growth(compare), y_label="Return %")
st.dataframe(metrics(compare), width="stretch")

st.header("Portfolio optimization")
cash = weights.get("CASH", 0.0)
try:
    best = optimise(returns[funds])
except ValueError as e:
    st.error(str(e))
    st.stop()

table = {"Current": weights}
for name, w in best.items():
    w = w * (1 - cash)
    if cash:
        w["CASH"] = cash
    table[name] = w.reindex(weights.index)
table = pd.DataFrame(table)

st.subheader("Weights (%)")
st.dataframe((table * 100).round(2), width="stretch", height="content")

lines = pd.DataFrame({name: returns[table.index] @ table[name] for name in table})
lines[index] = returns[index]
st.subheader("Performance")
st.line_chart(growth(lines), y_label="Return %")
st.dataframe(metrics(lines), width="stretch")
st.caption("The three new portfolios are worked out from the same period shown, so they look better "
           "than they would have in real time. Weights are held constant. USD, dividends included. "
           f"Cash stays at your current share. Sharpe uses a {CASH_RATE:.1%} cash rate.")
