"""Run with:  streamlit run portfolio_app.py"""
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

SAVE = Path(__file__).with_name("holdings.csv")
PROXY = {"FGDL": "GLD"}  # fund: similar older fund used to fill in missing early history
CASH_RATE = 0.035  # used for Sharpe, and as the return on a CASH row
START = {"EQWL": 1700, "URTH": 1500, "IXUS": 1400, "SCHD": 1000, "IXC": 700, "VYMI": 600,
         "IXJ": 400, "JXI": 300, "BOTZ": 200, "UFOX": 200, "FGDL": 500, "GLD": 500, "CASH": 1000}
LIMITS = ["Min %", "Max %"]
DEFAULTS = {"Min %": 2.0, "Max %": 20.0}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
CSS = """<style>
.block-container {padding: 2.6rem 1.5rem 0.5rem;}
[data-testid="stVerticalBlock"] {gap: 0.4rem;}
[data-testid="stForm"] {padding: 0.5rem;}
h3 {padding: 0 !important; font-size: 1.15rem !important;}
.qs {display: inline-block; border: 1px solid #8886; border-radius: 4px; padding: 0 6px; margin: 0 4px 4px 0;
     font-size: 0.8rem; cursor: crosshair;}
.qs:hover {border-color: #1f77b4;}
.pop {display: none; position: fixed; top: 9rem; left: 50%; transform: translateX(-50%); z-index: 1000;
      background: #fff; color: #222; border: 1px solid #888; border-radius: 6px; padding: 4px;}
.pop img {display: block; width: 420px; max-width: 90vw;}
.qs:hover .pop {display: block;}
</style>"""


def with_weights(df):
    df = df.copy()
    cash = df["Ticker"].fillna("").astype(str).str.upper().str.strip() == "CASH"
    for col in LIMITS:
        if col in df:  # keep exactly what was typed; blank means no limit
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:  # first run only: start from the defaults, leaving CASH blank
            df[col] = np.where(cash, np.nan, DEFAULTS[col])
    df["Ticker"] = df["Ticker"].fillna("").astype(str).str.upper().str.strip()
    df["Amount ($)"] = pd.to_numeric(df["Amount ($)"], errors="coerce").fillna(0.0).clip(lower=0).astype(float)
    total = df["Amount ($)"].sum()
    df["Weight (%)"] = (df["Amount ($)"] / total * 100).round(2) if total else 0.0
    return df.reset_index(drop=True)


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


def backfill(close):
    """Extend a young fund's prices backwards using its proxy's daily moves."""
    close, notes = close.copy(), []
    for young, old in PROXY.items():
        if young not in close or old not in close:
            continue
        start, older = close[young].first_valid_index(), close[old].first_valid_index()
        if older < start:
            scale = close.at[start, young] / close[old].ffill().at[start]
            close.loc[close.index < start, young] = close[old] * scale
            notes.append((young, old, start))
    return close, notes


def optimise(returns, lo, hi):
    """Weights that add to 1 and stay between lo and hi for each fund."""
    mu, cov, n = returns.mean().values * 252, returns.cov().values * 252, returns.shape[1]
    vol = lambda w: np.sqrt(w @ cov @ w)

    def parity(w):
        rc = w * (cov @ w)
        return np.sum((rc / rc.sum() - 1 / n) ** 2)

    goals = {"Min volatility": lambda w: (w @ cov @ w) * 100,
             "Max Sharpe": lambda w: -(w @ mu - CASH_RATE) / vol(w),
             "Risk parity": parity}
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.sum() > 1 + 1e-9:
        raise ValueError("Your Min % values add up to more than what is available. Lower some.")
    if hi.sum() < 1 - 1e-9:
        raise ValueError("Your Max % values are too low to add up to 100%. Raise some or leave them blank.")
    room = hi - lo
    start = lo + room * ((1 - lo.sum()) / room.sum()) if room.sum() > 0 else lo
    out = {}
    for name, goal in goals.items():
        res = minimize(goal, start, method="SLSQP", bounds=list(zip(lo, hi)),
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                       options={"ftol": 1e-12, "maxiter": 1000})
        if not res.success:
            raise ValueError(f"{name} could not be calculated: {res.message}")
        w = np.clip(res.x, lo, hi)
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


def quick_svg(ticker, p):
    """Small price chart, returned as an image tag."""
    w, h, pad = 420, 170, 34
    lo, hi = p.min(), p.max()
    x = (p.index - p.index[0]) / (p.index[-1] - p.index[0]) * (w - 20) + 10
    y = h - pad - (p - lo) / ((hi - lo) or 1) * (h - 2 * pad)
    change = (p.iloc[-1] / p.iloc[0] - 1) * 100
    color = "#2ca02c" if change >= 0 else "#d62728"
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" '
           f'font-size="12" fill="#222"><rect width="{w}" height="{h}" fill="#fff"/>'
           f'<text x="10" y="18" font-weight="bold">{ticker}  {change:+.1f}%</text>'
           f'<text x="{w-10}" y="18" text-anchor="end">last ${p.iloc[-1]:,.2f}, high ${hi:,.2f}, low ${lo:,.2f}</text>'
           f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{points}"/>'
           f'<text x="10" y="{h-10}">{p.index[0]:%b %Y}</text>'
           f'<text x="{w-10}" y="{h-10}" text-anchor="end">{p.index[-1]:%b %Y}</text></svg>')
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


def quickscope(tickers):
    """Hover a ticker to see its last 2 years."""
    chips = []
    for t in tickers:
        try:
            p = fetch((t,))[t].dropna()
            body = quick_svg(t, p[p.index >= p.index[-1] - pd.DateOffset(years=2)])
        except Exception:
            body = "<img alt='No prices found'>"
        chips.append(f'<span class="qs">{t}<span class="pop">{body}</span></span>')
    st.markdown("<div>" + "".join(chips) + "</div>", unsafe_allow_html=True)


def toggle_scope():
    st.session_state.scope = not st.session_state.get("scope", False)


@st.fragment  # changing the filter redraws only this chart
def chart(daily, key, height):
    names = list(daily.columns)
    shown = st.multiselect("Show", names, default=names, key=f"{key}-{'-'.join(names)}",
                           label_visibility="collapsed")
    if shown:  # each series keeps its colour whatever else is shown
        st.line_chart(growth(daily)[shown], y_label="Return %", height=height,
                      color=[COLORS[names.index(n) % len(COLORS)] for n in shown])
    else:
        st.info("Pick at least one series to see the chart.")


st.set_page_config(page_title="My portfolio", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
s = st.session_state
if "table" not in s:
    saved = pd.read_csv(SAVE) if SAVE.exists() else pd.DataFrame(
        {"Ticker": list(START), "Amount ($)": list(START.values())})
    s.table, s.version = with_weights(saved), 0

left, right = st.columns(2, gap="medium")
with left:
    head, button = st.columns([3, 1])
    head.subheader("My portfolio", help="Weights update when you press Go. Add a row at the bottom. "
                   "Type CASH for cash. Min and Max start at 2% and 20%; a blank means no limit. "
                   "To delete rows, tick them on the left, press the bin icon, then Go.")
    button.button("Quickscope", shortcut="Q", on_click=toggle_scope, width="stretch",
                  type="primary" if s.get("scope") else "secondary")
    if s.get("scope"):
        quickscope([t for t in dict.fromkeys(s.table["Ticker"]) if t not in ("", "CASH")])

with left, st.form("holdings"):  # editing inside a form does not rerun the page
    edited = st.data_editor(s.table, key=f"editor{s.version}", num_rows="dynamic", height="content",
                            row_height=25, hide_index=True, disabled=["Weight (%)"], width="stretch",
                            column_order=["Ticker", "Amount ($)", "Weight (%)"] + LIMITS,
                            column_config={"Amount ($)": st.column_config.NumberColumn(min_value=0, format="%.2f"),
                                           "Weight (%)": st.column_config.NumberColumn(format="%.2f"),
                                           **{c: st.column_config.NumberColumn(min_value=0, max_value=100, default=DEFAULTS[c])
                                              for c in LIMITS}})
    go_col, total_col = st.columns([1, 3])
    go = go_col.form_submit_button("Go", type="primary", width="stretch")
    total_col.caption(f"Total: ${s.table['Amount ($)'].sum():,.2f}")

if go:
    s.table = with_weights(edited)
    s.version += 1  # show the table again with the new weights
    t = s.table
    used = (t["Ticker"] != "") & ((t["Amount ($)"] > 0) | (t["Min %"] > 0) | t["Max %"].notna())
    held = t[used].groupby("Ticker").agg({"Amount ($)": "sum", "Min %": "max", "Max %": "min"})
    s.submitted = held.to_dict() if held["Amount ($)"].sum() > 0 else None
    t[["Ticker", "Amount ($)"] + LIMITS].to_csv(SAVE, index=False)
    st.rerun()

if not s.get("submitted"):
    st.stop()

with left, st.form("settings"):  # nothing reruns until Update is pressed
    a, b, d = st.columns([2, 2, 1])
    index = a.text_input("Compare with", "SPY", label_visibility="collapsed").upper().strip() or "SPY"
    years = b.selectbox("History", [1, 3, 5], format_func=lambda y: f"Last {y} year{'s' if y > 1 else ''}",
                        label_visibility="collapsed")
    d.form_submit_button("Update", width="stretch")

held = pd.DataFrame(s.submitted)
low = held["Min %"].fillna(0) / 100
high = held["Max %"].fillna(100) / 100
if (low > high).any():
    left.error(f"Min % is above Max % for: {', '.join(held.index[low > high])}")
    st.stop()
amounts = held["Amount ($)"]
weights = amounts / amounts.sum()
funds = [t for t in weights.index if t != "CASH"]
if not funds:
    left.warning("Add at least one ETF or stock.")
    st.stop()

tickers = tuple(sorted(set(funds + [index] + [PROXY[t] for t in funds if t in PROXY])))
try:
    close, filled = backfill(fetch(tickers))
except Exception as e:
    left.error(str(e))
    st.stop()

wanted = close.index[-1] - pd.DateOffset(years=years)
first = max(close[t].first_valid_index() for t in tickers)
prices = close.loc[close.index >= max(wanted, first), list(tickers)].ffill().dropna()
returns = prices.pct_change().dropna()
if len(returns) < 30:
    left.error("Less than 30 days of shared price history.")
    st.stop()
if "CASH" in weights:
    returns["CASH"] = CASH_RATE / 252

mine = returns[weights.index] @ weights
compare = pd.DataFrame({"My portfolio": mine, index: returns[index]})

with left:
    st.subheader(f"My portfolio vs {index}")
    chart(compare, "compare", 190)
    st.dataframe(metrics(compare), width="stretch", row_height=25)
    if first > wanted + pd.Timedelta(days=7):
        young = [f"{t} (from {close[t].first_valid_index():%d %b %Y})" for t in tickers
                 if close[t].first_valid_index() > wanted + pd.Timedelta(days=7)]
        st.warning(f"Full data not available for {', '.join(young)}. Find a proxy or remove it. "
                   f"For now, everything starts on {first:%d %b %Y}.")
    for young, old, start in filled:
        if start > prices.index[0]:
            st.caption(f"{young} has prices from {start:%d %b %Y}. Before that, {old}'s daily moves are used.")

right.subheader("Portfolio optimization")
# cash stays at your current share, moved only if its own Min or Max requires it
cash = float(np.clip(weights["CASH"], low["CASH"], high["CASH"])) if "CASH" in weights else 0.0
if cash > 1 - 1e-9:
    right.warning("Cash is 100%, so there is nothing to optimise.")
    st.stop()
try:
    best = optimise(returns[funds], low[funds] / (1 - cash), (high[funds] / (1 - cash)).clip(upper=1))
except ValueError as e:
    right.error(str(e))
    st.stop()

table = {"Current": weights}
for name, w in best.items():
    w = w * (1 - cash)
    if "CASH" in weights:
        w["CASH"] = cash
    table[name] = w.reindex(weights.index)
table = pd.DataFrame(table)
table["Average weight"] = table[["Min volatility", "Max Sharpe", "Risk parity"]].mean(axis=1)
lines = pd.DataFrame({name: returns[table.index] @ table[name] for name in table})
lines[index] = returns[index]

with right:
    st.dataframe((table * 100).round(2), width="stretch", height="content", row_height=25)
    chart(lines, "optimised", 230)
    st.dataframe(metrics(lines), width="stretch", row_height=25)
    st.caption("Weights are in %. Optimised using the same period shown, so results look better than they would "
               f"have in real time. Constant weights, USD, dividends included, {CASH_RATE:.1%} cash rate.")
