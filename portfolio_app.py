"""Run with:  streamlit run portfolio_app.py"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from scipy.optimize import minimize

SAVE = Path(__file__).with_name("holdings.csv")
PROXY = {"FGDL": "GLD"}  # fund: similar older fund used to fill in missing early history
CASH_RATE = 0.035  # used for Sharpe, and as the return on a CASH row
START = {"EQWL": 1700, "URTH": 1500, "IXUS": 1400, "SCHD": 1000, "IXC": 700, "VYMI": 600,
         "IXJ": 400, "JXI": 300, "BOTZ": 200, "UFOX": 200, "FGDL": 500, "GLD": 500, "CASH": 1000}
LIMITS = ["Min %", "Max %"]
DEFAULTS = {"Min %": 2.0, "Max %": 20.0}
COLORS = ["#2563eb", "#9ca3af", "#0d9488", "#d97706", "#7c3aed", "#db2777"]
CSS = """<style>
header[data-testid="stHeader"] {display: none;}
.st-key-q button kbd, .st-key-q button [data-testid*="hortcut"] {display: none;}
.block-container {padding: 1.5rem 2rem 1rem; max-width: 1500px;}
.st-key-q {width: 32px !important; margin-left: auto;}
.st-key-q button {width: 32px; min-width: 32px; height: 32px; min-height: 32px; padding: 0; border-radius: 8px;}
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
    df["Weight (%)"] = (df["Amount ($)"] / total * 100).round(1) if total else 0.0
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
                         "Max drawdown %": (curve / peak - 1).min() * 100}).round(1)


def growth(daily):
    curve = ((1 + daily).cumprod() - 1) * 100
    start = pd.DataFrame(0.0, index=[daily.index[0] - pd.Timedelta(days=1)], columns=curve.columns)
    return pd.concat([start, curve])


SCOPE = """<script>
const D=__DATA__, ON=__ON__, P=window.parent, doc=P.document;
if(P.qsOff) P.qsOff();  // remove the previous listener and popup
function draw(t){
  const d=D[t];
  const v=d.v, lo=Math.min(...v), hi=Math.max(...v), r=(v[v.length-1]/v[0]-1)*100;
  const y=p=>130-(p-lo)/((hi-lo)||1)*96, col=r>=0?"#4ade80":"#f87171";
  let s=`<svg width="280" height="156" font-size="11" fill="#9ca3af" style="display:block">
  <text x="4" y="14" font-size="13" font-weight="600" fill="#f9fafb">${t}</text>
  <text x="276" y="14" font-size="13" text-anchor="end" fill="${col}">${r>=0?"+":""}${r.toFixed(1)}%</text>`;
  [hi,(hi+lo)/2,lo].forEach(p=>s+=`<path d="M4 ${y(p)}H232" stroke="#2d333b"/><text x="276" y="${y(p)+4}" text-anchor="end">$${p.toFixed(hi<20?1:0)}</text>`);
  const pts=v.map((p,i)=>(4+i*228/(v.length-1))+","+y(p)).join(" ");
  return s+`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="1.4"/>
  <text x="4" y="150">${d.a}</text><text x="232" y="150" text-anchor="end">${d.b}</text></svg>`;
}
if(ON){
  const pop=doc.body.appendChild(doc.createElement("div"));
  pop.style.cssText="display:none;position:fixed;z-index:100000;pointer-events:none;background:#0e1117;color:#f9fafb;border:1px solid #3a3f4b;border-radius:6px;padding:4px;font:12px sans-serif";
  const move=e=>{
    const grid=e.target.closest('[data-testid="stDataFrame"]'), form=e.target.closest('[data-testid="stForm"]');
    let t="";
    if(grid && form){  // row geometry is read from the table as it is now, including new rows
      const table=grid.querySelector('[role="grid"]'), view=grid.querySelector('.dvn-scroller');
      if(table && view){
        const count=table.getAttribute("aria-rowcount")-1;  // without the header
        const y=e.clientY-view.getBoundingClientRect().top;
        const row=Math.floor((y+view.scrollTop-35)/((view.scrollHeight-36)/count));
        const cell=y>=35 && row>=0 && grid.querySelector(`[data-testid="glide-cell-1-${row}"]`);
        if(cell) t=cell.textContent.trim().toUpperCase();
      }
    }
    if(!D[t]){pop.style.display="none";return;}  // nothing to show for this row
    pop.innerHTML=draw(t); pop.style.display="block";
    let x=e.clientX+16, y=e.clientY+16;
    if(x+pop.offsetWidth>P.innerWidth) x=e.clientX-pop.offsetWidth-16;
    if(y+pop.offsetHeight>P.innerHeight) y=e.clientY-pop.offsetHeight-16;
    pop.style.left=x+"px"; pop.style.top=y+"px";
  };
  doc.addEventListener("mousemove",move,true);
  P.qsOff=()=>{doc.removeEventListener("mousemove",move,true);pop.remove();P.qsOff=null;};
}
</script>"""


def quickscope(table, on):
    """When on, hovering a row of the holdings table shows its last 2 years."""
    data = {}
    for t in dict.fromkeys(table["Ticker"]) if on else []:
        if t in ("", "CASH"):
            continue
        try:
            p = fetch((t,))[t].dropna()
        except Exception:
            continue  # the popup says there is no chart
        p = p[p.index >= p.index[-1] - pd.DateOffset(years=2)]
        data[t] = {"v": [round(float(x), 2) for x in p], "a": f"{p.index[0]:%b %Y}", "b": f"{p.index[-1]:%b %Y}"}
    components.html(SCOPE.replace("__DATA__", json.dumps(data)).replace("__ON__", json.dumps(on)), height=0)


@st.fragment  # picking another portfolio redraws only this chart
def weight_bars(table):
    pick = st.segmented_control("Portfolio", list(table.columns), default="Average weight",
                                label_visibility="collapsed", key="bars") or "Average weight"
    data = pd.DataFrame({"Ticker": table.index, "Weight": (table[pick] * 100).round(1).values})
    base = alt.Chart(data).encode(
        x=alt.X("Ticker:N", sort=list(table["Current"].sort_values(ascending=False, kind="stable").index), title=None, axis=alt.Axis(labelAngle=0, ticks=False)),
        y=alt.Y("Weight:Q", title=None, axis=None, scale=alt.Scale(domain=[0, max(data["Weight"].max() * 1.15, 1)])),
        tooltip=["Ticker", alt.Tooltip("Weight:Q", format=".1f")])
    bars = base.mark_bar(color=COLORS[0], cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    labels = base.mark_text(dy=-10, color="#ffffff", fontSize=15, fontWeight="bold").encode(
        text=alt.Text("Weight:Q", format=".0f"))
    st.altair_chart((bars + labels).properties(height=230).configure_view(strokeWidth=0), width="stretch")


def toggle_scope():
    st.session_state.scope = not st.session_state.get("scope", False)


def chart(daily, height):
    """Click a name in the legend to highlight that line."""
    names = list(daily.columns)
    data = growth(daily).rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Return")
    pick = alt.selection_point(fields=["Series"], bind="legend")
    lines = alt.Chart(data).mark_line(strokeWidth=1.6).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(grid=False, tickCount=6)),
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(tickCount=4, domain=False, labelExpr="datum.value + '%'")),
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=COLORS[:len(names)]),
                        legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition(pick, alt.value(1), alt.value(0.12)),
        tooltip=["Series", alt.Tooltip("Date:T"), alt.Tooltip("Return:Q", format=".1f")],
    ).add_params(pick).properties(height=height).configure_view(strokeWidth=0)
    st.altair_chart(lines, width="stretch")


st.set_page_config(page_title="My portfolio", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.title("Portfolio Optimizer")
s = st.session_state
if "table" not in s:
    saved = pd.read_csv(SAVE) if SAVE.exists() else pd.DataFrame(
        {"Ticker": list(START), "Amount ($)": list(START.values())})
    s.table, s.version = with_weights(saved), 0

left, right = st.columns([2, 3], gap="large")
with left:
    head, button = st.columns([3, 1])
    head.subheader("My portfolio", help="The total is 100%. Weights update when you press Go. Add a row at the bottom. "
                   "Type CASH for cash. Min and Max start at 2% and 20%; a blank means no limit. "
                   "To delete rows, tick them on the left, press the bin icon, then Go.")
    button.button("Q", key="q", shortcut="Q", help="Quickscope", on_click=toggle_scope,
                  type="primary" if s.get("scope") else "secondary")

left.markdown('<div style="height:39px"></div>', unsafe_allow_html=True)

with left, st.form("holdings", border=False):  # editing inside a form does not rerun the page
    edited = st.data_editor(s.table, key=f"editor{s.version}", num_rows="dynamic", height="content",
                            row_height=24, hide_index=True, disabled=["Weight (%)"], width="stretch",
                            column_order=["Ticker", "Amount ($)", "Weight (%)"] + LIMITS,
                            column_config={"Amount ($)": st.column_config.NumberColumn(min_value=0, format="%.0f"),
                                           "Weight (%)": st.column_config.NumberColumn(format="%.1f"),
                                           **{c: st.column_config.NumberColumn(min_value=0, max_value=100, default=DEFAULTS[c],
                                                                  step=0.1, format="%g")
                                              for c in LIMITS}})
    a, b, go_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    index = a.text_input("Index for comparison", "SPY").upper().strip() or "SPY"
    years = b.selectbox("Time period", [1, 3, 5], format_func=lambda y: f"Last {y} year{'s' if y > 1 else ''}")
    go = go_col.form_submit_button("Go", type="primary", width="stretch")

with left:
    quickscope(s.table, bool(s.get("scope")))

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

with left:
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
    perf, alloc = st.tabs(["Performance", "Weights (%)"])
    with alloc:
        st.dataframe((table * 100).round(1), width="stretch", height="content", row_height=28,
                     column_config={n: st.column_config.NumberColumn(format="%.1f", alignment="center")
                                    for n in table.columns})
        weight_bars(table)
    with perf:
        chart(lines, 320)
        st.dataframe(metrics(lines), width="stretch",
                     column_config={n: st.column_config.NumberColumn(format="%.1f") for n in metrics(lines).columns})
    st.caption("Weights are in %. Optimised using the same period shown, so results look better than they would "
               f"have in real time. Constant weights, USD, dividends included, {CASH_RATE:.1%} cash rate.")
