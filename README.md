# Target portfolio and optimiser

**Targets on $10,000 (via Vested):** EQWL 17, URTH 15, IXUS 14, SCHD 10, IXC 7, VYMI 6, IXJ 4, JXI 3, BOTZ 2, UFOX 2, gold 10 (FGDL + GLD), cash 10 (%).
**To reduce in early 2027:** ETHB, QUAL, MTUM, IXN, IYG (about $1,360 total).

**Optimiser (v0.1):** `optimizer.py`, `optimizer_app.py`, `requirements.txt`. Caps: major 20% (EQWL, URTH, IXUS, SCHD, VYMI), sector 8% (IXC, IXJ, JXI), thematic 5% (BOTZ, UFOX); gold and cash fixed at 10%; 2% floor per fund. Methods: min volatility, max Sharpe, risk parity; walk-forward test.
**Replaced 29 Dec by `portfolio_app.py`** at the user's request: one simple page, no sidebar, **no constraints for now**. Table of ticker and dollar amount with auto weights, Go button, comparison with SPY (editable), 1/3/5-year history, then current vs min volatility, max Sharpe and risk parity (CASH held at current share). Tested in a browser with made-up prices; live Yahoo fetch still not tested. The caps above apply only to the older version.
**Later on 29 Dec:** table is now a form (weights update on Go); per-ETF Min % / Max % columns added (blank = no limit); FGDL's early history is filled from GLD; warning names funds without full data. User is running the app; surprising max Sharpe results (SCHD 62%) came from the unconstrained version.
**Status of older version:** tested on synthetic data only; live Yahoo download not tested (blocked in build environment). Sector cap and floor were assumed, not set by the user. Not yet merged into the main app (its code is not in this project).
