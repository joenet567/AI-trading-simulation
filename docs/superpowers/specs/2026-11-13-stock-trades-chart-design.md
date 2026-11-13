# Stock trades chart: design

Approved 2026-11-13.

**Why.** See, per stock, when each model bought and sold against what the price did, and
compare models on the same stock.

**Goals.** A new **Stocks** section on the dashboard (after Strategy in the top bar):

- Stock dropdown (the universe; default: the market symbol, SPY).
- Daily close line, unadjusted prices so markers sit at the real fill price; the y-axis fits
  the price range instead of starting at 0.
- A ▲ buy / ▼ sell marker at the fill price on each fill's session, coloured per strategy.
  Hover shows date, strategy, side, quantity, fill price, dollar amount and costs.
- Toggles: the LLM strategies and the 3 baselines on by default; the random agents are one
  switch, off by default, all in one grey.
- Follows the existing 5 / 20 / 60 / All range buttons for trades, but the price line always
  shows at least the last 60 sessions so the trend is visible early in the experiment.
- Below: a table of that stock's trades for the strategies switched on, newest first.

**Non-goals.** Intraday prices, candlesticks, new chart libraries.

**Constraints.** Read-only, like the rest of the dashboard. Reuse the existing chart, legend,
colour-slot and table code.

**Approaches considered.** (A) a Stocks section with a stock picker — chosen; best for
comparing models on one stock and reuses the existing chart and table. (B) per-stock charts
inside the Strategy section — comparing two models means flipping back and forth.
(C) a grid of 15 small charts — good overview, but too small to hover and no trade details.

**Calls made by Claude.** Unadjusted prices; the 60-session minimum; LLM + baselines on by
default; the table is capped at the newest 200 rows with a note.

**Left to the builder.** Exact marker size and spacing in line with the existing sections.
