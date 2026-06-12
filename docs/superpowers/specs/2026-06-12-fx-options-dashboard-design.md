# FX Options Dashboard — Design

**Date:** 2026-06-12 · **Status:** approved (UI layout, backend and smile
approach confirmed by Michael via in-session questions)

## Goal

A CV-quality web dashboard that prices FX options with Black–Scholes
(Garman–Kohlhagen form), visualises Greeks surfaces, runs Monte Carlo
simulations, solves implied vol, and backtests delta hedging on real FX
data. Free APIs only.

## Decisions

- **UI:** tabbed single-page app — Pricer | Greeks Surface | Monte Carlo |
  Implied Vol | Backtester | Vol Smile. Inputs left, charts right.
- **Backend:** Flask serving one template plus JSON endpoints
  (`/api/price`, `/api/greeks-surface`, `/api/monte-carlo`,
  `/api/implied-vol`, `/api/backtest`, `/api/smile`).
- **Frontend:** vanilla JS + Plotly.js (CDN), no framework.
- **Model:** Garman–Kohlhagen (domestic rate r_d, foreign rate r_f);
  reduces to vanilla Black–Scholes at r_f = 0. Rates/vol entered as % in
  the UI, decimals over the API.
- **Vol smile:** simulated via a parametric curve in log-moneyness
  (free APIs carry no FX option chains); IVs are backed out of the
  generated prices to demonstrate the smile round trip.
- **Backtest:** 2y daily closes via yfinance (CSV-cached, 1-day TTL);
  rolling short ATM calls (63-day tenor) priced at trailing 60-day
  realized vol, delta-hedged daily; P&L per the standard discrete-hedge
  identity. Rates ignored in hedge accounting for transparency.

## Modules

`black_scholes.py` (price, Greeks, implied vol via brentq),
`monte_carlo.py` (exact log-normal GBM steps), `data.py` (yfinance +
cache, injectable fetcher), `backtester.py` (realized vol + hedge loop),
`vol_smile.py`, `app.py`. Tests in `tests/` (pytest): Greeks vs finite
differences, MC within 3 SE of analytic, IV round trips, backtest
accounting identities, API contracts with Flask test client (network
mocked).

## Error handling

Domain validation raises ValueError → HTTP 400 with `{"error": msg}`;
yfinance failures → HTTP 502. Frontend shows errors inline per panel.
