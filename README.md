# FX Options Dashboard

A web dashboard for pricing and risk-managing European FX options. It prices
with the **Garman–Kohlhagen** model (the FX form of Black–Scholes), renders
3D Greek surfaces, runs Monte Carlo simulations, solves implied volatility
with Brent's method, and backtests a daily delta-hedging strategy on real
GBPUSD history from Yahoo Finance.

Built with Python (Flask, NumPy, SciPy, pandas, yfinance) and a vanilla
HTML/CSS/JS frontend using Plotly.js. No paid APIs, no frontend framework.

## Features

| Tab | What it does |
| --- | --- |
| **Pricer** | Garman–Kohlhagen premium plus all five Greeks (Δ, Γ, ν, Θ, ρ), with the option value curve plotted against the expiry payoff. |
| **Greeks Surface** | Interactive 3D surfaces of delta and gamma over a spot × time-to-expiry grid. |
| **Monte Carlo** | Simulates GBM price paths, overlays them with the strike, shows the terminal price distribution, and compares the MC price estimate (± standard error) with the analytic price. Optional antithetic variates for variance reduction. |
| **Implied Vol** | Backs implied volatility out of a market price with Brent's method, and plots the price-vs-vol curve with the solved root marked. |
| **Backtester** | Fetches 2 years of daily FX closes (GBPUSD by default), repeatedly sells a 3-month ATM call priced at trailing realized vol, delta-hedges it daily, and plots cumulative P&L. |
| **Vol Smile** | Generates a simulated option chain from a parametric smile, prices it, then recovers implied vols from those prices — reproducing the classic smile/skew shape. (Simulated because free APIs carry no FX option chains.) |

## The maths

### Garman–Kohlhagen pricing

An FX option on spot rate `S` (domestic units per foreign unit) with strike
`K`, expiry `T`, domestic rate `r_d`, foreign rate `r_f` and volatility `σ`:

```
d1 = [ln(S/K) + (r_d − r_f + σ²/2)·T] / (σ·√T)
d2 = d1 − σ·√T

Call = S·e^(−r_f·T)·N(d1) − K·e^(−r_d·T)·N(d2)
Put  = K·e^(−r_d·T)·N(−d2) − S·e^(−r_f·T)·N(−d1)
```

The foreign rate plays the role a continuous dividend yield plays for
equities: holding foreign currency earns `r_f`. Setting `r_f = 0` recovers
the vanilla Black–Scholes model.

### Greeks

With `φ` the standard normal pdf:

```
Δ_call = e^(−r_f·T)·N(d1)              Δ_put = −e^(−r_f·T)·N(−d1)
Γ      = e^(−r_f·T)·φ(d1) / (S·σ·√T)   (same for calls and puts)
ν      = S·e^(−r_f·T)·φ(d1)·√T          (same for calls and puts)
Θ_call = −S·e^(−r_f·T)·φ(d1)·σ/(2√T) + r_f·S·e^(−r_f·T)·N(d1) − r_d·K·e^(−r_d·T)·N(d2)
ρ_call = K·T·e^(−r_d·T)·N(d2)           (sensitivity to the domestic rate)
```

The UI reports vega per 1 vol point, theta per calendar day, and rho per
1 rate point, matching trading conventions. The test suite validates every
analytic Greek against central finite differences of the price function.

### Monte Carlo

Under the domestic risk-neutral measure, `dS = (r_d − r_f)·S·dt + σ·S·dW`.
Paths use the exact log-normal step

```
S(t+Δt) = S(t)·exp[(r_d − r_f − σ²/2)·Δt + σ·√Δt·Z],   Z ~ N(0,1)
```

so the estimator is unbiased for any step count. The option price is the
discounted mean payoff `e^(−r_d·T)·E[max(±(S_T − K), 0)]`, with standard
error `e^(−r_d·T)·std(payoff)/√N`. The dashboard shows the estimate
converging to the analytic price.

**Antithetic variates** (optional toggle): half the paths reuse the negated
normal draws `−Z`, making mirrored payoff pairs negatively correlated. The
standard error is then computed over the pair means
`m_i = (payoff_i + payoff_i′)/2`, which captures the variance reduction —
typically a noticeably tighter error bar for the same path count.

### Implied volatility

Vega is strictly positive, so the price is monotone increasing in `σ` and
the implied vol is the unique root of `BS(σ) = market price`, found with
`scipy.optimize.brentq` on `[10⁻⁶, 5.0]`. Prices below intrinsic value are
rejected as arbitrage.

### Delta-hedging backtest

At the first date with enough history (and again at every expiry), the
strategy sells one at-the-money call with a 63-trading-day tenor, priced at
the trailing 60-day realized volatility, and holds `Δ` units of the foreign
currency against it, rebalancing daily. Daily P&L of the hedged position:

```
pnl(t+1) = −[V(t+1) − V(t)] + Δ(t)·[S(t+1) − S(t)]
```

This is the classic short-volatility trade: it profits when implied
volatility (here, trailing realized vol) exceeds subsequently realized
volatility, and the residual P&L noise is the hedging error from discrete
daily rebalancing. The chart overlays the **naked** (unhedged) short-call
P&L on the same axes, making the risk removed by the hedge directly
visible.

### Volatility smile (simulated)

Smile vols come from a parametric curve in log-moneyness
`x = ln(K/F)` around the forward `F = S·e^((r_d−r_f)·T)`:

```
σ(K) = atm_vol + skew·x + curvature·x²
```

A chain of calls is priced at `σ(K)`, then implied vols are backed out of
those prices — demonstrating that quoted market prices embed a smile that
flat-vol Black–Scholes cannot produce.

## Project structure

```
fx-options-dashboard/
├── app.py              Flask app + JSON API endpoints
├── black_scholes.py    Garman–Kohlhagen price, Greeks, implied vol (Brent)
├── monte_carlo.py      GBM path simulation + MC pricing with std errors
├── data.py             yfinance download with on-disk CSV caching
├── backtester.py       realized vol + daily delta-hedging backtest
├── vol_smile.py        parametric simulated smile + option chain generator
├── templates/index.html
├── static/css/style.css
├── static/js/main.js
├── tests/              69 pytest tests (pricing, Greeks vs finite
│                       differences, MC convergence, IV round-trips,
│                       backtest accounting identities, API contracts)
└── requirements.txt
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000
```

The backtester needs internet access for Yahoo Finance; downloads are cached
in `.cache/` for a day. Everything else runs fully offline.

## Tests

```bash
python -m pytest tests/ -v
```

Highlights: analytic Greeks are checked against finite differences rather
than hard-coded values; Monte Carlo prices must fall within 3 standard
errors of the analytic price; implied vol must round-trip through pricing
to 10⁻⁷; and the backtest must satisfy accounting identities (e.g. in a
flat market a short call collects exactly its premium).

## Disclaimer

Educational project. Not investment advice; the backtest ignores
transaction costs, bid/ask spreads and interest on hedge cash.
