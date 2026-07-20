"""Flask app exposing the FX options dashboard and its JSON API.

Routes:
    GET  /                   dashboard page
    POST /api/price          Garman-Kohlhagen price + Greeks
    POST /api/greeks-surface delta/gamma grids over spot x expiry
    POST /api/monte-carlo    GBM paths, terminal distribution, MC vs BS price
    POST /api/implied-vol    implied vol from a market price (Brent)
    POST /api/backtest       delta-hedging backtest on real FX history
    POST /api/smile          simulated volatility smile + recovered IVs

All endpoints accept and return JSON. Validation failures return 400 with
{"error": message}; upstream data failures return 502.
"""

import numpy as np
from flask import Flask, jsonify, render_template, request

from backtester import backtest_delta_hedge, realized_vol
from black_scholes import bs_greeks, bs_price, implied_vol
from data import get_fx_history
from monte_carlo import mc_option_price, simulate_gbm_paths
from vol_smile import generate_smile_chain

app = Flask(__name__)

MAX_DISPLAY_PATHS = 100
MAX_MC_PATHS = 500_000


def _require(payload: dict, *fields: str) -> list[float | str]:
    """Extract required fields from a JSON payload.

    Numeric strings are coerced to float; "option_type" is kept as a string.

    Raises:
        ValueError: If a field is missing or not interpretable.
    """
    if payload is None:
        raise ValueError("request body must be JSON")
    values = []
    for f in fields:
        if f not in payload:
            raise ValueError(f"missing required field {f!r}")
        v = payload[f]
        if f == "option_type":
            values.append(str(v))
        else:
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                raise ValueError(f"field {f!r} must be numeric, got {v!r}")
    return values


@app.errorhandler(ValueError)
def handle_value_error(exc):
    """Map domain validation errors to HTTP 400 responses."""
    return jsonify({"error": str(exc)}), 400


@app.route("/")
def index():
    """Serve the single-page dashboard."""
    return render_template("index.html")


@app.route("/api/price", methods=["POST"])
def api_price():
    """Price an option and return display-scaled Greeks.

    Greeks are rescaled to trading conventions: vega per 1 vol point,
    theta per calendar day, rho per 1 rate point.
    """
    spot, strike, t, rd, rf, vol, option_type = _require(
        request.get_json(silent=True),
        "spot", "strike", "t", "rd", "rf", "vol", "option_type")
    price = bs_price(spot, strike, t, rd, rf, vol, option_type)
    g = bs_greeks(spot, strike, t, rd, rf, vol, option_type)
    curve_spots = np.linspace(min(spot, strike) * 0.8, max(spot, strike) * 1.2, 60)
    sign = 1.0 if option_type == "call" else -1.0
    return jsonify({
        "price": round(price, 6),
        "value_curve": {
            "spots": [round(s, 5) for s in curve_spots],
            "prices": [round(bs_price(s, strike, t, rd, rf, vol, option_type), 6)
                       for s in curve_spots],
            "payoffs": [round(max(sign * (s - strike), 0.0), 6)
                        for s in curve_spots],
        },
        "greeks": {
            "delta": round(g["delta"], 4),
            "gamma": round(g["gamma"], 4),
            "vega": round(g["vega"] / 100, 6),    # per 1% vol move
            "theta": round(g["theta"] / 365, 6),  # per calendar day
            "rho": round(g["rho"] / 100, 6),      # per 1% rate move
        },
    })


@app.route("/api/greeks-surface", methods=["POST"])
def api_greeks_surface():
    """Delta and gamma surfaces over a spot x time-to-expiry grid.

    Spot spans +/-25% of the strike (or a caller-supplied range), expiry
    spans one week to one year. Rows are expiries, columns are spots,
    matching Plotly's surface z[y][x] convention.
    """
    payload = request.get_json(silent=True)
    strike, rd, rf, vol, option_type = _require(
        payload, "strike", "rd", "rf", "vol", "option_type")
    spot_min = float(payload.get("spot_min", strike * 0.75))
    spot_max = float(payload.get("spot_max", strike * 1.25))
    if not 0 < spot_min < spot_max:
        raise ValueError("require 0 < spot_min < spot_max")

    spots = np.linspace(spot_min, spot_max, 41)
    expiries = np.linspace(1 / 52, 1.0, 30)
    delta = [[round(bs_greeks(s, strike, t, rd, rf, vol, option_type)["delta"], 4)
              for s in spots] for t in expiries]
    gamma = [[round(bs_greeks(s, strike, t, rd, rf, vol, option_type)["gamma"], 4)
              for s in spots] for t in expiries]
    return jsonify({
        "spots": [round(s, 5) for s in spots],
        "expiries": [round(t, 4) for t in expiries],
        "delta": delta,
        "gamma": gamma,
    })


@app.route("/api/monte-carlo", methods=["POST"])
def api_monte_carlo():
    """Simulate GBM paths and compare the MC price with Black-Scholes.

    Returns a display sample of at most MAX_DISPLAY_PATHS paths, all
    terminal prices (for the histogram), and the MC estimate with its
    standard error alongside the analytic price.
    """
    payload = request.get_json(silent=True)
    spot, strike, t, rd, rf, vol, option_type = _require(
        payload, "spot", "strike", "t", "rd", "rf", "vol", "option_type")
    n_paths = int(payload.get("n_paths", 5000))
    n_steps = int(payload.get("n_steps", 100))
    antithetic = bool(payload.get("antithetic", False))
    seed = payload.get("seed")
    seed = int(seed) if seed is not None else None
    if not 1 <= n_paths <= MAX_MC_PATHS:
        raise ValueError(f"n_paths must be between 1 and {MAX_MC_PATHS}")
    if not 1 <= n_steps <= 1000:
        raise ValueError("n_steps must be between 1 and 1000")

    result = mc_option_price(spot, strike, t, rd, rf, vol, option_type,
                             n_paths, n_steps, seed, antithetic=antithetic)
    # Re-simulate just the display sample with the same seed so the chart
    # shows genuine paths without serialising all of them.
    display = simulate_gbm_paths(spot, t, rd, rf, vol,
                                 min(n_paths, MAX_DISPLAY_PATHS), n_steps, seed)
    times = np.linspace(0, t, n_steps + 1)
    return jsonify({
        "times": [round(x, 6) for x in times],
        "paths": np.round(display, 6).tolist(),
        "terminal_prices": np.round(result["terminal_prices"], 6).tolist(),
        "mc_price": round(result["price"], 6),
        "std_error": round(result["std_error"], 8),
        "bs_price": round(bs_price(spot, strike, t, rd, rf, vol, option_type), 6),
    })


@app.route("/api/implied-vol", methods=["POST"])
def api_implied_vol():
    """Back out implied volatility from a market price via Brent's method."""
    market_price, spot, strike, t, rd, rf, option_type = _require(
        request.get_json(silent=True),
        "market_price", "spot", "strike", "t", "rd", "rf", "option_type")
    iv = implied_vol(market_price, spot, strike, t, rd, rf, option_type)
    curve_vols = np.linspace(max(iv * 0.2, 1e-3), iv * 2.5, 60)
    return jsonify({
        "implied_vol": round(iv, 6),
        "implied_vol_pct": round(iv * 100, 4),
        "price_curve": {
            "vols": [round(v, 6) for v in curve_vols],
            "prices": [round(bs_price(spot, strike, t, rd, rf, v, option_type), 6)
                       for v in curve_vols],
        },
    })


@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    """Run the delta-hedging backtest on real historical FX data."""
    payload = request.get_json(silent=True) or {}
    pair = str(payload.get("pair", "GBPUSD=X"))
    years = int(payload.get("years", 2))
    tenor_days = int(payload.get("tenor_days", 63))
    vol_window = int(payload.get("vol_window", 60))
    if not 1 <= years <= 10:
        raise ValueError("years must be between 1 and 10")
    if not 5 <= tenor_days <= 252:
        raise ValueError("tenor_days must be between 5 and 252")
    if not 10 <= vol_window <= 252:
        raise ValueError("vol_window must be between 10 and 252")

    try:
        prices = get_fx_history(pair, years=years)
    except Exception as exc:
        return jsonify({"error": f"could not fetch {pair}: {exc}"}), 502

    result = backtest_delta_hedge(prices, tenor_days=tenor_days,
                                  vol_window=vol_window)
    naked = backtest_delta_hedge(prices, tenor_days=tenor_days,
                                 vol_window=vol_window, hedged=False)
    result["naked_cumulative_pnl"] = [round(p, 6)
                                      for p in naked["cumulative_pnl"]]
    rv = realized_vol(prices, vol_window).iloc[vol_window:]
    result["realized_vol"] = [round(v, 4) if np.isfinite(v) else None
                              for v in rv]
    result["pair"] = pair
    result["spot"] = [round(s, 5) for s in result["spot"]]
    result["daily_pnl"] = [round(p, 6) for p in result["daily_pnl"]]
    result["cumulative_pnl"] = [round(p, 6) for p in result["cumulative_pnl"]]
    for trade in result["trades"]:
        trade["strike"] = round(trade["strike"], 5)
        trade["vol"] = round(trade["vol"], 4)
        trade["premium"] = round(trade["premium"], 6)
    return jsonify(result)


@app.route("/api/smile", methods=["POST"])
def api_smile():
    """Simulated volatility smile: price a chain, recover IVs, return both."""
    spot, t, rd, rf, atm_vol, skew, curvature = _require(
        request.get_json(silent=True),
        "spot", "t", "rd", "rf", "atm_vol", "skew", "curvature")
    chain = generate_smile_chain(spot, t, rd, rf, atm_vol, skew, curvature)
    ivs = [implied_vol(p, spot, k, t, rd, rf, "call")
           for k, p in zip(chain["strikes"], chain["market_prices"])]
    return jsonify({
        "strikes": [round(k, 5) for k in chain["strikes"]],
        "smile_vols": [round(v, 6) for v in chain["smile_vols"]],
        "market_prices": [round(p, 6) for p in chain["market_prices"]],
        "implied_vols": [round(v, 6) for v in ivs],
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000)
