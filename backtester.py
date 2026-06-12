"""Delta-hedging backtest on historical FX rates.

Strategy: repeatedly sell an at-the-money call with a fixed tenor and
delta-hedge it daily until expiry, then roll into the next one. This is the
classic short-volatility trade: it profits when implied volatility (here,
the trailing realized vol used to price the option) exceeds the volatility
subsequently realized.

Daily mark-to-market P&L of the hedged short call between days i and i+1:

    pnl_{i+1} = -(V_{i+1} - V_i) + delta_i * (S_{i+1} - S_i)

where V is the Garman-Kohlhagen value of the call with the remaining time
to expiry and delta_i is its delta at day i (the hedge held overnight).
Summed over an episode this telescopes to

    total = premium - payoff + sum_i delta_i * (S_{i+1} - S_i)

Interest on the hedge cash account is ignored (rd = rf = 0 by default),
which keeps the accounting transparent for a teaching backtest.
"""

import math

import numpy as np
import pandas as pd

from black_scholes import bs_price, bs_greeks

TRADING_DAYS = 252
_MIN_VOL = 0.01


def realized_vol(prices: pd.Series, window: int) -> pd.Series:
    """Trailing annualised realized volatility of daily log returns.

        sigma_t = std(ln(S_k / S_{k-1}), k in last `window` days) * sqrt(252)

    Args:
        prices: Daily price series.
        window: Lookback length in trading days.

    Returns:
        Series of annualised vols (NaN until `window` returns exist).
    """
    log_rets = np.log(prices / prices.shift(1))
    return log_rets.rolling(window).std(ddof=1) * math.sqrt(TRADING_DAYS)


def backtest_delta_hedge(prices: pd.Series, tenor_days: int = 63,
                         vol_window: int = 60, rd: float = 0.0, rf: float = 0.0,
                         vol_override: float | None = None,
                         hedged: bool = True) -> dict:
    """Backtest daily delta hedging of rolling short ATM calls.

    At the first day with `vol_window` returns of history, and again at each
    expiry, sell one ATM call (strike = spot) with `tenor_days` to expiry,
    priced at the trailing realized vol (or `vol_override`). Each day until
    expiry, re-mark the option and apply the hedge P&L:

        pnl_{i+1} = -(V_{i+1} - V_i) + delta_i * (S_{i+1} - S_i)

    With hedged=False the delta term is dropped (naked short call), which
    is useful for showing how much risk the hedge removes.

    Args:
        prices: Daily close series with a DatetimeIndex.
        tenor_days: Option life in trading days (63 ~ one quarter).
        vol_window: Lookback for the pricing vol, in trading days.
        rd, rf: Domestic/foreign rates used in pricing (default 0).
        vol_override: Fixed pricing vol instead of trailing realized vol.
        hedged: Whether to hold the delta hedge.

    Returns:
        Dict with parallel lists over the backtest window:
            "dates": ISO date strings,
            "spot": closing rates,
            "daily_pnl", "cumulative_pnl": P&L per day and running total,
        plus "trades": one dict per episode
            {"start", "expiry", "strike", "vol", "premium"}.

    Raises:
        ValueError: If the series is too short for one full episode.
    """
    if len(prices) < vol_window + tenor_days + 1:
        raise ValueError(
            f"Series too short: need at least {vol_window + tenor_days + 1} "
            f"observations, got {len(prices)}"
        )

    vols = realized_vol(prices, vol_window)
    spots = prices.to_numpy(dtype=float)
    n = len(prices)

    daily_pnl = np.zeros(n)
    trades = []

    start = vol_window  # first day with a full vol estimate
    while start + 1 < n:
        expiry = min(start + tenor_days, n - 1)
        strike = spots[start]
        vol = vol_override if vol_override is not None else max(
            float(vols.iloc[start]), _MIN_VOL)
        tenor_years = (expiry - start) / TRADING_DAYS

        premium = bs_price(spots[start], strike, tenor_years, rd, rf, vol, "call")
        trades.append({
            "start": prices.index[start].date().isoformat(),
            "expiry": prices.index[expiry].date().isoformat(),
            "strike": strike,
            "vol": vol,
            "premium": premium,
        })

        value = premium
        for i in range(start, expiry):
            t_remaining = (expiry - i) / TRADING_DAYS
            delta = (bs_greeks(spots[i], strike, t_remaining, rd, rf, vol,
                               "call")["delta"] if hedged else 0.0)
            t_next = (expiry - (i + 1)) / TRADING_DAYS
            if t_next == 0:
                next_value = max(spots[i + 1] - strike, 0.0)
            else:
                next_value = bs_price(spots[i + 1], strike, t_next, rd, rf,
                                      vol, "call")
            daily_pnl[i + 1] = -(next_value - value) + delta * (spots[i + 1] - spots[i])
            value = next_value

        start = expiry

    window = slice(vol_window, n)
    pnl = daily_pnl[window]
    return {
        "dates": [d.date().isoformat() for d in prices.index[window]],
        "spot": spots[window].tolist(),
        "daily_pnl": pnl.tolist(),
        "cumulative_pnl": np.cumsum(pnl).tolist(),
        "trades": trades,
    }
