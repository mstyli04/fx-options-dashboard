"""Tests for backtester.py — daily delta-hedging of short ATM calls.

All tests run on synthetic price series, so they are deterministic and
need no network access.
"""

import math

import numpy as np
import pandas as pd
import pytest

from backtester import realized_vol, backtest_delta_hedge


def make_series(values):
    idx = pd.bdate_range(start="2024-01-01", periods=len(values))
    return pd.Series(values, index=idx, name="Close")


def make_gbm_series(n=520, vol=0.10, seed=11):
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    rets = (-0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * rng.standard_normal(n - 1)
    prices = 1.27 * np.exp(np.concatenate([[0.0], np.cumsum(rets)]))
    return make_series(prices)


class TestRealizedVol:
    def test_constant_series_has_zero_vol(self):
        s = make_series([1.27] * 100)
        assert realized_vol(s, window=60).iloc[-1] == pytest.approx(0.0, abs=1e-12)

    def test_recovers_gbm_volatility_roughly(self):
        s = make_gbm_series(n=2000, vol=0.10, seed=3)
        rv = realized_vol(s, window=250).iloc[-1]
        assert rv == pytest.approx(0.10, rel=0.2)

    def test_is_annualised(self):
        # Daily log-return std sigma_d should scale by sqrt(252)
        s = make_gbm_series(n=300, vol=0.10, seed=5)
        log_rets = np.log(s / s.shift(1)).dropna()
        manual = log_rets.iloc[-60:].std(ddof=1) * math.sqrt(252)
        assert realized_vol(s, window=60).iloc[-1] == pytest.approx(manual, rel=1e-9)


class TestBacktestDeltaHedge:
    def test_output_structure(self):
        s = make_gbm_series()
        result = backtest_delta_hedge(s, tenor_days=63, vol_window=60)
        n = len(result["dates"])
        assert n > 0
        assert len(result["spot"]) == n
        assert len(result["daily_pnl"]) == n
        assert len(result["cumulative_pnl"]) == n
        assert len(result["trades"]) >= 1
        first_trade = result["trades"][0]
        assert {"start", "expiry", "strike", "vol", "premium"} <= set(first_trade)

    def test_cumulative_is_cumsum_of_daily(self):
        s = make_gbm_series()
        result = backtest_delta_hedge(s, tenor_days=63, vol_window=60)
        np.testing.assert_allclose(result["cumulative_pnl"],
                                   np.cumsum(result["daily_pnl"]), atol=1e-12)

    def test_flat_market_short_call_collects_full_premium(self):
        # If spot never moves, every ATM call expires worthless and the
        # hedge never trades P&L, so total P&L = sum of premia received.
        s = make_series([1.27] * 400)
        result = backtest_delta_hedge(s, tenor_days=63, vol_window=60,
                                      vol_override=0.10)
        total_premium = sum(tr["premium"] for tr in result["trades"])
        assert result["cumulative_pnl"][-1] == pytest.approx(total_premium, abs=1e-10)

    def test_hedging_reduces_pnl_volatility(self):
        # The point of delta hedging: hedged daily P&L is much less volatile
        # than a naked short call position on the same path.
        s = make_gbm_series(n=520, vol=0.10, seed=21)
        hedged = backtest_delta_hedge(s, tenor_days=63, vol_window=60, hedged=True)
        naked = backtest_delta_hedge(s, tenor_days=63, vol_window=60, hedged=False)
        assert np.std(hedged["daily_pnl"]) < 0.5 * np.std(naked["daily_pnl"])

    def test_series_too_short_raises(self):
        s = make_series([1.27] * 50)
        with pytest.raises(ValueError, match="[Tt]oo short|[Nn]ot enough"):
            backtest_delta_hedge(s, tenor_days=63, vol_window=60)
