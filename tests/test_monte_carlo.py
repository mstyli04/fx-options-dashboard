"""Tests for monte_carlo.py — GBM path simulation and MC option pricing."""

import math

import numpy as np
import pytest

from black_scholes import bs_price
from monte_carlo import simulate_gbm_paths, mc_option_price

PARAMS = dict(spot=1.27, t=0.5, rd=0.045, rf=0.038, vol=0.09)


class TestSimulatePaths:
    def test_shape_and_initial_value(self):
        paths = simulate_gbm_paths(n_paths=50, n_steps=100, seed=1, **PARAMS)
        assert paths.shape == (50, 101)
        assert np.allclose(paths[:, 0], PARAMS["spot"])

    def test_all_prices_positive(self):
        paths = simulate_gbm_paths(n_paths=200, n_steps=50, seed=2, **PARAMS)
        assert (paths > 0).all()

    def test_terminal_mean_matches_risk_neutral_forward(self):
        # E[S_T] = S0 * exp((rd - rf) * T) under the risk-neutral measure
        paths = simulate_gbm_paths(n_paths=200_000, n_steps=1, seed=3, **PARAMS)
        terminal = paths[:, -1]
        expected = PARAMS["spot"] * math.exp((PARAMS["rd"] - PARAMS["rf"]) * PARAMS["t"])
        se = terminal.std(ddof=1) / math.sqrt(len(terminal))
        assert abs(terminal.mean() - expected) < 3 * se

    def test_seed_reproducibility(self):
        a = simulate_gbm_paths(n_paths=10, n_steps=10, seed=42, **PARAMS)
        b = simulate_gbm_paths(n_paths=10, n_steps=10, seed=42, **PARAMS)
        assert np.array_equal(a, b)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            simulate_gbm_paths(n_paths=0, n_steps=10, seed=1, **PARAMS)
        with pytest.raises(ValueError):
            simulate_gbm_paths(n_paths=10, n_steps=0, seed=1, **PARAMS)


class TestMcOptionPrice:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_converges_to_black_scholes(self, option_type):
        result = mc_option_price(strike=1.30, option_type=option_type,
                                 n_paths=200_000, n_steps=1, seed=7, **PARAMS)
        analytic = bs_price(strike=1.30, option_type=option_type, **PARAMS)
        assert abs(result["price"] - analytic) < 3 * result["std_error"]

    def test_returns_terminal_prices(self):
        result = mc_option_price(strike=1.30, option_type="call",
                                 n_paths=1000, n_steps=10, seed=7, **PARAMS)
        assert len(result["terminal_prices"]) == 1000

    def test_std_error_shrinks_with_more_paths(self):
        small = mc_option_price(strike=1.30, option_type="call",
                                n_paths=1_000, n_steps=1, seed=7, **PARAMS)
        large = mc_option_price(strike=1.30, option_type="call",
                                n_paths=100_000, n_steps=1, seed=7, **PARAMS)
        assert large["std_error"] < small["std_error"]


class TestAntitheticVariates:
    def test_paths_come_in_mirrored_pairs(self):
        # Path i and path i + n/2 must use negated normal draws, so their
        # log-returns are exact mirrors.
        paths = simulate_gbm_paths(n_paths=8, n_steps=5, seed=4,
                                   antithetic=True, **PARAMS)
        log_ret = np.diff(np.log(paths), axis=1)
        drift = ((PARAMS["rd"] - PARAMS["rf"] - 0.5 * PARAMS["vol"] ** 2)
                 * PARAMS["t"] / 5)
        np.testing.assert_allclose(log_ret[:4] - drift, -(log_ret[4:] - drift),
                                   atol=1e-12)

    def test_shape_preserved_for_odd_path_count(self):
        paths = simulate_gbm_paths(n_paths=7, n_steps=3, seed=4,
                                   antithetic=True, **PARAMS)
        assert paths.shape == (7, 4)

    def test_reduces_standard_error(self):
        plain = mc_option_price(strike=1.30, option_type="call",
                                n_paths=50_000, n_steps=1, seed=9, **PARAMS)
        anti = mc_option_price(strike=1.30, option_type="call",
                               n_paths=50_000, n_steps=1, seed=9,
                               antithetic=True, **PARAMS)
        assert anti["std_error"] < plain["std_error"]

    def test_price_still_converges_to_black_scholes(self):
        result = mc_option_price(strike=1.30, option_type="call",
                                 n_paths=200_000, n_steps=1, seed=10,
                                 antithetic=True, **PARAMS)
        analytic = bs_price(strike=1.30, option_type="call", **PARAMS)
        assert abs(result["price"] - analytic) < 3 * result["std_error"]
