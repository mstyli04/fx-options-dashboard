"""Tests for black_scholes.py — Garman-Kohlhagen pricing, Greeks, implied vol.

Analytic Greeks are validated against central finite differences of the
price function, so the tests don't just restate the implementation.
"""

import math

import pytest

from black_scholes import (
    bs_price,
    bs_greeks,
    implied_vol,
)

# Canonical textbook case (foreign rate 0 reduces GK to vanilla Black-Scholes):
# S=100, K=100, T=1, rd=5%, sigma=20%  ->  call 10.4506, put 5.5735
CANON = dict(spot=100.0, strike=100.0, t=1.0, rd=0.05, rf=0.0, vol=0.20)


class TestPrice:
    def test_known_call_value(self):
        assert bs_price(option_type="call", **CANON) == pytest.approx(10.4506, abs=1e-4)

    def test_known_put_value(self):
        assert bs_price(option_type="put", **CANON) == pytest.approx(5.5735, abs=1e-4)

    def test_put_call_parity_with_foreign_rate(self):
        # C - P = S e^{-rf T} - K e^{-rd T}
        params = dict(spot=1.27, strike=1.30, t=0.5, rd=0.045, rf=0.038, vol=0.09)
        c = bs_price(option_type="call", **params)
        p = bs_price(option_type="put", **params)
        lhs = c - p
        rhs = 1.27 * math.exp(-0.038 * 0.5) - 1.30 * math.exp(-0.045 * 0.5)
        assert lhs == pytest.approx(rhs, abs=1e-10)

    def test_zero_time_returns_intrinsic(self):
        assert bs_price(spot=110, strike=100, t=0.0, rd=0.05, rf=0.0, vol=0.2,
                        option_type="call") == pytest.approx(10.0)
        assert bs_price(spot=110, strike=100, t=0.0, rd=0.05, rf=0.0, vol=0.2,
                        option_type="put") == pytest.approx(0.0)

    def test_deep_itm_call_close_to_discounted_forward_minus_strike(self):
        # For S >> K the call converges to S e^{-rf T} - K e^{-rd T}
        c = bs_price(spot=300, strike=100, t=1.0, rd=0.05, rf=0.02, vol=0.2,
                     option_type="call")
        expected = 300 * math.exp(-0.02) - 100 * math.exp(-0.05)
        assert c == pytest.approx(expected, rel=1e-6)

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError):
            bs_price(option_type="straddle", **CANON)

    def test_negative_inputs_raise(self):
        bad = dict(CANON)
        bad["spot"] = -1.0
        with pytest.raises(ValueError):
            bs_price(option_type="call", **bad)


def _fd(param, option_type="call", h=1e-5, **params):
    """Central finite difference of bs_price w.r.t. one parameter."""
    up = dict(params)
    dn = dict(params)
    up[param] += h
    dn[param] -= h
    return (bs_price(option_type=option_type, **up)
            - bs_price(option_type=option_type, **dn)) / (2 * h)


class TestGreeks:
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_delta_matches_finite_difference(self, option_type):
        g = bs_greeks(option_type=option_type, **CANON)
        assert g["delta"] == pytest.approx(_fd("spot", option_type, **CANON), abs=1e-6)

    def test_gamma_matches_finite_difference(self):
        g = bs_greeks(option_type="call", **CANON)
        h = 1e-3
        up = dict(CANON); up["spot"] += h
        dn = dict(CANON); dn["spot"] -= h
        fd_gamma = (bs_greeks(option_type="call", **up)["delta"]
                    - bs_greeks(option_type="call", **dn)["delta"]) / (2 * h)
        assert g["gamma"] == pytest.approx(fd_gamma, abs=1e-6)

    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_vega_matches_finite_difference(self, option_type):
        g = bs_greeks(option_type=option_type, **CANON)
        assert g["vega"] == pytest.approx(_fd("vol", option_type, **CANON), abs=1e-5)

    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_theta_matches_finite_difference(self, option_type):
        # theta is dV/dt (calendar decay), i.e. -dV/dT
        g = bs_greeks(option_type=option_type, **CANON)
        assert g["theta"] == pytest.approx(-_fd("t", option_type, **CANON), abs=1e-5)

    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_rho_matches_finite_difference(self, option_type):
        g = bs_greeks(option_type=option_type, **CANON)
        assert g["rho"] == pytest.approx(_fd("rd", option_type, **CANON), abs=1e-5)

    def test_gamma_and_vega_identical_for_call_and_put(self):
        gc = bs_greeks(option_type="call", **CANON)
        gp = bs_greeks(option_type="put", **CANON)
        assert gc["gamma"] == pytest.approx(gp["gamma"], abs=1e-12)
        assert gc["vega"] == pytest.approx(gp["vega"], abs=1e-12)

    def test_call_delta_in_unit_interval(self):
        g = bs_greeks(option_type="call", **CANON)
        assert 0.0 < g["delta"] < 1.0


class TestImpliedVol:
    @pytest.mark.parametrize("true_vol", [0.05, 0.13, 0.40, 1.20])
    @pytest.mark.parametrize("option_type", ["call", "put"])
    def test_round_trip(self, true_vol, option_type):
        params = dict(spot=1.27, strike=1.25, t=0.75, rd=0.045, rf=0.02)
        price = bs_price(vol=true_vol, option_type=option_type, **params)
        iv = implied_vol(market_price=price, option_type=option_type, **params)
        assert iv == pytest.approx(true_vol, abs=1e-7)

    def test_price_below_intrinsic_raises(self):
        with pytest.raises(ValueError):
            implied_vol(market_price=0.001, spot=1.40, strike=1.20, t=0.5,
                        rd=0.04, rf=0.02, option_type="call")
