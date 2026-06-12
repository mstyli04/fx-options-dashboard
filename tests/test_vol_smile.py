"""Tests for vol_smile.py — parametric simulated FX volatility smile."""

import math

import numpy as np
import pytest

from black_scholes import implied_vol
from vol_smile import smile_vol, generate_smile_chain

PARAMS = dict(spot=1.27, t=0.5, rd=0.045, rf=0.038)
SMILE = dict(atm_vol=0.09, skew=-0.02, curvature=0.35)


class TestSmileVol:
    def test_atm_strike_returns_atm_vol(self):
        forward = PARAMS["spot"] * math.exp((PARAMS["rd"] - PARAMS["rf"]) * PARAMS["t"])
        vol = smile_vol(strike=forward, **PARAMS, **SMILE)
        assert vol == pytest.approx(SMILE["atm_vol"], abs=1e-12)

    def test_positive_curvature_lifts_the_wings(self):
        forward = PARAMS["spot"] * math.exp((PARAMS["rd"] - PARAMS["rf"]) * PARAMS["t"])
        atm = smile_vol(strike=forward, **PARAMS, **SMILE)
        low_wing = smile_vol(strike=forward * 0.85, **PARAMS, **SMILE)
        high_wing = smile_vol(strike=forward * 1.15, **PARAMS, **SMILE)
        assert low_wing > atm
        assert high_wing > atm

    def test_negative_skew_tilts_smile_down_to_the_right(self):
        # With skew < 0 and no curvature, higher strikes get lower vol
        forward = PARAMS["spot"] * math.exp((PARAMS["rd"] - PARAMS["rf"]) * PARAMS["t"])
        lo = smile_vol(strike=forward * 0.95, atm_vol=0.09, skew=-0.02, curvature=0.0,
                       **PARAMS)
        hi = smile_vol(strike=forward * 1.05, atm_vol=0.09, skew=-0.02, curvature=0.0,
                       **PARAMS)
        assert lo > hi

    def test_vol_always_positive_even_in_far_wings(self):
        vol = smile_vol(strike=PARAMS["spot"] * 3.0, atm_vol=0.05, skew=-0.5,
                        curvature=0.0, **PARAMS)
        assert vol > 0


class TestGenerateSmileChain:
    def test_chain_structure(self):
        chain = generate_smile_chain(n_strikes=11, **PARAMS, **SMILE)
        assert len(chain["strikes"]) == 11
        assert len(chain["smile_vols"]) == 11
        assert len(chain["market_prices"]) == 11
        assert list(chain["strikes"]) == sorted(chain["strikes"])

    def test_implied_vol_round_trip_recovers_smile(self):
        # Backing IVs out of the generated prices must reproduce the smile,
        # which is exactly what the dashboard tab demonstrates.
        chain = generate_smile_chain(n_strikes=9, **PARAMS, **SMILE)
        for strike, price, vol in zip(chain["strikes"], chain["market_prices"],
                                      chain["smile_vols"]):
            iv = implied_vol(market_price=price, strike=strike,
                             option_type="call", **PARAMS)
            assert iv == pytest.approx(vol, abs=1e-6)
