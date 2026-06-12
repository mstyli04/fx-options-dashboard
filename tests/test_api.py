"""Tests for app.py — Flask JSON API endpoints (no network access needed)."""

import numpy as np
import pandas as pd
import pytest

from black_scholes import bs_price
import app as app_module


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


PRICE_PAYLOAD = {"spot": 1.27, "strike": 1.30, "t": 0.5, "rd": 0.045,
                 "rf": 0.038, "vol": 0.09, "option_type": "call"}


class TestIndex:
    def test_serves_dashboard_page(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"FX Options" in resp.data

    def test_every_tab_has_an_explainer_section(self, client):
        html = client.get("/").data.decode()
        # one collapsible methodology explainer per tab
        assert html.count('<details class="explain') == 6

    def test_accessibility_roles_present(self, client):
        html = client.get("/").data.decode()
        assert html.count('role="tab"') == 6
        assert html.count('role="tabpanel"') == 6
        # errors are announced to screen readers
        assert html.count('role="alert"') == 6


class TestPriceEndpoint:
    def test_returns_price_and_all_five_greeks(self, client):
        resp = client.post("/api/price", json=PRICE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.get_json()
        expected = bs_price(**PRICE_PAYLOAD)
        assert body["price"] == pytest.approx(expected, abs=1e-6)
        for greek in ("delta", "gamma", "vega", "theta", "rho"):
            assert greek in body["greeks"]

    def test_returns_value_curve_for_chart(self, client):
        body = client.post("/api/price", json=PRICE_PAYLOAD).get_json()
        curve = body["value_curve"]
        assert len(curve["spots"]) == len(curve["prices"]) > 10
        assert len(curve["payoffs"]) == len(curve["spots"])

    def test_vega_theta_rho_are_rescaled_for_display(self, client):
        # vega per 1% vol, theta per calendar day, rho per 1% rate
        body = client.post("/api/price", json=PRICE_PAYLOAD).get_json()
        from black_scholes import bs_greeks
        raw = bs_greeks(**PRICE_PAYLOAD)
        assert body["greeks"]["vega"] == pytest.approx(raw["vega"] / 100, abs=1e-6)
        assert body["greeks"]["theta"] == pytest.approx(raw["theta"] / 365, abs=1e-6)
        assert body["greeks"]["rho"] == pytest.approx(raw["rho"] / 100, abs=1e-6)

    def test_invalid_input_returns_400_with_message(self, client):
        bad = dict(PRICE_PAYLOAD, vol=-0.1)
        resp = client.post("/api/price", json=bad)
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_missing_field_returns_400(self, client):
        payload = dict(PRICE_PAYLOAD)
        del payload["strike"]
        resp = client.post("/api/price", json=payload)
        assert resp.status_code == 400


class TestGreeksSurfaceEndpoint:
    def test_returns_grids(self, client):
        resp = client.post("/api/greeks-surface", json={
            "strike": 1.30, "rd": 0.045, "rf": 0.038, "vol": 0.09,
            "option_type": "call"})
        assert resp.status_code == 200
        body = resp.get_json()
        n_spots, n_expiries = len(body["spots"]), len(body["expiries"])
        assert n_spots > 5 and n_expiries > 5
        assert len(body["delta"]) == n_expiries
        assert len(body["delta"][0]) == n_spots
        assert len(body["gamma"]) == n_expiries


class TestMonteCarloEndpoint:
    def test_returns_paths_and_price_comparison(self, client):
        resp = client.post("/api/monte-carlo", json=dict(
            PRICE_PAYLOAD, n_paths=2000, n_steps=50, seed=1))
        assert resp.status_code == 200
        body = resp.get_json()
        assert len(body["paths"]) <= 100  # display sample is capped
        assert len(body["paths"][0]) == 51
        assert len(body["terminal_prices"]) == 2000
        assert body["mc_price"] == pytest.approx(body["bs_price"],
                                                 abs=4 * body["std_error"])


class TestImpliedVolEndpoint:
    def test_round_trip(self, client):
        price = bs_price(**PRICE_PAYLOAD)
        payload = {k: v for k, v in PRICE_PAYLOAD.items() if k != "vol"}
        resp = client.post("/api/implied-vol", json=dict(payload, market_price=price))
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["implied_vol"] == pytest.approx(0.09, abs=1e-6)
        curve = body["price_curve"]
        assert len(curve["vols"]) == len(curve["prices"]) > 10

    def test_price_below_intrinsic_returns_400(self, client):
        # ITM call (intrinsic ~0.20) quoted at 0.001 has no implied vol
        resp = client.post("/api/implied-vol", json={
            "market_price": 0.001, "spot": 1.40, "strike": 1.20, "t": 0.5,
            "rd": 0.045, "rf": 0.038, "option_type": "call"})
        assert resp.status_code == 400


class TestSmileEndpoint:
    def test_returns_smile_and_recovered_ivs(self, client):
        resp = client.post("/api/smile", json={
            "spot": 1.27, "t": 0.5, "rd": 0.045, "rf": 0.038,
            "atm_vol": 0.09, "skew": -0.02, "curvature": 0.35})
        assert resp.status_code == 200
        body = resp.get_json()
        assert len(body["strikes"]) == len(body["implied_vols"])
        np.testing.assert_allclose(body["implied_vols"], body["smile_vols"],
                                   atol=1e-4)


class TestBacktestEndpoint:
    def test_runs_on_injected_history(self, client, monkeypatch):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range(end="2026-06-11", periods=520)
        series = pd.Series(1.27 * np.exp(np.cumsum(rng.normal(0, 0.005, 520))),
                           index=idx, name="Close")
        monkeypatch.setattr(app_module, "get_fx_history",
                            lambda pair, years=2: series)
        resp = client.post("/api/backtest", json={"pair": "GBPUSD=X"})
        assert resp.status_code == 200
        body = resp.get_json()
        assert len(body["dates"]) == len(body["cumulative_pnl"])
        assert body["trades"]
        # Naked short-call P&L is returned alongside for comparison
        assert len(body["naked_cumulative_pnl"]) == len(body["cumulative_pnl"])

    def test_fetch_failure_returns_502(self, client, monkeypatch):
        def boom(pair, years=2):
            raise ValueError("No data returned for 'GBPUSD=X'")

        monkeypatch.setattr(app_module, "get_fx_history", boom)
        resp = client.post("/api/backtest", json={"pair": "GBPUSD=X"})
        assert resp.status_code == 502
        assert "error" in resp.get_json()
