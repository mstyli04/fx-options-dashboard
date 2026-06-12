"""Tests for data.py — historical FX data fetching with on-disk caching.

A fake fetcher is injected so the tests never touch the network.
"""

import time

import numpy as np
import pandas as pd
import pytest

from data import get_fx_history


def make_fake_fetcher(n_days=500):
    """Return (fetcher, call_log). The fetcher mimics yfinance closes."""
    calls = []

    def fetcher(pair: str, years: int) -> pd.Series:
        calls.append(pair)
        idx = pd.bdate_range(end="2026-06-11", periods=n_days)
        rng = np.random.default_rng(0)
        closes = 1.27 * np.exp(np.cumsum(rng.normal(0, 0.005, n_days)))
        return pd.Series(closes, index=idx, name="Close")

    return fetcher, calls


class TestGetFxHistory:
    def test_returns_series_of_closes(self, tmp_path):
        fetcher, _ = make_fake_fetcher()
        s = get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        assert isinstance(s, pd.Series)
        assert len(s) == 500
        assert (s > 0).all()
        assert isinstance(s.index, pd.DatetimeIndex)

    def test_second_call_served_from_cache(self, tmp_path):
        fetcher, calls = make_fake_fetcher()
        get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        assert len(calls) == 1

    def test_cached_data_round_trips_exactly_enough(self, tmp_path):
        fetcher, _ = make_fake_fetcher()
        first = get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        second = get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        pd.testing.assert_series_equal(first, second, check_freq=False)

    def test_stale_cache_triggers_refetch(self, tmp_path):
        fetcher, calls = make_fake_fetcher()
        get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher,
                       max_age_seconds=0.01)
        time.sleep(0.05)
        get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher,
                       max_age_seconds=0.01)
        assert len(calls) == 2

    def test_different_pairs_cached_separately(self, tmp_path):
        fetcher, calls = make_fake_fetcher()
        get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        get_fx_history("EURUSD=X", years=2, cache_dir=tmp_path, fetcher=fetcher)
        assert calls == ["GBPUSD=X", "EURUSD=X"]

    def test_empty_fetch_raises(self, tmp_path):
        def empty_fetcher(pair, years):
            return pd.Series(dtype=float)

        with pytest.raises(ValueError, match="[Nn]o data"):
            get_fx_history("GBPUSD=X", years=2, cache_dir=tmp_path,
                           fetcher=empty_fetcher)
