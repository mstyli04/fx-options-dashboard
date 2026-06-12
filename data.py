"""Historical FX data via yfinance, with a simple on-disk CSV cache.

Yahoo Finance quotes FX pairs as e.g. "GBPUSD=X" (USD per GBP) and
"EURUSD=X". Downloads are cached as CSV files so repeated dashboard
requests (and offline reuse within a day) don't hammer the API.
"""

from pathlib import Path
import time
from typing import Callable

import pandas as pd

DEFAULT_CACHE_DIR = Path(__file__).parent / ".cache"
ONE_DAY = 24 * 60 * 60


def _yfinance_fetcher(pair: str, years: int) -> pd.Series:
    """Download daily closes for an FX pair from Yahoo Finance.

    Args:
        pair: Yahoo ticker, e.g. "GBPUSD=X".
        years: Length of history to request.

    Returns:
        Series of daily closing rates indexed by date.
    """
    import yfinance as yf

    df = yf.download(pair, period=f"{years}y", interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance returns MultiIndex columns
        close = close.iloc[:, 0]
    close.name = "Close"
    return close.dropna()


def get_fx_history(pair: str, years: int = 2,
                   cache_dir: Path | str = DEFAULT_CACHE_DIR,
                   fetcher: Callable[[str, int], pd.Series] | None = None,
                   max_age_seconds: float = ONE_DAY) -> pd.Series:
    """Return daily closing rates for an FX pair, cached on disk.

    The cache is one CSV per (pair, years) combination; it is reused when
    younger than `max_age_seconds` (default one day) and refreshed
    otherwise.

    Args:
        pair: Yahoo ticker, e.g. "GBPUSD=X".
        years: Length of history in years.
        cache_dir: Directory for cache files (created if missing).
        fetcher: Optional replacement for the yfinance download, mainly
            for tests. Must accept (pair, years) and return a Series.
        max_age_seconds: Cache validity window.

    Returns:
        Series of positive daily closes with a DatetimeIndex.

    Raises:
        ValueError: If the fetch returns no data.
    """
    fetcher = fetcher or _yfinance_fetcher
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = pair.replace("=", "_").replace("/", "_")
    cache_file = cache_dir / f"{safe_name}_{years}y.csv"

    if cache_file.exists() and time.time() - cache_file.stat().st_mtime < max_age_seconds:
        cached = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return cached["Close"]

    series = fetcher(pair, years)
    if series is None or series.empty:
        raise ValueError(f"No data returned for {pair!r}")
    series = series.rename("Close")
    series.index.name = None
    series.to_frame().to_csv(cache_file)
    # Read back so cached and fresh calls return identically-typed data
    return pd.read_csv(cache_file, index_col=0, parse_dates=True)["Close"]
