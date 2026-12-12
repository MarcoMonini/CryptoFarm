"""No test reaches the exchange for BTC's daily candles.

«ATR Bands» on the page has G and the Turtle hold on by default (2026-12-06), so every run of it asks
the exchange for BTC's daily bar (`simulator.giornaliere_filtri`). Here that request gets a fake BTC
instead: a rise with a 30-day swing, so G stays open and the Turtle turns on and off, and trades
close. A test that wants another answer patches the same names again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def btc_giornaliero_finto(asset: str, interval: str, start_date: str, end_date: str) -> tuple:
    if (asset, interval) != ("BTCUSDT", "1d"):
        raise RuntimeError(f"tests do not reach the exchange ({asset} {interval})")
    giorni = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="1D", name="Open time")
    t = np.arange(len(giorni))
    close = 20_000 * 1.003**t * (1 + 0.08 * np.sin(2 * np.pi * t / 30))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=giorni), 0


@pytest.fixture(autouse=True)
def _btc_giornaliero_senza_rete(monkeypatch) -> None:
    # Both names: the page run by AppTest imports it from `market_data` afresh, while a test that
    # imported `simulator` holds the name bound at that import.
    monkeypatch.setattr("cryptofarm.trading.market_data.get_market_data_between_dates", btc_giornaliero_finto)
    monkeypatch.setattr("cryptofarm.trading.simulator.get_market_data_between_dates", btc_giornaliero_finto)
