"""Fewer candles than an indicator's window: no strategy may raise (2026-12-06).

A date range of a few days on a long interval gave the page fewer candles than the ATR window, and
`ta`'s `AverageTrueRange` raised `IndexError` from its seed: every strategy in the menu went down
with it. ADX needs two windows and Keltner the ATR's one. The guards live where the columns are
built (`indicators_extra.atr_ta`, `ExtraCache.adx`, `ExtraCache.keltner`): a short history gives
NaN columns, so a strategy simply has nothing to say.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ta.volatility import AverageTrueRange

from cryptofarm.trading import config, panels
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.indicators_extra import ExtraCache, atr_ta
from cryptofarm.trading.simulator import trading_analysis


def _candele(n: int, freq: str = "1D") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    apertura = np.r_[100.0, close[:-1]] if n else close
    return pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(apertura, close) * 1.003,
            "Low": np.minimum(apertura, close) * 0.997,
            "Close": close,
            "Volume": np.ones(n),
        },
        index=pd.date_range("2017-11-01", periods=n, freq=freq, name="Open time"),
    )


def test_the_atr_is_nan_below_its_window_and_tas_own_above() -> None:
    corte = _candele(31)
    assert atr_ta(corte["High"], corte["Low"], corte["Close"], 32).isna().all()
    lunghe = _candele(100)
    atteso = AverageTrueRange(lunghe["High"], lunghe["Low"], lunghe["Close"], window=32).average_true_range()
    pd.testing.assert_series_equal(atr_ta(lunghe["High"], lunghe["Low"], lunghe["Close"], 32), atteso)


@pytest.mark.parametrize("n", [0, 1, 5, 27])
def test_adx_and_keltner_are_nan_on_a_short_history(n: int) -> None:
    cache = ExtraCache(_candele(n))
    assert np.isnan(cache.adx(14)).all()
    alto, basso = cache.keltner(20, 28, 2.0)
    assert len(alto) == n and np.isnan(alto).all() and np.isnan(basso).all()


@pytest.mark.parametrize("con_psar", [True, False])
@pytest.mark.parametrize("n", [0, 1, 5])
def test_the_indicator_table_builds_on_a_short_history(n: int, con_psar: bool) -> None:
    tabella = add_technical_indicator(_candele(n), con_psar=con_psar, atr_window=32, ema_window=96)
    assert len(tabella) == n and tabella["Upper_Band"].isna().all()


@pytest.mark.parametrize("n", [1, 5, 31])
@pytest.mark.parametrize("strategia", [s for s in panels.STRATEGIE if s != config.AI_STRATEGY])
def test_every_strategy_runs_on_fewer_candles_than_its_windows(strategia: str, n: int) -> None:
    _, operazioni, _ = trading_analysis("BTCUSDT", "1d", 100, {}, strategia=strategia, market_data=_candele(n))
    assert len(operazioni) <= n
