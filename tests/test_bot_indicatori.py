"""The bot's indicators against the backtest's own (`.claude/docs/live-bot-okx.md` §3.1, §3.10).

The bot never imports `cryptofarm`, so the bands, the stop level, G and the Turtle are written twice.
These tests are what keeps the two copies one rule: the same candles must give the same numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.data.klines import resample_klines
from cryptofarm.trading.config import ATR_BANDS_BASE
from cryptofarm.trading.exit_conditions import bandiera_turtle, gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.strategies import _StopDifensivo
from tests.test_batch_backtest import _candele

# The CI's test job installs `bot/`; the project's dev image does not, and skips these.
indicatori = pytest.importorskip("okxbot.indicatori")

BASE = ATR_BANDS_BASE["15m"]


@pytest.fixture(scope="module")
def candele() -> pd.DataFrame:
    return _candele(giorni=260)


def test_the_parameters_are_the_backtest_baseline() -> None:
    assert (indicatori.KAMA_FINESTRA, indicatori.KAMA_POW1, indicatori.KAMA_POW2) == (
        BASE["EMA_SHORT"],
        BASE["KAMA_POW1"],
        BASE["KAMA_POW2"],
    )
    assert (indicatori.ATR_FINESTRA, indicatori.ATR_MOLTIPLICATORE) == (BASE["ATR_WINDOW"], BASE["ATR_MULTIPLIER"])


def test_bands_and_stop_level_equal_the_backtest(candele: pd.DataFrame) -> None:
    atteso = add_technical_indicator(
        candele,
        con_psar=False,
        ema_window=BASE["EMA_SHORT"],
        atr_window=BASE["ATR_WINDOW"],
        atr_multiplier=BASE["ATR_MULTIPLIER"],
        kama_pow1=BASE["KAMA_POW1"],
        kama_pow2=BASE["KAMA_POW2"],
    )
    letto = indicatori.bande(candele)
    for colonna in ("KAMA", "ATR", "Lower_Band", "Upper_Band"):
        np.testing.assert_allclose(
            letto[colonna].to_numpy(float), atteso[colonna].to_numpy(float), rtol=0, atol=1e-9, equal_nan=True
        )
    guardia = _StopDifensivo(atteso, "atr", indicatori.STOP_ATR)
    np.testing.assert_allclose(letto["Livello_stop"].to_numpy(float), guardia.livello_atr, equal_nan=True)


def test_g_and_turtle_equal_the_backtest(candele: pd.DataFrame) -> None:
    giornaliere = resample_klines(candele, "1d")
    g, turtle = indicatori.filtri(giornaliere, candele.index)
    assert np.array_equal(g, gate_orso(candele.index, giornaliere))
    assert np.array_equal(turtle, bandiera_turtle(candele.index, giornaliere))
    # The synthetic market switches both, so the equality is not two arrays of zeros.
    assert 0 < g.mean() < 1 and 0 < turtle.mean() < 1


def test_a_daily_bar_is_read_only_after_it_closes() -> None:
    """The day's last 15m bar reads yesterday's close; midnight reads the day just closed."""
    giorni = pd.date_range("2024-01-01", periods=3, freq="1D")
    serie = pd.Series([True, False, True], index=giorni)
    aperture = pd.DatetimeIndex(["2024-01-01 23:45", "2024-01-02 00:00", "2024-01-02 23:45", "2024-01-03 00:00"])
    assert list(indicatori.leggi_alle_aperture(serie, aperture)) == [False, True, True, False]


def test_short_series_do_not_raise() -> None:
    corte = _candele(giorni=1).iloc[:10]
    assert indicatori.bande(corte)["Lower_Band"].isna().all()
