"""«Open/Close EMA»: the signal the defective «Trend Zones» measured, back under its own name.

The first test is the reason the strategy exists: with one length and the default votes it must
give exactly the signals of the old rule, EMA(close) against EMA(open) from `ta`."""

import numpy as np
import pandas as pd
import pytest
from ta.trend import EMAIndicator

from cryptofarm.trading import config, panels, strategies


def _candele(n: int = 3000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    spread = np.abs(rng.normal(0, 0.004, n)) * close
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + spread,
            "Low": np.minimum(open_, close) - spread,
            "Close": close,
            "Volume": np.ones(n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="15min", name="Open time"),
    )


def _regola_originale(df: pd.DataFrame, n: int) -> tuple[list, list]:
    """The pre-August-2026 «Trend Zones»: `EMA20` of the close against `EMA200`, the EMA of the open."""
    ema_close = EMAIndicator(close=df["Close"], window=n).ema_indicator().to_numpy()
    ema_open = EMAIndicator(close=df["Open"], window=n).ema_indicator().to_numpy()
    buy, sell, holding = [], [], False
    for i in range(1, len(df)):
        if not holding and ema_close[i] > ema_open[i]:
            buy.append((df.index[i], float(df["Close"].iloc[i])))
            holding = True
        if holding and ema_close[i] <= ema_open[i]:
            sell.append((df.index[i], float(df["Close"].iloc[i])))
            holding = False
    return buy, sell


@pytest.mark.parametrize("n", [5, 10, 50])
def test_one_length_is_the_original_rule(n):
    df = _candele()
    assert strategies.open_close_ema_simulation(df, (n,)) == _regola_originale(df, n)


def test_the_mean_body_is_the_difference_of_the_two_averages():
    df = _candele(500)
    atteso = (
        (
            EMAIndicator(close=df["Close"], window=20).ema_indicator()
            - EMAIndicator(close=df["Open"], window=20).ema_indicator()
        )
        / df["Close"]
        * 1e4
    )
    np.testing.assert_allclose(strategies.corpo_medio(df, 20), atteso.to_numpy(), rtol=1e-9, equal_nan=True)


def test_asking_for_more_votes_trades_less():
    df = _candele()
    uno, _ = strategies.open_close_ema_simulation(df, (5, 20, 80), voti_ingresso=1, voti_uscita=0)
    tutti, _ = strategies.open_close_ema_simulation(df, (5, 20, 80), voti_ingresso=3, voti_uscita=2)
    isteresi, _ = strategies.open_close_ema_simulation(df, (5, 20, 80), voti_ingresso=3, voti_uscita=0)
    assert len(isteresi) < len(tutti)
    assert len(isteresi) < len(uno)


def test_signals_alternate_and_never_read_the_future():
    df = _candele()
    buy, sell = strategies.open_close_ema_simulation(df, (5, 20, 80), voti_ingresso=2, voti_uscita=0)
    tempi = sorted([(t, 0) for t, _ in buy] + [(t, 1) for t, _ in sell])
    assert [lato for _, lato in tempi] == [i % 2 for i in range(len(tempi))]
    taglio = df.index[1800]
    corto_buy, corto_sell = strategies.open_close_ema_simulation(df.iloc[:1801], (5, 20, 80), 2, 0)
    assert corto_buy == [s for s in buy if s[0] <= taglio]
    assert corto_sell == [s for s in sell if s[0] <= taglio]


def test_a_length_of_zero_is_off():
    df = _candele(800)
    assert strategies.open_close_ema_simulation(df, (10, 0, 0)) == strategies.open_close_ema_simulation(df, (10,))
    assert strategies.open_close_ema_simulation(df, (0, 0)) == ([], [])


def test_the_menu_entry_runs_with_the_page_defaults():
    df = _candele(800)
    assert config.OPEN_CLOSE_STRATEGY in config.STRATEGIES
    valori = panels.valori_predefiniti()
    buy, sell = panels.STRATEGIE[config.OPEN_CLOSE_STRATEGY].esegui(df, None, valori)
    assert (buy, sell) == strategies.open_close_ema_simulation(df, (int(config.OC_EMA_1.value),))
    serie = panels.INDICATORI["corpo_medio"].serie(df, None, {**valori, "OC_EMA_2": 40})
    assert set(serie) == {"corpo_1", "corpo_2"}
