"""Parity: the bot's `passo`, replayed over candles, gives exactly the backtest's trades (§3.1, §5 phase 1).

Without this test the bot would be a second, untested implementation of «ATR Bands». The replay feeds
`passo` bar by bar with the bot's own indicators (`okxbot.indicatori`) and fills its orders on the
candles; the reference is `trade_book.costruisci` with the strategy as the page and the batch backtest
run it: «Previous bar's band», the 6-ATR stop with its disarm, G and the Turtle on BTC's daily close.

Two levels: synthetic candles always (so CI covers it), and the candle store for BTCUSDT and ETHUSDT
when it is present. The store also measures the one known difference (§3.3), a take profit filled
inside the entry bar, and how many rows the bot's 1,440-candle memory needs for exact bands (§3.2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.data.klines import load_klines, resample_klines
from cryptofarm.trading import trade_book
from cryptofarm.trading.config import ATR_BANDS_BASE
from cryptofarm.trading.exit_conditions import bandiera_turtle, gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from tests.test_batch_backtest import _candele

# The CI's test job installs `bot/`; the project's dev image does not, and skips these.
indicatori = pytest.importorskip("okxbot.indicatori")
ripeti = pytest.importorskip("okxbot.replay").ripeti

BASE = ATR_BANDS_BASE["15m"]
ARGOMENTI = dict(
    kama_window=BASE["EMA_SHORT"],
    kama_pow1=BASE["KAMA_POW1"],
    kama_pow2=BASE["KAMA_POW2"],
    atr_window=BASE["ATR_WINDOW"],
    atr_multiplier=BASE["ATR_MULTIPLIER"],
)


def _libro(candele: pd.DataFrame, giornaliere: pd.DataFrame) -> pd.DataFrame:
    frame = add_technical_indicator(
        candele,
        con_psar=False,
        ema_window=BASE["EMA_SHORT"],
        atr_window=BASE["ATR_WINDOW"],
        atr_multiplier=BASE["ATR_MULTIPLIER"],
        kama_pow1=BASE["KAMA_POW1"],
        kama_pow2=BASE["KAMA_POW2"],
    )
    return trade_book.costruisci(
        frame,
        regime=gate_orso(frame.index, giornaliere),
        tieni=bandiera_turtle(frame.index, giornaliere),
        esecuzione="precedente",
        stop="atr",
        stop_atr=indicatori.STOP_ATR,
        **ARGOMENTI,
    ).trades


def _replay(candele: pd.DataFrame, giornaliere: pd.DataFrame, **kw) -> tuple[pd.DataFrame, list]:
    frame = candele.join(indicatori.bande(candele))
    g, turtle = indicatori.filtri(giornaliere, frame.index)
    trades, _ = ripeti(frame, g, turtle, **kw)
    return frame, trades


def _confronta(candele: pd.DataFrame, giornaliere: pd.DataFrame) -> int:
    atteso = _libro(candele, giornaliere)
    _, trades = _replay(candele, giornaliere)
    assert len(trades) == len(atteso)
    assert [t.entrata for t in trades] == list(atteso["barra_entrata"])
    assert [t.uscita for t in trades] == list(atteso["barra_uscita"])
    assert [t.motivo for t in trades] == list(atteso["motivo_uscita"])
    np.testing.assert_allclose([t.prezzo_entrata for t in trades], atteso["prezzo_entrata"], rtol=1e-12)
    np.testing.assert_allclose([t.prezzo_uscita for t in trades], atteso["prezzo_uscita"], rtol=1e-12)
    return len(trades)


@pytest.mark.parametrize("seme", [5, 7, 11])
def test_parity_on_synthetic_candles(seme: int) -> None:
    candele = _candele(giorni=900, seme=seme)
    n = _confronta(candele, resample_klines(candele, "1d"))
    assert n > 30  # enough trades for the equality to mean something


def _store(simbolo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    candele = load_klines(simbolo, "15m")
    giornaliere = load_klines("BTCUSDT", "1d")
    if candele.empty or giornaliere.empty:
        pytest.skip(f"the candle store has no {simbolo} or BTCUSDT")
    return candele, giornaliere


@pytest.mark.parametrize("simbolo", ["BTCUSDT", "ETHUSDT"])
def test_parity_on_the_store(simbolo: str) -> None:
    candele, giornaliere = _store(simbolo)
    assert _confronta(candele, giornaliere) > 300


@pytest.mark.parametrize("simbolo", ["BTCUSDT", "ETHUSDT"])
def test_the_entry_bar_take_profit_is_rare(simbolo: str) -> None:
    """The bars where the entry bar also reaches the upper band with the Turtle off (§3.3: 8 and 4 of 573).

    They are the one place the bot may sell where the backtest cannot. Counted on the backtest's own
    trades. On the store ending 2026-12-03 it gives exactly 8 of 573 (BTC) and 4 of 573 (ETH); the bound
    leaves room for the store to grow.
    """
    candele, giornaliere = _store(simbolo)
    frame, trades = _replay(candele, giornaliere)
    _, turtle = indicatori.filtri(giornaliere, frame.index)
    alto, superiore = frame["High"].to_numpy(float), frame["Upper_Band"].to_numpy(float)
    in_barra = [
        t.entrata
        for t in trades
        if t.entrata > 0 and not turtle[t.entrata] and alto[t.entrata] >= superiore[t.entrata - 1]
    ]
    print(f"{simbolo}: {len(in_barra)} of {len(trades)} entries also reach the upper band on their bar")
    assert 0 < len(in_barra) <= 0.03 * len(trades)


def test_the_bots_memory_gives_the_full_history_bands() -> None:
    """Bands computed from the last 1,440 candles only equal the full-history ones (§3.2 table)."""
    candele, _ = _store("BTCUSDT")
    completo = indicatori.bande(candele)
    rng = np.random.default_rng(0)
    for i in rng.integers(len(candele) // 2, len(candele), size=30):
        finestra = indicatori.bande(candele.iloc[i - 1438 : i + 1])
        for colonna in ("Lower_Band", "Upper_Band", "Livello_stop"):
            pieno, corto = completo[colonna].iloc[i], finestra[colonna].iloc[-1]
            assert abs(corto / pieno - 1) < 1e-7, (candele.index[i], colonna, pieno, corto)  # 0.001 bp
