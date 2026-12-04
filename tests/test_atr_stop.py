"""The defensive stop of «ATR Bands» and its disarm (`.claude/docs/atr-ride-exit.md` §2 D-E).

Two implementations carry it: the page's strategy (`strategies.atr_buy_sell_simulation`) and the trade
book the batch backtest reads (`trade_book.traccia_difesa`). The parity test keeps them equal on all
three executions and both modes; the hand-built frames pin the rule itself: a stop decided at a
close fills at the next open, the disarm blocks entries until a high reaches KAMA, and entries come
back from the bar after that touch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import strategies, trade_book
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.pnl import TAKER_FEE_PERCENT
from tests.test_trade_book import CONFIGURAZIONI, _argomenti, _candele, _frame

STOPS = [dict(stop="atr", stop_atr=3.0), dict(stop="percentuale", stop_percent=2.0)]


@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("esecuzione", ["chiusura", "banda", "precedente"])
@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_strategy_and_book_agree_with_the_stop(cfg: dict, esecuzione: str, stop: dict) -> None:
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, esecuzione=esecuzione, **_argomenti(cfg), **stop)
    t = trade_book.costruisci(frame, esecuzione=esecuzione, **_argomenti(cfg), **stop).trades
    assert len(t) == len(buys)
    assert list(t["tempo_entrata"]) == [b[0] for b in buys]
    chiuse = t[t["motivo_uscita"] != "aperta_alla_fine"]
    assert list(chiuse["tempo_uscita"]) == [s[0] for s in sells]
    assert np.allclose(chiuse["prezzo_uscita"], [s[1] for s in sells])
    assert list(chiuse["motivo_uscita"] == "stop") == [len(s) > 2 for s in sells]
    assert (t["barra_uscita"] > t["barra_entrata"]).all()


@pytest.mark.parametrize("esecuzione", ["chiusura", "banda", "precedente"])
def test_no_stop_before_the_atr_exists(esecuzione: str) -> None:
    """ATR 100 over KAMA 10: `ta` leaves the ATR at zero for 99 bars, where the level would be KAMA.

    Before the fix a close under KAMA there disarmed the book, and the «Band» execution, which
    started its loop at the live bands, never saw it: the two disagreed on this walk.
    """
    cfg = dict(ema_window=10, atr_window=100, atr_multiplier=1.6)
    frame = add_technical_indicator(_candele(rows=400, seed=2), con_psar=False, **cfg)
    assert np.isnan(strategies._StopDifensivo(frame, "atr").livello_atr[:99]).all()
    stop = dict(stop="atr", stop_atr=0.5)
    buys, _ = strategies.atr_buy_sell_simulation(frame, esecuzione, **_argomenti(cfg), **stop)
    t = trade_book.costruisci(frame, esecuzione=esecuzione, **_argomenti(cfg), **stop).trades
    assert list(t["tempo_entrata"]) == [b[0] for b in buys]


def test_the_stop_fires_on_the_walk() -> None:
    """Otherwise the parity test above would be comparing two stop-free runs."""
    frame = _frame(CONFIGURAZIONI[0])
    for stop in STOPS:
        t = trade_book.costruisci(frame, esecuzione="precedente", **_argomenti(CONFIGURAZIONI[0]), **stop).trades
        assert (t["motivo_uscita"] == "stop").sum() >= 3


def _a_mano(barre: list[tuple[float, float, float, float]], inferiore0: float = 97.0) -> pd.DataFrame:
    """KAMA 100 and ATR 1 throughout: bands 97 / 103, the 6-ATR stop at 94."""
    o, h, lo, c = (np.array(x, dtype=float) for x in zip(*barre))
    n = len(barre)
    inferiore = np.full(n, 97.0)
    inferiore[0] = inferiore0
    return pd.DataFrame(
        {
            "Open": o,
            "High": h,
            "Low": lo,
            "Close": c,
            "KAMA": 100.0,
            "ATR": 1.0,
            "Upper_Band": 103.0,
            "Lower_Band": inferiore,
        },
        index=pd.date_range("2024-01-01", periods=n, freq="15min", name="Open time"),
    )


CROLLO = [
    (100, 100.5, 99.5, 100),  # 0
    (99, 99, 96.5, 97),  # 1 entry at the band, 97
    (97, 97, 93, 93.5),  # 2 closes under 94 (and 3% under the entry): the stop is decided
    (93, 95, 92, 94.5),  # 3 sold at the open, 93; the low reaches the band but entries are disarmed
    (96, 96.5, 95, 96),  # 4 still disarmed
    (96, 100.2, 95.5, 99),  # 5 the high touches KAMA: re-armed, but only from the next bar
    (98, 98, 96, 97),  # 6 entry at 97
    (97, 103.5, 97, 103),  # 7 target at 103
]


@pytest.mark.parametrize("stop", [dict(stop="atr", stop_atr=6.0), dict(stop="percentuale", stop_percent=3.0)])
def test_stop_at_the_next_open_then_disarmed_until_kama(stop: dict) -> None:
    frame = _a_mano(CROLLO)
    t = trade_book.costruisci(frame, esecuzione="precedente", kama_window=96, atr_window=32, **stop).trades
    assert list(zip(t["barra_entrata"], t["barra_uscita"], t["motivo_uscita"])) == [
        (1, 3, "stop"),
        (6, 7, "obiettivo"),
    ]
    assert t["prezzo_uscita"].tolist() == [93.0, 103.0]
    netto_stop = ((93 / 97) * (1 - 0.0002) * (1 - TAKER_FEE_PERCENT / 100) - 1) * 100
    assert t["netto_%"].iloc[0] == pytest.approx(netto_stop)
    # The excursion stops at the stop's open: bar 3's low of 92 came after the sale at 93.
    assert t["mae_%"].iloc[0] == pytest.approx((93 / 97 - 1) * 100)

    buys, sells = strategies.atr_buy_sell_simulation(frame, "precedente", **stop)
    assert [b[1] for b in buys] == [97.0, 97.0]
    assert sells[0][:2] == (frame.index[3], 93.0) and sells[0][2].startswith("Defensive stop")
    assert sells[1] == (frame.index[7], 103.0)


def test_a_crash_while_flat_disarms_only_the_atr_stop() -> None:
    """The ATR stop is a market state; the % stop exists only inside a trade."""
    frame = _a_mano(
        [
            (100, 100.5, 99.5, 100),
            (100, 100, 93, 93),  # flat (bar 0's band is far below): closes under 94
            (93, 94, 92, 93),  # the low reaches the band
        ],
        inferiore0=50.0,
    )
    atr = trade_book.costruisci(frame, esecuzione="precedente", stop="atr").trades
    percento = trade_book.costruisci(frame, esecuzione="precedente", stop="percentuale").trades
    assert atr.empty
    assert percento["barra_entrata"].tolist() == [2]


def test_off_by_default_in_the_library() -> None:
    """The golden master and the sweeps rely on the plain rule; the page turns the stop on."""
    import inspect

    from cryptofarm.trading import batch_backtest, config

    assert inspect.signature(strategies.atr_buy_sell_simulation).parameters["stop"].default is None
    assert config.ATR_BANDS_STOP == "atr"
    assert config.ATR_STOP_MULTIPLIER.value == 6.0
    assert batch_backtest.Configurazione().stop == "atr"
    assert batch_backtest.Configurazione().stop_atr == config.ATR_STOP_MULTIPLIER.value
    assert batch_backtest.Configurazione().stop_percent == config.ATR_STOP_PERCENT.value
    assert batch_backtest.Configurazione.da_dict({"simbolo": "BTCUSDT"}).stop is None  # runs saved before it
    with pytest.raises(ValueError):
        strategies.atr_buy_sell_simulation(_a_mano(CROLLO), "precedente", stop="trailing")


def test_a_trade_open_at_the_end_pays_the_taker_fee_on_its_exit() -> None:
    """It is marked to the last close, which only a market order gets: as the batch backtest prices it."""
    t = trade_book.costruisci(_a_mano(CROLLO[:7]), esecuzione="precedente").trades
    ultima = t.iloc[-1]
    assert ultima["motivo_uscita"] == "aperta_alla_fine" and ultima["prezzo_uscita"] == 97.0
    assert ultima["netto_%"] == pytest.approx(((97 / 97) * (1 - 0.0002) * (1 - TAKER_FEE_PERCENT / 100) - 1) * 100)
