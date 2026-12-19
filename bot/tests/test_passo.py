"""The rules of `passo`, one by one, on hand-built bars (§3.1, §3.3)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from okxbot.passo import COMPRA, VENDI, VENDI_MERCATO, Azione, Barra, Filtri, Stato, passo
from okxbot.replay import APERTA, OBIETTIVO, STOP, ripeti

T0 = pd.Timestamp("2026-01-01")


def barra(alto=101.0, chiusura=100.0, kama=100.0, kama_prec=100.0, inf=97.0, sup=103.0, stop=82.0) -> Barra:
    return Barra(T0, alto, chiusura, kama, kama_prec, inf, sup, stop)


APERTO = Filtri(g=True, turtle=False)


def test_flat_armed_and_g_open_rests_a_buy_at_the_lower_band() -> None:
    assert passo(Stato(), barra(), APERTO)[1] == [Azione(COMPRA, 97.0)]


def test_g_closed_rests_nothing() -> None:
    assert passo(Stato(), barra(), Filtri(g=False, turtle=False))[1] == []


def test_in_position_rests_the_target_unless_the_turtle_is_on() -> None:
    dentro = Stato(in_posizione=True)
    assert passo(dentro, barra(), APERTO)[1] == [Azione(VENDI, 103.0)]
    assert passo(dentro, barra(), Filtri(g=True, turtle=True))[1] == []
    # G does not touch an open position.
    assert passo(dentro, barra(), Filtri(g=False, turtle=False))[1] == [Azione(VENDI, 103.0)]


def test_a_close_under_the_stop_sells_at_market_and_disarms() -> None:
    stato, azioni = passo(Stato(in_posizione=True), barra(chiusura=80.0), Filtri(g=True, turtle=True))
    assert azioni == [Azione(VENDI_MERCATO)]
    assert not stato.armato


def test_the_stop_disarms_when_flat_and_a_high_at_the_previous_kama_rearms() -> None:
    stato, azioni = passo(Stato(), barra(chiusura=80.0), APERTO)
    assert azioni == [] and not stato.armato
    stato, azioni = passo(stato, barra(alto=99.0, kama_prec=100.0), APERTO)
    assert azioni == [] and not stato.armato  # the high did not reach the previous KAMA
    stato, azioni = passo(stato, barra(alto=100.0, kama_prec=100.0), APERTO)
    assert stato.armato and azioni == [Azione(COMPRA, 97.0)]


def test_a_rearm_and_a_stop_at_the_same_close_leave_it_disarmed() -> None:
    stato, _ = passo(Stato(armato=False), barra(alto=120.0, chiusura=80.0), APERTO)
    assert not stato.armato


def test_bands_not_seeded_rest_nothing_and_a_missing_stop_never_fires() -> None:
    assert passo(Stato(), barra(inf=math.nan), APERTO)[1] == []
    assert passo(Stato(in_posizione=True), barra(sup=math.nan), APERTO)[1] == []
    stato, azioni = passo(Stato(in_posizione=True), barra(chiusura=1.0, stop=math.nan), APERTO)
    assert stato.armato and azioni == [Azione(VENDI, 103.0)]


def _frame(righe: list[tuple[float, float, float, float]], inf=97.0, sup=103.0, stop=82.0) -> pd.DataFrame:
    o, h, lo, c = (np.array(x, dtype=float) for x in zip(*righe))
    n = len(righe)
    return pd.DataFrame(
        {
            "Open": o,
            "High": h,
            "Low": lo,
            "Close": c,
            "KAMA": np.full(n, 100.0),
            "Lower_Band": np.full(n, inf),
            "Upper_Band": np.full(n, sup),
            "Livello_stop": np.full(n, stop),
        },
        index=pd.date_range(T0, periods=n, freq="15min"),
    )


def test_replay_fills_at_the_band_and_never_sells_on_the_entry_bar() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 104, 96, 101), (101, 104, 100, 102)])
    sempre, mai = np.ones(3, bool), np.zeros(3, bool)
    trades, _ = ripeti(frame, sempre, mai)
    assert [(t.entrata, t.uscita, t.prezzo_entrata, t.prezzo_uscita, t.motivo) for t in trades] == [
        (1, 2, 97.0, 103.0, OBIETTIVO)
    ]
    # The bot's one difference: the target placed inside the entry bar fills there.
    trades, _ = ripeti(frame, sempre, mai, vendi_in_barra_entrata=True)
    assert [(t.entrata, t.uscita, t.motivo) for t in trades][0] == (1, 1, OBIETTIVO)


def test_replay_stop_fills_at_the_next_open_and_blocks_that_bar() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 100, 96, 81), (85, 99, 80, 90), (90, 101, 89, 99), (99, 99, 96, 98)])
    sempre, mai = np.ones(5, bool), np.zeros(5, bool)
    trades, decisioni = ripeti(frame, sempre, mai)
    assert (trades[0].entrata, trades[0].uscita, trades[0].prezzo_uscita, trades[0].motivo) == (1, 2, 85.0, STOP)
    # Disarmed at bar 1's close; bar 3's high reaches KAMA, so a buy rests for bar 4 and fills there.
    assert not decisioni[1].armato and not decisioni[2].armato and decisioni[3].armato
    assert (trades[1].entrata, trades[1].motivo) == (4, APERTA)
