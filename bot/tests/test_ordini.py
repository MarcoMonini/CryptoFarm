"""The orders that should rest, what to change, and the gates (§3.1, §3.3, §3.4, §3.8)."""

from __future__ import annotations

import math
import re

import pandas as pd
import pytest
from okxbot.avvio import Strumento
from okxbot.config import Utente
from okxbot.conto import Istantanea, Ordine, prefisso
from okxbot.ordini import (
    AZZERA,
    CHIUDI_SHORT,
    COMPRA_BANDA,
    PRESA_PROFITTO,
    STOP,
    Mercato,
    Operazione,
    Richieste,
    Voluto,
    controlla,
    dimensiona,
    formato,
    id_ordine,
    riconcilia,
    voluti,
)
from okxbot.passo import Barra

INST = "BTC-USD_UM_XPERP-310404"
PREF = prefisso(1)
S = Strumento(INST, "FUTURES", 0.0001, 1.0, 1.0, 0.1, 50, "USDC")
U = Utente(n=1, slot="ASSET1", inst_id=INST, max_notional=500.0)
T = pd.Timestamp("2026-12-12 15:00")
INIZIO = int((T + pd.Timedelta(minutes=15)).value // 1_000_000)  # the forming bar opens at the close


def mercato(**kw) -> Mercato:
    barra = Barra(T, 100_500.0, 100_000.0, 100_000.0, 100_000.0, 97_000.04, 103_000.04, 82_000.0)
    base = dict(
        inst_id=INST,
        barra=barra,
        inizio_barra_ms=INIZIO,
        armato_prima=True,
        g=True,
        turtle=False,
        chiusure_sotto_stop_ms=(),
        ultimo_prezzo=100_000.0,
    )
    return Mercato(**{**base, **kw})


def ordine(ruolo: str | None, lato="buy", prezzo=97_000.0, sz=5.0, riempito=0.0, stato="live", fill=None) -> Ordine:
    cl = f"{PREF}{ruolo}261212150001" if ruolo else "manual"
    return Ordine("1", cl, INST, lato, "post_only", prezzo, sz, riempito, stato, fill, lato == "sell", "", 0)


def snap(pos=0.0, apertura=None, aperti=(), storico=(), equity=1000.0, libero=1000.0) -> Istantanea:
    return Istantanea("USDC", equity, libero, pos, apertura, None, tuple(aperti), tuple(storico), ())


def test_flat_armed_g_open_buys_at_the_band_rounded_down_with_the_formula() -> None:
    v, perche = voluti(mercato(), snap(), S, U, 1, PREF)
    assert perche == "flat, buy at the lower band"
    # min(1000 x 100% x 1, cap 500, 1000 x 1 x 0.999) = 500 USD; at 97,000 a contract is 9.7 USD: 51.
    assert v == [Voluto(COMPRA_BANDA, "buy", "post_only", 51.0, 97_000.0, False, "buy at the lower band")]


def test_size_follows_wallet_leverage_and_free_margin() -> None:
    u = Utente(n=1, slot="ASSET1", inst_id=INST, max_notional=10_000.0, wallet=50.0, leva=2)
    assert dimensiona(snap(equity=1000, libero=1000), 100_000.0, S, u, 2) == 100.0  # 1000 x 50% x 2 = 1000 USD
    assert dimensiona(snap(equity=1000, libero=300), 100_000.0, S, u, 2) == 59.0  # 300 x 2 x 0.999 = 599.4 USD
    assert dimensiona(snap(equity=0, libero=0), 100_000.0, S, u, 2) == 0.0


@pytest.mark.parametrize(
    "kw, perche",
    [
        (
            dict(
                armato_prima=False,
                barra=Barra(T, 99_000.0, 99_000.0, 99_500.0, 100_000.0, 97_000.0, 103_000.0, 82_000.0),
            ),
            "flat, disarmed since a close under the stop",
        ),
        (dict(g=False), "flat, G closed"),
        (dict(g=None), "flat, G unreadable: no entry"),
        (
            dict(barra=Barra(T, 100_500.0, 81_000.0, 100_000.0, 100_000.0, 97_000.0, 103_000.0, 82_000.0)),
            "flat, disarmed since a close under the stop",
        ),
    ],
)
def test_flat_without_a_buy(kw, perche) -> None:
    assert voluti(mercato(**kw), snap(), S, U, 1, PREF) == ([], perche)


def test_an_exit_in_this_candle_blocks_a_buy_until_the_next() -> None:
    venduto = ordine(None, lato="sell", riempito=1, stato="filled", fill=INIZIO + 60_000)
    assert voluti(mercato(), snap(storico=[venduto]), S, U, 1, PREF)[0] == []
    vecchio = ordine(None, lato="sell", riempito=1, stato="filled", fill=INIZIO - 1)
    assert voluti(mercato(), snap(storico=[vecchio]), S, U, 1, PREF)[0] != []


def test_a_resting_buy_keeps_its_size_at_the_same_price() -> None:
    v, _ = voluti(mercato(), snap(aperti=[ordine(COMPRA_BANDA, sz=7.0)]), S, U, 1, PREF)
    assert v[0].sz == 7.0


def test_long_rests_the_take_profit_on_the_whole_position_rounded_up() -> None:
    v, _ = voluti(mercato(), snap(pos=12.0, apertura=0), S, U, 1, PREF)
    assert v == [Voluto(PRESA_PROFITTO, "sell", "post_only", 12.0, 103_000.1, True, "take profit at the upper band")]
    assert voluti(mercato(turtle=True), snap(pos=12.0), S, U, 1, PREF)[0] == []
    assert voluti(mercato(turtle=None), snap(pos=12.0), S, U, 1, PREF)[0][0].ruolo == PRESA_PROFITTO
    # G and a pause do not touch an open position.
    assert voluti(mercato(g=False), snap(pos=12.0), S, U, 1, PREF, Richieste(pausa=True))[0][0].ruolo == PRESA_PROFITTO


def test_a_missed_stop_is_sold_late_unless_the_buy_came_after_it() -> None:
    chiusura = INIZIO - 3_600_000
    m = mercato(chiusure_sotto_stop_ms=(chiusura,))
    v, _ = voluti(m, snap(pos=5.0, apertura=chiusura - 1), S, U, 1, PREF)
    assert v == [
        Voluto(STOP, "sell", "market", 5.0, None, True, "a close under KAMA - 6 ATR since the position opened")
    ]
    v, _ = voluti(m, snap(pos=5.0, apertura=chiusura + 1), S, U, 1, PREF)
    assert v[0].ruolo == PRESA_PROFITTO


def test_a_stop_at_this_close_after_a_manual_buy_still_gets_the_target() -> None:
    """The bar closed under the stop, but the position was opened after that close: managed, not sold."""
    crollo = Barra(T, 100_500.0, 81_000.0, 100_000.0, 100_000.0, 97_000.0, 103_000.0, 82_000.0)
    v, _ = voluti(
        mercato(barra=crollo, chiusure_sotto_stop_ms=(INIZIO,)), snap(pos=2.0, apertura=INIZIO + 5), S, U, 1, PREF
    )
    assert [x.ruolo for x in v] == [PRESA_PROFITTO]


def test_a_partly_filled_buy_keeps_its_rest_until_the_close() -> None:
    parziale = ordine(COMPRA_BANDA, sz=10.0, riempito=4.0, stato="partially_filled")
    v, _ = voluti(mercato(), snap(pos=4.0, aperti=[parziale]), S, U, 1, PREF)
    assert [(x.ruolo, x.sz) for x in v] == [(COMPRA_BANDA, 6.0), (PRESA_PROFITTO, 4.0)]
    assert [o.tipo for o in riconcilia(v, [parziale], PREF, S)] == ["piazza"]  # the TP; the buy is left alone
    # At the next close the band moved: the rest is no longer wanted and goes.
    altrove = mercato(barra=Barra(T, 100_500.0, 100_000.0, 100_000.0, 100_000.0, 96_000.0, 103_000.0, 82_000.0))
    assert [x.ruolo for x in voluti(altrove, snap(pos=4.0, aperti=[parziale]), S, U, 1, PREF)[0]] == [PRESA_PROFITTO]


def test_a_short_is_decided_by_g() -> None:
    v, _ = voluti(mercato(g=True), snap(pos=-3.0), S, U, 1, PREF)
    assert v == [Voluto(CHIUDI_SHORT, "buy", "market", 3.0, None, True, "a short while G is open: closed at market")]
    assert voluti(mercato(g=False), snap(pos=-3.0), S, U, 1, PREF)[0] == []
    # A disarmed stop does not keep it open: G alone decides.
    assert voluti(mercato(g=True, armato_prima=False), snap(pos=-3.0), S, U, 1, PREF)[0][0].ruolo == CHIUDI_SHORT


def test_pause_and_flatten() -> None:
    assert voluti(mercato(), snap(), S, U, 1, PREF, Richieste(pausa=True)) == ([], "flat, paused: no buy")
    v, _ = voluti(mercato(), snap(pos=6.0), S, U, 1, PREF, Richieste(azzera=True, pausa=True))
    assert v == [Voluto(AZZERA, "sell", "market", 6.0, None, True, "flatten requested")]
    assert voluti(mercato(), snap(), S, U, 1, PREF, Richieste(azzera=True, pausa=True))[0] == []


# ---------------------------------------------------------------------------------------------- reconcile


def compra(px=97_000.0, sz=51.0) -> Voluto:
    return Voluto(COMPRA_BANDA, "buy", "post_only", sz, px, False, "buy at the lower band")


def test_reconcile_places_amends_and_cancels() -> None:
    assert [o.tipo for o in riconcilia([compra()], [], PREF, S)] == ["piazza"]
    assert riconcilia([compra()], [ordine(COMPRA_BANDA, sz=51.0)], PREF, S) == []  # idempotent
    ops = riconcilia([compra(px=96_000.0, sz=52.0)], [ordine(COMPRA_BANDA, sz=51.0)], PREF, S)
    assert [(o.tipo, o.motivo) for o in ops] == [("modifica", "new band")]
    ops = riconcilia([], [ordine(COMPRA_BANDA), ordine(PRESA_PROFITTO, lato="sell")], PREF, S)
    assert [(o.tipo, o.ruolo) for o in ops] == [("annulla", COMPRA_BANDA), ("annulla", PRESA_PROFITTO)]
    ops = riconcilia([compra(sz=5.0)], [ordine(COMPRA_BANDA), ordine(COMPRA_BANDA)], PREF, S)
    assert [o.tipo for o in ops] == ["annulla"]  # the duplicate goes, the first stays


def test_a_market_order_cancels_every_own_order_first() -> None:
    stop = Voluto(STOP, "sell", "market", 5.0, None, True, "stop")
    ops = riconcilia([stop], [ordine(PRESA_PROFITTO, lato="sell"), ordine(STOP, lato="sell")], PREF, S)
    assert [(o.tipo, o.ruolo) for o in ops] == [("annulla", PRESA_PROFITTO), ("annulla", STOP), ("piazza", STOP)]


# ---------------------------------------------------------------------------------------------- gates


def test_gates_block_the_one_order_that_breaks_them() -> None:
    ok = Operazione("piazza", COMPRA_BANDA, voluto=compra())
    assert controlla(ok, snap(), S, U, 1, 100_000.0, PREF) is None
    grande = Operazione("piazza", COMPRA_BANDA, voluto=compra(sz=60.0))  # 582 USD
    assert "MAX_NOTIONAL" in controlla(grande, snap(), S, U, 1, 100_000.0, PREF)
    lontano = Operazione("piazza", COMPRA_BANDA, voluto=compra(px=90_000.0))
    assert "bad data" in controlla(lontano, snap(), S, U, 1, 100_000.0, PREF)
    piccolo = Operazione("piazza", COMPRA_BANDA, voluto=compra(sz=0.5))
    assert "minSz" in controlla(piccolo, snap(), S, U, 1, 100_000.0, PREF)
    storto = Operazione("piazza", COMPRA_BANDA, voluto=compra(px=97_000.05))
    assert "tickSz" in controlla(storto, snap(), S, U, 1, 100_000.0, PREF)
    povero = Operazione("piazza", COMPRA_BANDA, voluto=compra(sz=20.0))
    assert "free margin" in controlla(povero, snap(equity=1000, libero=100), S, U, 1, 100_000.0, PREF)
    # Reduce-only and cancels are never blocked by the exposure cap.
    tp = Operazione(
        "piazza", PRESA_PROFITTO, voluto=Voluto(PRESA_PROFITTO, "sell", "post_only", 500.0, 103_000.0, True, "")
    )
    assert controlla(tp, snap(), S, U, 1, 100_000.0, PREF) is None
    assert (
        controlla(Operazione("annulla", COMPRA_BANDA, ordine=ordine(COMPRA_BANDA)), snap(), S, U, 1, math.nan, PREF)
        is None
    )


def test_order_ids_and_number_formats() -> None:
    cl = id_ordine(prefisso(123), "b", T, 7)
    assert re.fullmatch(r"[A-Za-z0-9]{1,32}", cl) and cl == "cfb123ub261212150007"
    assert formato(97_000.0, 0.1) == "97000.0" and formato(51.0, 1.0) == "51" and formato(0.25, 0.01) == "0.25"


def test_an_amend_asks_for_the_rest_plus_what_already_filled() -> None:
    tp = ordine(PRESA_PROFITTO, lato="sell", prezzo=103_000.0, sz=10.0, riempito=3.0, stato="partially_filled")
    voluto = Voluto(PRESA_PROFITTO, "sell", "post_only", 7.0, 103_000.0, True, "")
    assert riconcilia([voluto], [tp], PREF, S) == []  # 7 still rest: nothing to change
    ops = riconcilia([Voluto(PRESA_PROFITTO, "sell", "post_only", 9.0, 103_000.0, True, "")], [tp], PREF, S)
    assert [(o.tipo, o.voluto.sz, o.motivo) for o in ops] == [("modifica", 12.0, "new size")]


def test_the_gates_fail_closed_on_missing_numbers() -> None:
    ok = Operazione("piazza", COMPRA_BANDA, voluto=compra())
    assert "no last price" in controlla(ok, snap(), S, U, 1, math.nan, PREF)
    assert "equity" in controlla(ok, snap(equity=math.nan), S, U, 1, 100_000.0, PREF)
    assert "free margin" in controlla(ok, snap(libero=math.nan), S, U, 1, 100_000.0, PREF)
    sbagliato = Operazione("piazza", STOP, voluto=Voluto(STOP, "sell", "market", 5.0, None, False, ""))
    assert "reduce-only" in controlla(sbagliato, snap(pos=5.0), S, U, 1, 100_000.0, PREF)


def test_the_cap_counts_the_position_and_every_resting_buy() -> None:
    """A second buy beside one already resting (an answer lost on the way back) cannot double the exposure."""
    gia = ordine(COMPRA_BANDA, prezzo=97_000.0, sz=51.0)
    doppio = Operazione("piazza", COMPRA_BANDA, voluto=compra(px=96_900.0))
    assert "resting buys 494.70" in controlla(doppio, snap(aperti=[gia]), S, U, 1, 100_000.0, PREF)
    accanto = Operazione("piazza", COMPRA_BANDA, voluto=compra(sz=20.0))  # 388 + 194 > 500
    assert "position 388.00" in controlla(accanto, snap(pos=40.0), S, U, 1, 100_000.0, PREF)
    # Moving the resting buy itself is not counted twice.
    sposta = Operazione("modifica", COMPRA_BANDA, voluto=compra(px=96_900.0), ordine=gia)
    assert controlla(sposta, snap(aperti=[gia]), S, U, 1, 100_000.0, PREF) is None
