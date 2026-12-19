"""One user's account read every cycle (§3.2 step 2)."""

from __future__ import annotations

import pandas as pd
import pytest
from fake_okx import FakeOkx
from okxbot.conto import Conto, ErroreConto, prefisso
from okxbot.okx import TRANSITORIO, ErroreOkx

INST = "BTC-USD_UM_XPERP-310404"


def okx() -> FakeOkx:
    df = pd.DataFrame({"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.0]}, index=[pd.Timestamp(0)])
    return FakeOkx({INST: df}, ora_ms=1_000_000)


def ordine(f: FakeOkx, i: int, **extra) -> dict:
    o = {
        "ordId": str(i),
        "clOrdId": "",
        "instId": INST,
        "side": "buy",
        "ordType": "limit",
        "px": "90",
        "sz": "1",
        "accFillSz": "1",
        "state": "filled",
        "fillTime": str(i),
        "reduceOnly": "false",
        "tag": "",
        "cTime": str(f.ora_ms),
        **extra,
    }
    return o


def test_balance_position_and_orders() -> None:
    f = okx()
    f.saldo_usdc = {"eq": "1234.5", "availEq": "1000"}
    f.pos[INST] = {"pos": "3", "cTime": "777", "avgPx": "95"}
    f.piazza(instId=INST, clOrdId=prefisso(1) + "t2612121530x01", side="sell", ordType="post_only", px="110", sz="3")
    f.piazza(instId=INST, clOrdId="manual1", side="sell", ordType="limit", px="120", sz="1")
    snap = Conto(f, INST, "USDC", "USER1").leggi(f.ora_ms)
    assert (snap.equity, snap.margine_libero, snap.pos, snap.apertura_pos_ms) == (1234.5, 1000.0, 3.0, 777)
    assert [o.cl_ord_id for o in snap.propri(prefisso(1))] == [prefisso(1) + "t2612121530x01"]
    assert snap.propri(prefisso(1))[0].ruolo(prefisso(1)) == "t"
    # USER1's prefix does not claim USER12's orders.
    assert prefisso(12) + "b" and not prefisso(12).startswith(prefisso(1))


def test_history_loads_three_months_then_only_newer_orders() -> None:
    f = okx()
    f.storico = [ordine(f, i) for i in range(1, 251)]
    c = Conto(f, INST, "USDC", "USER1")
    snap = c.leggi(f.ora_ms)
    assert len(snap.storico) == 250 and snap.storico[0].ord_id == "250"
    assert sum(1 for x in f.chiamate if x[0] == "archivio_ordini") == 3  # paged 100 at a time
    f.storico.append(ordine(f, 251, side="sell", fillTime="5000"))
    f.chiamate.clear()
    snap = c.leggi(f.ora_ms)
    assert snap.storico[0].ord_id == "251" and len(snap.storico) == 251
    assert [x for x in f.chiamate if x[0] == "storico_ordini"] == [("storico_ordini", "FUTURES", "250")]
    assert snap.uscita_dopo(5000) and not snap.uscita_dopo(5001)


def test_an_order_on_another_instrument_fails_the_cycle() -> None:
    f = okx()
    f.mercati["ETH-X"] = f.mercati[INST]
    f.piazza(instId="ETH-X", clOrdId="m", side="buy", ordType="limit", px="1", sz="1")
    with pytest.raises(ErroreConto, match="another instrument"):
        Conto(f, INST, "USDC", "USER1").leggi(f.ora_ms)


def test_old_orders_of_another_instrument_in_the_archive_are_ignored() -> None:
    f = okx()
    f.storico = [ordine(f, 1, instId="ETH-X"), ordine(f, 2)]
    snap = Conto(f, INST, "USDC", "USER1").leggi(f.ora_ms)
    assert [o.ord_id for o in snap.storico] == ["2"]


def test_a_missing_margin_coin_fails() -> None:
    f = okx()
    with pytest.raises(ErroreConto, match="USDT"):
        Conto(f, INST, "USDT", "USER1").leggi(f.ora_ms)


def test_a_reading_cut_short_hands_its_new_orders_to_the_next_one() -> None:
    f = okx()
    c = Conto(f, INST, "USDC", "USER1")
    c.leggi(f.ora_ms)
    f.storico.append(ordine(f, 50, accFillSz="1", state="filled"))
    vero, chiamate = f.posizioni, []

    def seconda_fallisce():
        chiamate.append(1)
        if len(chiamate) == 2:
            raise ErroreOkx("50011", "Too Many Requests", "/api/v5/account/positions", TRANSITORIO)
        return vero()

    f.posizioni = seconda_fallisce
    with pytest.raises(ErroreOkx):
        c.leggi(f.ora_ms)
    c.leggi(f.ora_ms)
    assert [o.ord_id for o in c.nuovi] == ["50"]
    c.leggi(f.ora_ms)
    assert c.nuovi == []
