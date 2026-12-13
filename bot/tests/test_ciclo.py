"""The whole cycle against the fake exchange: dry run, the wait, orders, fills, stops, refusals, the replay line."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from fake_okx import QUINDICI, FakeOkx
from okxbot.ciclo import ATTESA_AVVIO_MS, Bot
from okxbot.config import Config, Utente
from okxbot.okx import PERMANENTE, TRANSITORIO, ErroreOkx
from okxbot.registro import leggi_kv

INST = "BTC-USD_UM_XPERP-310404"
INIZIO = pd.Timestamp("2026-11-01")


def quindici(n: int = 2200) -> pd.DataFrame:
    """A sine of ±2% around 100,000 with a 96-bar period: bands at about ±1.4%, never under the stop."""
    k = np.arange(n)
    chiusura = 100_000 * (1 + 0.02 * np.sin(2 * np.pi * k / 96))
    apertura = np.r_[chiusura[0], chiusura[:-1]]
    return pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(apertura, chiusura) * 1.002,
            "Low": np.minimum(apertura, chiusura) * 0.998,
            "Close": chiusura,
        },
        index=pd.date_range(INIZIO, periods=n, freq="15min"),
    )


def giorni(cala: bool = True) -> pd.DataFrame:
    """BTC daily: a long rise (G open), then ten weaker days (the Turtle off) that stay over the 100-day mean."""
    n = 420
    chiusura = 50_000 * 1.003 ** np.arange(n)
    if cala:
        chiusura[-60:] = chiusura[-61] * 0.995 ** np.arange(1, 61)
    return pd.DataFrame(
        {"Open": chiusura, "High": chiusura * 1.01, "Low": chiusura * 0.99, "Close": chiusura},
        index=pd.date_range(pd.Timestamp("2026-12-31") - pd.Timedelta(days=n - 1), periods=n, freq="D"),
    )


def ms(t: pd.Timestamp) -> int:
    return int(t.value // 1_000_000)


class Righe(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.righe: list[tuple[str, str, str, dict]] = []

    def emit(self, r):
        evento, campi = leggi_kv(r.getMessage())
        self.righe.append((r.levelname, r.name, evento, campi))

    def eventi(self, nome: str, livello: str | None = None) -> list[dict]:
        return [c for lv, _, e, c in self.righe if e == nome and livello in (None, lv)]


@pytest.fixture
def log():
    h, radice = Righe(), logging.getLogger("okxbot")
    radice.addHandler(h)
    prima = radice.level
    radice.setLevel(logging.DEBUG)
    yield h
    radice.removeHandler(h)
    radice.setLevel(prima)


def bot(trading=True, utenti=1, barra=1440, cala=True, prova=False):
    fake = FakeOkx({INST: quindici(), "BTC-USDT": giorni(cala)})
    fake.ora_ms = ms(INIZIO + pd.Timedelta(minutes=15 * (barra + 1))) + 5_000  # 5 s after bar `barra` closed
    us = tuple(Utente(n=i, slot="ASSET1", inst_id=INST, max_notional=500.0, api_key="k") for i in range(1, utenti + 1))
    cfg = Config(asset={"ASSET1": INST}, utenti=us, trading_abilitato=trading, prova_ordini=prova)
    b = Bot(cfg, fabbrica=lambda *a: fake, ora=lambda: fake.ora_ms)
    return b, fake


def avanza(b, fake, secondi: float, cicli: int = 1) -> None:
    for _ in range(cicli):
        fake.ora_ms += int(secondi * 1000)
        b.ciclo()


def piazzati(fake) -> list[dict]:
    return [c[1] for c in fake.chiamate if c[0] == "piazza"]


def test_dry_run_logs_every_order_it_would_send_and_sends_none(log) -> None:
    b, fake = bot(trading=False)
    b.ciclo()
    avanza(b, fake, ATTESA_AVVIO_MS / 1000 + 10)
    assert piazzati(fake) == [] and fake.caa == []
    barra = log.eventi("barra")
    assert len(barra) == 1 and barra[0]["g"] == "1" and barra[0]["turtle"] == "0"
    (utente,) = log.eventi("utente_barra")
    assert utente["stato"] == "flat, buy at the lower band" and utente["pos"] == "0"
    (simulato,) = log.eventi("ordine_simulato", "INFO")  # once at INFO, then only at DEBUG while unchanged
    assert simulato["ruolo"] == "b" and simulato["perche_non_inviato"] == "dry run"
    assert "dry run" in b.stato_testo()


def test_no_order_in_the_first_two_minutes_then_the_buy_rests_read_back(log) -> None:
    b, fake = bot()
    b.ciclo()
    avanza(b, fake, 60)
    assert piazzati(fake) == []
    assert fake.caa, "Cancel All After is renewed during the wait too"
    avanza(b, fake, 61)
    (p,) = piazzati(fake)
    m = b.asset["ASSET1"].mercato
    assert p["side"] == "buy" and p["ordType"] == "post_only" and p["tag"] == "cfbbuy" and not p["reduceOnly"]
    assert float(p["px"]) <= m.barra.inferiore < float(p["px"]) + 0.1
    assert 0 < float(p["sz"]) * float(p["px"]) * 0.0001 <= 500
    (letto,) = log.eventi("ordine_piazzato")
    assert letto["stato"] == "live" and letto["cl_ord_id"].startswith("cfb1ub")
    assert fake.caa[-1][1:] == (120, "cfbbuy")
    avanza(b, fake, 10, cicli=3)
    assert len(piazzati(fake)) == 1, "a resting order at the right price is left alone"


def test_a_fill_brings_the_take_profit_on_the_whole_position(log) -> None:
    b, fake = bot()
    b.ciclo()
    avanza(b, fake, 130)
    acquisto = piazzati(fake)[0]
    fake.esegui(INST, alto=0, basso=float(acquisto["px"]))
    avanza(b, fake, 10)
    (eseguito,) = log.eventi("eseguito")
    assert eseguito["ruolo"] == "b" and eseguito["lato"] == "buy"
    tp = piazzati(fake)[-1]
    assert tp["side"] == "sell" and tp["reduceOnly"] and tp["sz"] == acquisto["sz"] and "tag" not in tp
    assert float(tp["px"]) >= b.asset["ASSET1"].mercato.barra.superiore
    assert log.eventi("allineato_al_portafoglio") == []


def test_a_manual_buy_is_managed_and_said_aloud(log) -> None:
    b, fake = bot()
    b.ciclo()
    avanza(b, fake, 130)
    fake.pos[INST] = {"pos": "7", "cTime": str(fake.ora_ms), "avgPx": "100000"}
    fake.storico.append(
        dict(
            ordId="900",
            clOrdId="",
            instId=INST,
            side="buy",
            ordType="market",
            px="",
            sz="7",
            accFillSz="7",
            avgPx="100000",
            state="filled",
            fillTime=str(fake.ora_ms),
            reduceOnly="false",
            tag="",
            cTime=str(fake.ora_ms),
        )
    )
    avanza(b, fake, 10)
    assert log.eventi("eseguito")[0]["ruolo"] == "manual"
    assert log.eventi("allineato_al_portafoglio")[0]["a"] == "7"
    tp = piazzati(fake)[-1]
    assert tp["side"] == "sell" and tp["sz"] == "7"
    assert ("annulla", INST) in [c[:2] for c in fake.chiamate], "the buy goes once in position"


def test_a_short_with_g_open_is_closed_at_market(log) -> None:
    b, fake = bot()
    fake.pos[INST] = {"pos": "-4", "cTime": "0", "avgPx": "100000"}
    b.ciclo()
    avanza(b, fake, 130)
    chiudi = piazzati(fake)[-1]
    assert chiudi["side"] == "buy" and chiudi["ordType"] == "market" and chiudi["reduceOnly"] and chiudi["sz"] == "4"
    assert INST not in fake.pos


def test_sigterm_stops_every_order(log) -> None:
    b, fake = bot()
    b.ciclo()
    b.ferma()
    avanza(b, fake, 130)
    assert piazzati(fake) == []
    assert log.eventi("sigterm")


def test_a_permanent_error_stops_the_user_until_resume(log) -> None:
    b, fake = bot()
    b.ciclo()
    fake.errori["piazza"] = ErroreOkx("59113", "KYC", "/api/v5/trade/order", PERMANENTE)
    avanza(b, fake, 130)
    assert b.persone[0].fermo and log.eventi("errore_permanente")
    avanza(b, fake, 10, cicli=2)
    assert len(piazzati(fake)) == 1, "the failed attempt only"
    assert "STOPPED" in b.stato_testo()
    b.riprendi("USER1")
    avanza(b, fake, 10)
    assert len(piazzati(fake)) == 2


def test_two_users_on_one_account_the_second_is_refused(log) -> None:
    b, fake = bot(utenti=2)
    b.ciclo()
    assert b.persone[0].pronto and not b.persone[1].pronto
    assert "same account as USER1" in b.persone[1].rifiuto
    assert [lv for lv, _, e, _ in log.righe if e == "problema"] == ["WARNING"]


def test_an_asset_down_stops_only_its_users_and_comes_back(log) -> None:
    b, fake = bot()
    b.ciclo()
    avanza(b, fake, 130)
    n = len(piazzati(fake))
    completo = fake.mercati[INST]
    fake.mercati[INST] = completo[completo.index.asi8 // 1_000_000 < fake.ora_ms - 2 * QUINDICI]  # OKX stalls
    avanza(b, fake, QUINDICI / 1000)
    assert b.asset["ASSET1"].mercato is None and b.asset["ASSET1"].giu
    assert log.eventi("problema", "WARNING")[0]["chiave"] == f"asset:{INST}"
    assert len(piazzati(fake)) == n and "down: " + INST in b.stato_testo()
    fake.mercati[INST] = completo
    avanza(b, fake, 10)
    assert b.asset["ASSET1"].mercato is not None and log.eventi("risolto")[0]["chiave"] == f"asset:{INST}"


def test_btc_daily_unreadable_means_no_new_entry(log) -> None:
    b, fake = bot()
    b.ciclo()
    fake.errori["candele"] = ErroreOkx("50001", "service unavailable", "/api/v5/market/candles")
    avanza(b, fake, QUINDICI / 1000)  # a new daily read is only asked at a new close: the first call fails
    assert b.g_giorni is None and b.persone[0].perche == "flat, G unreadable: no entry"
    assert log.eventi("problema", "WARNING")[0]["chiave"] == "giornaliera"


def test_the_daily_replay_line_agrees_with_the_live_decisions(log) -> None:
    b, fake = bot(trading=False, barra=1440 - 4 * 24 - 2)  # start 2 hours before a UTC midnight... and a day
    b.ciclo()
    for _ in range(4 * 26):
        avanza(b, fake, QUINDICI / 1000)
    *_, riga = log.eventi("replay_giornaliero")  # a short first day, then a whole one
    assert riga["barre_confrontate"] == "96" and riga["differenze"] == "0"
    assert log.eventi("replay_utente")


def test_a_lost_answer_never_becomes_two_orders(log) -> None:
    b, fake = bot()
    b.ciclo()
    originale = fake.piazza

    def accetta_e_tace(**p):
        originale(**p)
        raise ErroreOkx("rete", "ReadTimeout", "/api/v5/trade/order", TRANSITORIO)

    fake.piazza = accetta_e_tace
    avanza(b, fake, 130)
    assert len(fake.aperti) == 1 and log.eventi("risposta_persa")[0]["stato"] == "live"
    fake.piazza = originale
    avanza(b, fake, 10, cicli=2)
    assert len(fake.aperti) == 1 and len(piazzati(fake)) == 1


def test_an_unreadable_placement_is_retried_with_the_same_id(log) -> None:
    b, fake = bot()
    b.ciclo()
    fake.errori["piazza"] = ErroreOkx("rete", "ReadTimeout", "/api/v5/trade/order", TRANSITORIO)
    avanza(b, fake, 130)
    avanza(b, fake, 10)
    primo, secondo = piazzati(fake)
    assert primo["clOrdId"] == secondo["clOrdId"] and len(fake.aperti) == 1


def test_one_users_unexpected_exception_does_not_stop_the_others(log) -> None:
    b, fake = bot(utenti=1)
    b.ciclo()
    b.persone[0].conto.leggi = lambda ora: 1 / 0
    avanza(b, fake, 130)
    assert log.eventi("problema", "WARNING")[0]["chiave"] == "imprevisto:USER1"
    assert b.asset["ASSET1"].mercato is not None, "the asset step still ran"


def test_test_orders_buys_when_flat_and_a_restart_sells_it_at_market(log) -> None:
    b, fake = bot(prova=True)
    b.ciclo()
    avanza(b, fake, 130)
    (acquisto,) = piazzati(fake)
    assert log.eventi("prova_ordini", "WARNING")[0]["obiettivo"] == "long"
    assert acquisto["side"] == "buy" and acquisto["ordType"] == "post_only" and acquisto["tag"] == "cfbbuy"
    ultimo = fake.ultimo_prezzo(INST)
    assert ultimo - 0.2 < float(acquisto["px"]) < ultimo and not acquisto["reduceOnly"]
    assert 0 < float(acquisto["sz"]) * float(acquisto["px"]) * 0.0001 <= 500

    avanza(b, fake, 900)  # the next bar: a new last price, and the buy follows it at the same size
    (spostato,) = [c[1] for c in fake.chiamate if c[0] == "modifica"]
    assert spostato["newSz"] == acquisto["sz"] and float(spostato["newPx"]) < fake.ultimo_prezzo(INST)

    fake.esegui(INST, alto=0, basso=float(spostato["newPx"]))
    avanza(b, fake, 10, cicli=3)
    assert len(piazzati(fake)) == 1, "filled: no target, no new buy"
    assert b.persone[0].perche == f"test done: long {float(acquisto['sz']):g}"

    riavvio = Bot(b.cfg, fabbrica=lambda *a: fake, ora=lambda: fake.ora_ms)
    riavvio.ciclo()
    avanza(riavvio, fake, 130)
    vendita = piazzati(fake)[-1]
    assert vendita["side"] == "sell" and vendita["ordType"] == "market" and vendita["reduceOnly"]
    assert vendita["sz"] == acquisto["sz"] and fake.pos == {}
    avanza(riavvio, fake, 10, cicli=3)
    assert len(piazzati(fake)) == 2 and riavvio.persone[0].perche == "test done: flat"


def test_test_orders_in_the_dry_run_sends_nothing(log) -> None:
    b, fake = bot(trading=False, prova=True)
    b.ciclo()
    avanza(b, fake, 130)
    assert piazzati(fake) == [] and log.eventi("ordine_simulato", "INFO")[0]["motivo"].startswith("test:")
