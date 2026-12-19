"""The order sequence (`python -m okxbot.prova`) against the fake exchange: every step passes, a failure cleans
up, and without TRADING_ENABLED nothing is written."""

from __future__ import annotations

import logging
import re
from dataclasses import replace

import pandas as pd
import pytest
from fake_okx import FakeOkx
from okxbot.ciclo import Bot
from okxbot.config import Config, Utente
from okxbot.okx import TRANSITORIO, ErroreOkx
from okxbot.prova import Prova
from okxbot.registro import leggi_kv
from okxbot.telegram import Telegram
from test_ciclo import INIZIO, INST, giorni, ms, quindici
from test_telegram import Sessione

SCRITTURE = ("piazza", "modifica", "annulla", "annulla_tutto_dopo")


def prova(trading=True, riempie=True, **kw) -> tuple[FakeOkx, Prova]:
    fake = FakeOkx({INST: quindici(), "BTC-USDT": giorni()})
    fake.ora_ms = ms(INIZIO + pd.Timedelta(minutes=15 * 1441)) + 5_000

    def dormi(secondi):
        fake.ora_ms += int(secondi * 1000)
        if riempie:  # the touch trades: an order one tick inside the last price fills
            u = fake.ultimo_prezzo(INST)
            fake.esegui(INST, alto=u + 1, basso=u - 1)

    u = Utente(n=1, slot="ASSET1", inst_id=INST, max_notional=500.0, api_key="k")
    cfg = Config(asset={"ASSET1": INST}, utenti=(u,), trading_abilitato=trading)
    bot = Bot(cfg, fabbrica=lambda *a: fake, ora=lambda: fake.ora_ms)
    return fake, Prova(bot, dormi=dormi, **kw)


@pytest.fixture
def passi(caplog):
    caplog.set_level(logging.INFO, logger="okxbot")
    return lambda: [leggi_kv(r.getMessage())[1] for r in caplog.records if r.getMessage().startswith("passo ")]


def test_every_step_passes_and_it_ends_flat_with_nothing_resting(passi) -> None:
    fake, p = prova()
    fake.pos[INST] = {"pos": "3", "cTime": str(fake.ora_ms), "avgPx": "100000"}  # left open: step 1 closes it
    assert p.esegui()
    esiti = passi()
    assert [e["esito"] for e in esiti] == ["ok"] * 15, esiti
    assert fake.pos == {} and fake.aperti == {}
    nomi = [c[0] for c in fake.chiamate]
    assert nomi.count("modifica") >= 2 and "annulla" in nomi
    assert [c[1:] for c in fake.chiamate if c[0] == "annulla_tutto_dopo"][:2] == [(0, "cfbbuy"), (10, "cfbbuy")]
    piazzati = [c[1] for c in fake.chiamate if c[0] == "piazza"]
    tipi = {(o["side"], o["ordType"], bool(o.get("reduceOnly"))) for o in piazzati}
    assert {
        ("buy", "post_only", False),  # the band buy, the cross, Cancel All After
        ("sell", "post_only", True),  # the take profit, the refusal
        ("sell", "market", True),  # the stop
        ("sell", "post_only", False),  # a short opened
        ("buy", "market", True),  # the short closed
    } <= tipi
    assert "refused by OKX" in esiti[7]["dettaglio"] and "cancelled by OKX" in esiti[8]["dettaglio"]


def test_a_fill_that_never_comes_stops_the_sequence_and_cleans_up(passi) -> None:
    fake, p = prova(riempie=False, attesa_fill_s=60)
    assert not p.esegui()
    assert passi()[-1]["nome"] == "p9_acquisto_maker" and passi()[-1]["esito"] == "failed"
    assert fake.pos == {} and fake.aperti == {}


def test_without_trading_it_only_reads(passi) -> None:
    fake, p = prova(trading=False)
    fake.errori["stato_sistema"] = ErroreOkx("50011", "Too Many Requests", "/api/v5/system/status", TRANSITORIO)
    assert p.esegui()
    assert [e["nome"] for e in passi()] == ["p0_letture"]
    assert not [c for c in fake.chiamate if c[0] in SCRITTURE]


def test_every_fill_reaches_telegram_in_the_bots_own_words(passi, caplog) -> None:
    fake, p = prova()
    s = Sessione()
    cfg = replace(p.bot.cfg, telegram_token="T0K", telegram_chat_id="999")
    Telegram(cfg, p.bot, s).collega()
    assert p.esegui()
    n = [c[1] for c in fake.chiamate if c[0] == "piazza"][-1]["sz"]
    assert int(n) > 2
    attesi = [
        f"order test on {INST} started: real orders",
        f"USER1: bought {n} contracts of {INST} at PX (buy at the lower band)",
        f"USER1: sold {int(n) - 1} contracts of {INST} at PX (take profit at the upper band)",
        f"USER1: stop on {INST}: sold 1 of 1 contracts at market (filled)",
        f"USER1: sold 1 contracts of {INST} at PX (stop)",
        f"USER1: sold {n} contracts of {INST} at PX (test: opens a short)",
        f"USER1: close a short on {INST}: bought {n} of {n} contracts at market (filled)",
        f"USER1: bought {n} contracts of {INST} at PX (close a short)",
        "order test finished: ok",
    ]
    assert [re.sub(r"at \d[\d.]*", "at PX", t) for chat, t in s.inviati if chat == "999"] == attesi
    assert caplog.text.count("messaggio_inviato") == len(attesi)
