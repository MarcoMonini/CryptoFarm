"""The start-up checks: an asset down, a user refused, each with what to fix (§3.4, §3.8)."""

from __future__ import annotations

import pytest
from fake_okx import FakeOkx, strumento_btc
from okxbot.avvio import Rifiuto, leva_da_usare, verifica_asset, verifica_utente
from okxbot.config import Ripiego, Utente

INST = "BTC-USD_UM_XPERP-310404"


def utente(**kw) -> Utente:
    return Utente(n=1, slot="ASSET1", inst_id=INST, max_notional=500, api_key="k", segreto="s", frase="f", **kw)


def test_the_instrument_is_read_from_the_api() -> None:
    s = verifica_asset(FakeOkx(), INST)
    assert (s.ct_val, s.lot_sz, s.min_sz, s.tick_sz, s.leva_max, s.valuta) == (0.0001, 1, 1, 0.1, 50, "USD")


@pytest.mark.parametrize(
    "cambio, motivo",
    [
        (None, "does not exist"),
        (dict(state="suspend"), "not live"),
        (dict(ctType="inverse"), "linear"),
        (dict(settleCcy="BTC"), "USD coin"),
        (dict(lotSz="0"), "implausible"),
        (dict(tickSz="nan"), "implausible"),
        (dict(ctVal="inf"), "implausible"),
        (dict(minSz="-1"), "implausible"),
        (dict(lotSz="abc"), "incomplete"),
    ],
)
def test_an_unusable_asset_is_refused(cambio, motivo) -> None:
    f = FakeOkx()
    f.strumenti[INST] = None if cambio is None else strumento_btc(**cambio)
    with pytest.raises(Rifiuto, match=motivo):
        verifica_asset(f, INST)


def test_a_good_account_passes_and_gives_its_uid() -> None:
    f = FakeOkx(uid="42")
    assert verifica_utente(f, utente(), verifica_asset(f, INST), 1) == ("42", "USDC")


def test_the_margin_coin_of_a_usd_margined_contract_is_the_accounts_settle_currency() -> None:
    # The X-Perp's instrument says "USD", the class; the coin is the account's. A balance looked up in
    # "USD" found nothing on the first real run (2026-12-13).
    f = FakeOkx(uid="42")
    f.config["settleCcy"] = "USDG"
    assert verifica_utente(f, utente(), verifica_asset(f, INST), 1) == ("42", "USDG")
    f.strumenti[INST] = strumento_btc(settleCcy="USDC")  # a contract margined in one coin keeps it
    assert verifica_utente(f, utente(), verifica_asset(f, INST), 1) == ("42", "USDC")


@pytest.mark.parametrize(
    "prepara, motivo",
    [
        (lambda f: f.config.update(acctLv="1"), "Futures mode"),
        (lambda f: f.config.update(posMode="long_short_mode"), "net mode"),
        (lambda f: f.config.update(kycLv="1"), "KYC"),
        (lambda f: f.config.pop("settleCcy"), "settle currency for USD-margined contracts is 'unset'"),
        (lambda f: f.config.update(settleCcy="EUR"), "choose one of"),
        (lambda f: f.leve.update({INST: "3"}), "set it to 1"),
        (lambda f: f.conto_strumenti.clear(), "may trade"),
        (lambda f: f.pos.update({"ETH-X": {"pos": "2", "cTime": "1"}}), "close that position by hand"),
    ],
)
def test_each_refusal_names_what_to_fix(prepara, motivo) -> None:
    f = FakeOkx()
    prepara(f)
    with pytest.raises(Rifiuto, match=motivo):
        verifica_utente(f, utente(), verifica_asset(f, INST), 1)


def test_a_leverage_over_the_instruments_maximum_falls_back_to_one() -> None:
    s = verifica_asset(FakeOkx(), INST)
    assert leva_da_usare(utente(leva=3), s) == (3, None)
    assert leva_da_usare(utente(leva=80), s) == (1, Ripiego("USER1_LEVERAGE", "80", "1"))
    # Fallen back to 1 on an account set to 3: refused, not traded at a size nobody asked for.
    f = FakeOkx()
    f.leve[INST] = "3"
    with pytest.raises(Rifiuto):
        verifica_utente(f, utente(leva=80), s, 1)
