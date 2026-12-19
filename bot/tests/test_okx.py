"""The OKX client: requests built and signed, answers checked, errors classified (§3.4, §6.4)."""

from __future__ import annotations

import json

import httpx
import pytest
from okxbot.okx import PERMANENTE, RIFIUTATO, TRANSITORIO, ErroreOkx, Okx, classifica, tipo_strumento


@pytest.mark.parametrize(
    "codice, classe",
    [
        ("50001", TRANSITORIO),
        ("50011", TRANSITORIO),
        ("50102", TRANSITORIO),
        ("51513", TRANSITORIO),
        ("59113", PERMANENTE),
        ("54094", PERMANENTE),
        ("51008", PERMANENTE),
        ("51006", RIFIUTATO),
        ("51024", RIFIUTATO),
    ],
)
def test_error_classes(codice: str, classe: str) -> None:
    assert classifica(codice) == classe


def test_instrument_types() -> None:
    assert tipo_strumento("BTC-USD_UM_XPERP-310404") == "FUTURES"
    assert tipo_strumento("BTC-USDT-SWAP") == "SWAP"
    assert tipo_strumento("BTC-USDT") == "SPOT"


def _client(gestore, chiave: str | None = "k") -> tuple[Okx, list[httpx.Request]]:
    viste: list[httpx.Request] = []

    def trasporto(richiesta: httpx.Request) -> httpx.Response:
        viste.append(richiesta)
        return gestore(richiesta)

    ok = Okx("https://eea.okx.com", chiave, "s" if chiave else None, "f" if chiave else None, nome="USER1")
    ok._c = httpx.Client(base_url="https://eea.okx.com", transport=httpx.MockTransport(trasporto))
    return ok, viste


def test_a_signed_get_carries_the_query_and_no_exptime() -> None:
    ok, viste = _client(lambda r: httpx.Response(200, json={"code": "0", "data": [{"ts": "123"}]}))
    assert ok.ora_server_ms() == 123
    ok.saldo("USDC")
    r = viste[-1]
    assert r.url.path == "/api/v5/account/balance" and r.url.params["ccy"] == "USDC"
    assert r.headers["OK-ACCESS-KEY"] == "k" and r.headers["x-simulated-trading"] == "0"
    assert "expTime" not in r.headers


def test_a_write_carries_exptime_and_a_json_body() -> None:
    ok, viste = _client(lambda r: httpx.Response(200, json={"code": "0", "data": [{"sCode": "0", "ordId": "9"}]}))
    assert ok.piazza(instId="X", side="buy", sz="1")["ordId"] == "9"
    r = viste[-1]
    assert r.method == "POST" and "expTime" in r.headers
    assert json.loads(r.content) == {"instId": "X", "side": "buy", "sz": "1"}


def test_the_order_rows_scode_decides_the_error() -> None:
    risposta = {"code": "1", "msg": "All operations failed", "data": [{"sCode": "51008", "sMsg": "Insufficient"}]}
    ok, _ = _client(lambda r: httpx.Response(200, json=risposta))
    with pytest.raises(ErroreOkx) as e:
        ok.piazza(instId="X")
    assert (e.value.codice, e.value.classe) == ("51008", PERMANENTE)


def test_a_top_level_error_and_a_network_error() -> None:
    ok, _ = _client(lambda r: httpx.Response(200, json={"code": "50011", "msg": "Too Many Requests", "data": []}))
    with pytest.raises(ErroreOkx) as e:
        ok.posizioni()
    assert e.value.classe == TRANSITORIO

    def cade(r):
        raise httpx.ConnectTimeout("slow")

    ok, _ = _client(cade)
    with pytest.raises(ErroreOkx) as e:
        ok.posizioni()
    assert e.value.classe == TRANSITORIO and e.value.codice == "rete"


def test_public_requests_are_not_signed() -> None:
    ok, viste = _client(lambda r: httpx.Response(200, json={"code": "0", "data": [["1", "2"]]}), chiave=None)
    ok.candele("BTC-USDT", "1Dutc", 300)
    assert "OK-ACCESS-KEY" not in viste[-1].headers and viste[-1].url.params["bar"] == "1Dutc"


def test_python_okx_has_no_loguru_sink_left() -> None:
    """Its helpers print the whole signed header (key, passphrase) with their default debug=True."""
    from loguru import logger
    from okx import utils

    utils.get_header("KEY", b"SIG", "ts", "PASSPHRASE", "0")  # the default debug=True
    assert logger._core.handlers == {}
