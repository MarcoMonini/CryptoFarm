"""The only module that talks to OKX: one method per v5 endpoint the bot uses (§3.2, §3.4, §6).

Built on `python-okx` (§3.7): its client holds the HTTP/2 connection and its `utils` sign the
requests. The request itself is assembled here, for three things the library does not do:

- an **`expTime`** header on place, amend and cancel (§6.2): a request that arrives late is dropped
  by OKX instead of acting on a stale band;
- a **timeout** on every call, so a slow answer costs one cycle, never a hung bot;
- **every answer checked**: `code == "0"`, and for an order the `sCode` of its row. Anything else
  raises `ErroreOkx`, classified (§3.4):
  - `TRANSITORIO` — network, rate limit, clock, too many amends: retried at the next cycle;
  - `PERMANENTE` — KYC, permissions, a bad key, insufficient balance, the cool-off: the user stops
    trading and an alert is sent;
  - `RIFIUTATO` — any other refusal of one order (a price limit, a post-only that would cross): that
    order is tried again at the next cycle, within the action cap.

Live trading only: there is no demo phase (user, 2026-12-12), so the `x-simulated-trading` header is
always 0.
"""

from __future__ import annotations

import json
import time

import httpx
from loguru import logger as _loguru
from okx import utils as okx_utils
from okx.okxclient import OkxClient

from okxbot.registro import kv, logger

# python-okx writes the whole signed header (key, signature, passphrase) to loguru's stderr sink whenever a
# helper runs with its default `debug=True`. The bot always passes False; with no sink left, a future call
# that forgets cannot print a secret either.
_loguru.remove()

TRANSITORIO = "transitorio"
PERMANENTE = "permanente"
RIFIUTATO = "rifiutato"

# §6.4: 50001 service unavailable, 50004 timeout, 50011 rate limit, 50013 busy, 50026 system error,
# 50102 timestamp expired, 51513 too many amends in flight, 50061 order rate limit.
CODICI_TRANSITORI = {"50001", "50004", "50011", "50013", "50026", "50061", "50102", "51513"}
# 59113 KYC, 54094 cool-off, 51008 insufficient balance, 50100/50101 account frozen or key env,
# 50103-50105/50111-50114 the key, signature or passphrase, 50119/50120 key permissions.
CODICI_PERMANENTI = {
    "59113",
    "54094",
    "51008",
    "50100",
    "50101",
    "50103",
    "50104",
    "50105",
    "50111",
    "50112",
    "50113",
    "50114",
    "50119",
    "50120",
}
SCADENZA_MS = 5_000  # expTime: a write that reaches OKX more than 5 s after it was sent is dropped
TIMEOUT_S = 5.0

_log = logger("okx")


def classifica(codice: str) -> str:
    if codice in CODICI_TRANSITORI:
        return TRANSITORIO
    if codice in CODICI_PERMANENTI:
        return PERMANENTE
    return RIFIUTATO


class ErroreOkx(Exception):
    def __init__(self, codice: str, messaggio: str, percorso: str, classe: str | None = None):
        self.codice = codice
        self.messaggio = messaggio
        self.percorso = percorso
        self.classe = classe or classifica(codice)
        dove = percorso.removeprefix("/api/v5/")
        cosa = f"no answer from OKX, {messaggio}" if codice == "rete" else f"OKX error {codice}, {messaggio.strip()}"
        super().__init__(f"{cosa} ({dove})")


def tipo_strumento(inst_id: str) -> str:
    """OKX's `instType` from the `instId`: a perpetual swap ends in -SWAP, an X-Perp is a FUTURES."""
    if inst_id.endswith("-SWAP"):
        return "SWAP"
    return "FUTURES" if inst_id.count("-") >= 2 else "SPOT"


class Okx:
    """One client per account (or the public one, without a key)."""

    def __init__(
        self,
        url_base: str,
        chiave: str | None = None,
        segreto: str | None = None,
        frase: str | None = None,
        nome: str = "pubblico",
    ):
        self._chiave, self._segreto, self._frase = chiave, segreto, frase
        self.nome = nome
        self._c: httpx.Client = OkxClient(flag="0", base_api=url_base)
        self._c.timeout = httpx.Timeout(TIMEOUT_S)

    # ------------------------------------------------------------------ plumbing

    def _richiesta(self, metodo: str, percorso: str, parametri: dict | None = None, scrive: bool = False) -> list:
        parametri = {k: v for k, v in (parametri or {}).items() if v is not None and v != ""}
        cammino = percorso + (okx_utils.parse_params_to_str(parametri) if metodo == "GET" and parametri else "")
        corpo = json.dumps(parametri) if metodo == "POST" else ""
        if self._chiave:
            ts = okx_utils.get_timestamp()
            firma = okx_utils.sign(okx_utils.pre_hash(ts, metodo, cammino, corpo, False), self._segreto)
            intestazioni = okx_utils.get_header(self._chiave, firma, ts, self._frase, "0", False)
        else:
            intestazioni = okx_utils.get_header_no_sign("0", False)
        if scrive:
            intestazioni["expTime"] = str(int(time.time() * 1000) + SCADENZA_MS)
        inizio = time.monotonic()
        try:
            risposta = self._c.request(metodo, cammino, content=corpo or None, headers=intestazioni)
            dati = risposta.json()
        except (httpx.HTTPError, ValueError) as e:
            _log.debug(
                kv("richiesta_fallita", conto=self.nome, metodo=metodo, percorso=percorso, errore=type(e).__name__)
            )
            raise ErroreOkx("rete", f"{type(e).__name__}: {e}", percorso, TRANSITORIO) from e
        ms = int((time.monotonic() - inizio) * 1000)
        codice = str(dati.get("code", ""))
        righe = dati.get("data") or []
        _log.debug(
            kv("richiesta", conto=self.nome, metodo=metodo, percorso=percorso, codice=codice, righe=len(righe), ms=ms)
        )
        if codice != "0":
            # An order endpoint puts the reason in the row's sCode/sMsg; the top level says only "1".
            if righe and isinstance(righe[0], dict) and str(righe[0].get("sCode", "0")) != "0":
                raise ErroreOkx(str(righe[0]["sCode"]), str(righe[0].get("sMsg", "")), percorso)
            raise ErroreOkx(codice, str(dati.get("msg", "")), percorso)
        for riga in righe:
            if isinstance(riga, dict) and str(riga.get("sCode", "0")) != "0":
                raise ErroreOkx(str(riga["sCode"]), str(riga.get("sMsg", "")), percorso)
        return righe

    # ------------------------------------------------------------------ public

    def candele(self, inst_id: str, bar: str, limit: int, after: str | None = None) -> list[list[str]]:
        """Newest first: `[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]`, `ts` the candle's open in ms."""
        return self._richiesta(
            "GET", "/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": limit, "after": after}
        )

    def strumento(self, inst_id: str) -> dict | None:
        righe = self._richiesta(
            "GET", "/api/v5/public/instruments", {"instType": tipo_strumento(inst_id), "instId": inst_id}
        )
        return righe[0] if righe else None

    def ora_server_ms(self) -> int:
        return int(self._richiesta("GET", "/api/v5/public/time")[0]["ts"])

    def stato_sistema(self) -> list[dict]:
        return self._richiesta("GET", "/api/v5/system/status")

    # ------------------------------------------------------------------ account

    def config_conto(self) -> dict:
        return self._richiesta("GET", "/api/v5/account/config")[0]

    def strumenti_conto(self, inst_id: str) -> list[dict]:
        return self._richiesta(
            "GET", "/api/v5/account/instruments", {"instType": tipo_strumento(inst_id), "instId": inst_id}
        )

    def leva(self, inst_id: str) -> list[dict]:
        return self._richiesta("GET", "/api/v5/account/leverage-info", {"instId": inst_id, "mgnMode": "isolated"})

    def saldo(self, valuta: str) -> dict:
        righe = self._richiesta("GET", "/api/v5/account/balance", {"ccy": valuta})
        return righe[0] if righe else {}

    def posizioni(self) -> list[dict]:
        return self._richiesta("GET", "/api/v5/account/positions")

    def ordini_aperti(self, inst_type: str, after: str | None = None) -> list[dict]:
        return self._richiesta(
            "GET", "/api/v5/trade/orders-pending", {"instType": inst_type, "after": after, "limit": 100}
        )

    def storico_ordini(self, inst_type: str, before: str | None = None, after: str | None = None) -> list[dict]:
        """The last 7 days of completed orders, newest first; `before` = newer than that ordId."""
        return self._richiesta(
            "GET",
            "/api/v5/trade/orders-history",
            {"instType": inst_type, "before": before, "after": after, "limit": 100},
        )

    def archivio_ordini(self, inst_type: str, after: str | None = None) -> list[dict]:
        """The last 3 months of completed orders, newest first; `after` = older than that ordId."""
        return self._richiesta(
            "GET", "/api/v5/trade/orders-history-archive", {"instType": inst_type, "after": after, "limit": 100}
        )

    def bollette_funding(self, inst_type: str, before: str | None = None) -> list[dict]:
        """Funding payments (bill type 8: subtypes 173 paid, 174 received), newest first (§6.3)."""
        return self._richiesta(
            "GET", "/api/v5/account/bills", {"instType": inst_type, "type": 8, "before": before, "limit": 100}
        )

    # ------------------------------------------------------------------ trade

    def ordine(self, inst_id: str, cl_ord_id: str) -> dict | None:
        righe = self._richiesta("GET", "/api/v5/trade/order", {"instId": inst_id, "clOrdId": cl_ord_id})
        return righe[0] if righe else None

    def piazza(self, **parametri) -> dict:
        return self._richiesta("POST", "/api/v5/trade/order", parametri, scrive=True)[0]

    def modifica(self, **parametri) -> dict:
        return self._richiesta("POST", "/api/v5/trade/amend-order", parametri, scrive=True)[0]

    def annulla(self, inst_id: str, cl_ord_id: str) -> dict:
        return self._richiesta(
            "POST", "/api/v5/trade/cancel-order", {"instId": inst_id, "clOrdId": cl_ord_id}, scrive=True
        )[0]

    def annulla_tutto_dopo(self, secondi: int, tag: str) -> dict:
        return self._richiesta("POST", "/api/v5/trade/cancel-all-after", {"timeOut": str(secondi), "tag": tag})[0]
