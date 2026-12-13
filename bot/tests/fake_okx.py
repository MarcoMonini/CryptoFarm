"""An in-memory OKX for the bot's tests: the same method names as `okxbot.okx.Okx`, no network.

Candles come from DataFrames and a clock the test moves; the row whose candle has not closed by the
clock is returned with `confirm = 0`, as OKX does. Orders rest in a book: a post-only that would cross
is accepted and then cancelled (§6.2), a market order fills at once at the last price, and `esegui`
fills the resting ones against a bar's high and low.
"""

from __future__ import annotations

import itertools

import pandas as pd
from okxbot.okx import RIFIUTATO, ErroreOkx

QUINDICI = 15 * 60 * 1000
GIORNO = 86_400_000


def strumento_btc(**extra) -> dict:
    return {
        "instId": "BTC-USD_UM_XPERP-310404",
        "instType": "FUTURES",
        "state": "live",
        "ctType": "linear",
        "settleCcy": "USD",  # USD-margined: the account picks the coin
        "ctVal": "0.0001",
        "lotSz": "1",
        "minSz": "1",
        "tickSz": "0.1",
        "lever": "50",
        **extra,
    }


class FakeOkx:
    def __init__(self, mercati: dict[str, pd.DataFrame] | None = None, ora_ms: int = 0, uid: str = "u1"):
        self.mercati = mercati or {}  # instId -> candles indexed by open time (15m), or 1Dutc for BTC-USDT
        self.ora_ms = ora_ms
        self.ora_server_scarto_ms = 0
        self.strumenti = {"BTC-USD_UM_XPERP-310404": strumento_btc()}
        self.config = {"acctLv": "2", "posMode": "net_mode", "uid": uid, "kycLv": "2", "settleCcy": "USDC"}
        self.leve = {"BTC-USD_UM_XPERP-310404": "1"}
        self.conto_strumenti = {"BTC-USD_UM_XPERP-310404"}
        self.saldo_usdc = {"eq": "1000", "availEq": "1000"}
        self.pos: dict[str, dict] = {}
        self.aperti: dict[str, dict] = {}
        self.storico: list[dict] = []  # completed orders, oldest first
        self.stato: list[dict] = []
        self.chiamate: list[tuple] = []
        self.caa: list[tuple] = []
        self.caa_scade: tuple[int, str] | None = None  # (deadline ms, tag) of the armed Cancel All After
        self.errori: dict[str, ErroreOkx] = {}  # method -> error raised at its next call
        self._id = itertools.count(1)

    # ------------------------------------------------------------------ helpers

    def _chiama(self, nome: str, *args) -> None:
        if self.caa_scade and self.ora_ms >= self.caa_scade[0]:  # the timer ran out unrenewed
            for cl in [cl for cl, o in self.aperti.items() if o["tag"] == self.caa_scade[1]]:
                o = self.aperti.pop(cl)
                o["state"] = "canceled"
                self.storico.append(o)
            self.caa_scade = None
        self.chiamate.append((nome, *args))
        if nome in self.errori:
            raise self.errori.pop(nome)

    def ultimo_prezzo(self, inst_id: str) -> float:
        df = self.mercati[inst_id]
        visibili = df[df.index.asi8 // 1_000_000 <= self.ora_ms]
        return float(visibili["Close"].iloc[-1])

    # ------------------------------------------------------------------ public

    def candele(self, inst_id, bar, limit, after=None):
        self._chiama("candele", inst_id, bar, limit, after)
        df = self.mercati[inst_id]
        durata = GIORNO if bar == "1Dutc" else QUINDICI
        aperture = df.index.asi8 // 1_000_000
        df = df[aperture <= self.ora_ms].iloc[-1440:]
        righe = []
        for t, r in zip(df.index.asi8 // 1_000_000, df.itertuples()):
            conferma = "1" if t + durata <= self.ora_ms else "0"
            righe.append([str(t), str(r.Open), str(r.High), str(r.Low), str(r.Close), "1", "1", "1", conferma])
        righe.reverse()
        if after is not None:
            righe = [r for r in righe if int(r[0]) < int(after)]
        return righe[:limit]

    def strumento(self, inst_id):
        self._chiama("strumento", inst_id)
        return self.strumenti.get(inst_id)

    def ora_server_ms(self):
        self._chiama("ora_server_ms")
        return self.ora_ms + self.ora_server_scarto_ms

    def stato_sistema(self):
        self._chiama("stato_sistema")
        return self.stato

    # ------------------------------------------------------------------ account

    def config_conto(self):
        self._chiama("config_conto")
        return self.config

    def strumenti_conto(self, inst_id):
        self._chiama("strumenti_conto", inst_id)
        return [{"instId": inst_id}] if inst_id in self.conto_strumenti else []

    def leva(self, inst_id):
        self._chiama("leva", inst_id)
        return [{"instId": inst_id, "mgnMode": "isolated", "posSide": "net", "lever": self.leve.get(inst_id, "10")}]

    def saldo(self, valuta):
        self._chiama("saldo", valuta)
        return {"totalEq": self.saldo_usdc["eq"], "details": [{"ccy": "USDC", **self.saldo_usdc}]}

    def posizioni(self):
        self._chiama("posizioni")
        return [dict(p, instId=i) for i, p in self.pos.items() if float(p["pos"]) != 0]

    def ordini_aperti(self, inst_type, after=None):
        self._chiama("ordini_aperti", inst_type)
        return [dict(o) for o in sorted(self.aperti.values(), key=lambda o: -int(o["ordId"]))]

    def storico_ordini(self, inst_type, before=None, after=None):
        self._chiama("storico_ordini", inst_type, before)
        righe = [o for o in reversed(self.storico)]
        if before is not None:
            righe = [o for o in righe if int(o["ordId"]) > int(before)]
        return righe[:100]

    def archivio_ordini(self, inst_type, after=None):
        self._chiama("archivio_ordini", inst_type, after)
        righe = [o for o in reversed(self.storico)]
        if after is not None:
            righe = [o for o in righe if int(o["ordId"]) < int(after)]
        return righe[:100]

    def bollette_funding(self, inst_type, before=None):
        self._chiama("bollette_funding", inst_type, before)
        return []

    # ------------------------------------------------------------------ trade

    def ordine(self, inst_id, cl_ord_id):
        self._chiama("ordine", inst_id, cl_ord_id)
        if cl_ord_id in self.aperti:
            return dict(self.aperti[cl_ord_id])
        for o in reversed(self.storico):
            if o["clOrdId"] == cl_ord_id:
                return dict(o)
        return None

    def piazza(self, **p):
        self._chiama("piazza", p)
        attuale = float(self.pos.get(p["instId"], {}).get("pos", "0"))
        if p.get("reduceOnly") and (attuale <= 0 if p["side"] == "sell" else attuale >= 0):
            raise ErroreOkx("51169", "no position in this direction to reduce", "/api/v5/trade/order", RIFIUTATO)
        o = {
            "ordId": str(next(self._id)),
            "clOrdId": p["clOrdId"],
            "instId": p["instId"],
            "side": p["side"],
            "ordType": p["ordType"],
            "px": p.get("px", ""),
            "sz": p["sz"],
            "accFillSz": "0",
            "avgPx": "",
            "state": "live",
            "fillTime": "",
            "reduceOnly": str(p.get("reduceOnly", False)).lower(),
            "tag": p.get("tag", ""),
            "cTime": str(self.ora_ms),
        }
        prezzo = self.ultimo_prezzo(p["instId"])
        if p["ordType"] == "market":
            self._riempi(o, float(o["sz"]), prezzo)
        elif p["ordType"] == "post_only" and (
            (p["side"] == "buy" and float(p["px"]) >= prezzo) or (p["side"] == "sell" and float(p["px"]) <= prezzo)
        ):
            o["state"] = "canceled"  # accepted, then cancelled: it would have taken liquidity
            self.storico.append(o)
        else:
            self.aperti[o["clOrdId"]] = o
        return {"ordId": o["ordId"], "clOrdId": o["clOrdId"], "sCode": "0"}

    def modifica(self, **p):
        self._chiama("modifica", p)
        o = self.aperti[p["clOrdId"]]
        if "newPx" in p:
            o["px"] = p["newPx"]
        if "newSz" in p:
            o["sz"] = p["newSz"]
        return {"clOrdId": o["clOrdId"], "sCode": "0"}

    def annulla(self, inst_id, cl_ord_id):
        self._chiama("annulla", inst_id, cl_ord_id)
        o = self.aperti.pop(cl_ord_id)
        o["state"] = "canceled"
        self.storico.append(o)
        return {"clOrdId": cl_ord_id, "sCode": "0"}

    def annulla_tutto_dopo(self, secondi, tag):
        self._chiama("annulla_tutto_dopo", secondi, tag)
        self.caa.append((self.ora_ms, secondi, tag))
        self.caa_scade = (self.ora_ms + secondi * 1000, tag) if secondi else None
        return {"triggerTime": str(self.ora_ms + secondi * 1000), "tag": tag}

    # ------------------------------------------------------------------ the market moving

    def _riempi(self, o: dict, sz: float, prezzo: float) -> None:
        inst = o["instId"]
        attuale = float(self.pos.get(inst, {}).get("pos", "0"))
        if o["reduceOnly"] == "true":
            sz = min(sz, abs(attuale))
        segno = 1 if o["side"] == "buy" else -1
        nuova = attuale + segno * sz
        if attuale == 0 and nuova != 0:
            self.pos[inst] = {"pos": str(nuova), "cTime": str(self.ora_ms), "avgPx": str(prezzo)}
        elif nuova == 0:
            self.pos.pop(inst, None)
        else:
            self.pos[inst]["pos"] = str(nuova)
        o["accFillSz"] = str(float(o["accFillSz"]) + sz)
        o["avgPx"] = str(prezzo)
        o["fillTime"] = str(self.ora_ms)
        o["state"] = "filled" if float(o["accFillSz"]) >= float(o["sz"]) else "partially_filled"
        if o["state"] == "filled" or o["ordType"] == "market":
            self.aperti.pop(o["clOrdId"], None)
            self.storico.append(o)

    def esegui(self, inst_id: str, alto: float, basso: float, quota: float = 1.0) -> None:
        """The price touches `alto` and `basso`: resting orders at those prices fill (a share `quota` of each)."""
        for o in list(self.aperti.values()):
            if o["instId"] != inst_id:
                continue
            px = float(o["px"])
            if (o["side"] == "buy" and basso <= px) or (o["side"] == "sell" and alto >= px):
                resto = float(o["sz"]) - float(o["accFillSz"])
                self._riempi(o, max(1.0, round(resto * quota)), px)
