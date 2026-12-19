"""One user's account, read every cycle (§3.2 step 2, the account checks of step 3).

The wallet is the truth (§3.4): the position, whoever opened it, is the strategy's position. What the
cycle reads, per user: the balance in the instrument's margin coin, the position and its `cTime`, the
open orders, and the order history — the last 3 months paged at the first cycle, then only the orders
newer than the newest one held.

Own orders are told from the owner's by their `clOrdId` prefix, `cfb<n>u` for USER<n> (the trailing
`u` keeps USER1 from claiming USER12's orders). The bot amends and cancels only its own.

Checks that stop the user's cycle: an answer cut short is paged to its end; an open order on another
instrument, or a new completed one, fails it. One reading of the specification: the 3-month archive
loaded at the start is **filtered** to the instrument rather than checked, because an account whose
user was moved from one asset to another (§3.8) would otherwise be refused for three months after the
old position was closed by hand. The orders that arrive while the bot runs are checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from okxbot.okx import tipo_strumento
from okxbot.registro import kv, logger

RUOLI = {
    "b": "buy at the lower band",
    "t": "take profit at the upper band",
    "s": "stop",
    "c": "close a short",
    "f": "flat",
}
TRE_MESI_MS = 92 * 86_400_000
LETTURE_MAX = 3  # readings of the account in one cycle while its position keeps moving


def prefisso(n: int) -> str:
    return f"cfb{n}u"


class ErroreConto(Exception):
    """A check on the account failed: the user's cycle stops here and starts again at the next one."""


def _f(x, default: float = 0.0) -> float:
    """A number from OKX, or `default`: "nan" and "inf" parse as floats and would slip through every gate."""
    try:
        valore = float(x) if x not in (None, "") else default
    except (TypeError, ValueError):
        return default
    return valore if math.isfinite(valore) else default


def _i(x) -> int | None:
    try:
        return int(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Ordine:
    ord_id: str
    cl_ord_id: str
    inst_id: str
    lato: str  # buy / sell
    tipo: str  # post_only, limit, market, ...
    prezzo: float
    sz: float
    riempito: float
    stato: str  # live, partially_filled, filled, canceled
    ultimo_fill_ms: int | None
    solo_riduzione: bool
    tag: str
    creato_ms: int | None
    prezzo_medio: float = float("nan")  # the average fill price

    @classmethod
    def da_okx(cls, d: dict) -> Ordine:
        return cls(
            ord_id=str(d.get("ordId", "")),
            cl_ord_id=str(d.get("clOrdId", "")),
            inst_id=str(d.get("instId", "")),
            lato=str(d.get("side", "")),
            tipo=str(d.get("ordType", "")),
            prezzo=_f(d.get("px"), float("nan")),
            sz=_f(d.get("sz")),
            riempito=_f(d.get("accFillSz")),
            stato=str(d.get("state", "")),
            ultimo_fill_ms=_i(d.get("fillTime")),
            solo_riduzione=str(d.get("reduceOnly", "")).lower() == "true",
            tag=str(d.get("tag", "")),
            creato_ms=_i(d.get("cTime")),
            prezzo_medio=_f(d.get("avgPx"), float("nan")),
        )

    def ruolo(self, pref: str) -> str | None:
        """The role letter of one of the bot's own orders (`b`, `t`, `s`, `c`, `f`), None for the owner's."""
        if not self.cl_ord_id.startswith(pref) or len(self.cl_ord_id) <= len(pref):
            return None
        return self.cl_ord_id[len(pref)]


@dataclass(frozen=True)
class Istantanea:
    valuta: str
    equity: float
    margine_libero: float
    pos: float  # contracts, signed: > 0 long, < 0 short (net mode)
    apertura_pos_ms: int | None  # the position's cTime
    prezzo_medio: float | None
    aperti: tuple[Ordine, ...]  # pending on the instrument, the bot's and the owner's
    storico: tuple[Ordine, ...]  # completed on the instrument, newest first
    altre_posizioni: tuple[tuple[str, float], ...]  # (instId, pos) on any other instrument

    def propri(self, pref: str) -> list[Ordine]:
        return [o for o in self.aperti if o.ruolo(pref) is not None]

    def uscita_dopo(self, inizio_ms: int) -> bool:
        """A sell filled at or after `inizio_ms`, by the bot or the owner: an exit in this candle (§3.1)."""
        return any(
            o.lato == "sell" and o.riempito > 0 and (o.ultimo_fill_ms or 0) >= inizio_ms
            for o in (*self.aperti, *self.storico)
        )


class Conto:
    def __init__(self, client, inst_id: str, valuta: str, nome: str):
        self.client, self.inst_id, self.valuta, self.nome = client, inst_id, valuta, nome
        self.inst_type = tipo_strumento(inst_id)
        self.storico: list[Ordine] = []  # newest first
        self.nuovi: list[Ordine] = []  # the orders completed since the previous read, oldest first
        self._aperti: list[Ordine] = []  # open at the previous read
        self._caricato = False
        self._completa = True
        self._log = logger(f"utente.{nome}")

    def leggi(self, ora_ms: int) -> Istantanea:
        """The account at one moment. It takes several requests, and an order can fill between them: the
        position would still read flat with the buy already gone from the book, and the bot would buy twice.
        So the position is read again at the end, and everything is read anew if it moved."""
        if self._completa:  # a reading cut short by an error hands its orders to the next one
            self.nuovi = []
        self._completa = False
        for _ in range(LETTURE_MAX):
            snap = self._leggi(ora_ms)
            if self._posizione()[0] == snap.pos:
                self._completa = True
                return snap
            self._log.info(kv("conto_riletto", nota="the position moved while the account was read"))
        raise ErroreConto("the position kept moving while the account was read")

    def _posizione(self) -> tuple[float, int | None, float | None, list[tuple[str, float]]]:
        pos, apertura, medio, altre = 0.0, None, None, []
        for p in self.client.posizioni():
            quanto = _f(p.get("pos"))
            if p.get("instId") == self.inst_id:
                pos += quanto
                apertura = _i(p.get("cTime")) if quanto else apertura
                medio = _f(p.get("avgPx"), float("nan")) if quanto else medio
            elif quanto:
                altre.append((str(p.get("instId")), quanto))
        return pos, apertura, medio, altre

    def _leggi(self, ora_ms: int) -> Istantanea:
        saldo = self.client.saldo(self.valuta)
        riga = next((d for d in saldo.get("details", []) if d.get("ccy") == self.valuta), None)
        if riga is None:
            raise ErroreConto(f"the balance has no {self.valuta}: the margin coin of {self.inst_id}")
        equity = _f(riga.get("eq"))
        libero = _f(riga.get("availEq"), _f(riga.get("availBal")))

        pos, apertura, medio, altre = self._posizione()

        aperti = self._tutte_le_pagine(lambda after: self.client.ordini_aperti(self.inst_type, after=after))
        estranei = [o for o in aperti if o.inst_id != self.inst_id]
        if estranei:
            raise ErroreConto(
                f"an open order on another instrument: {estranei[0].inst_id} "
                f"({estranei[0].cl_ord_id or estranei[0].ord_id})"
            )

        self._aggiorna_storico(ora_ms)
        self._aperti = aperti
        snap = Istantanea(
            self.valuta,
            equity,
            libero,
            pos,
            apertura,
            medio,
            tuple(aperti),
            tuple(self.storico),
            tuple(altre),
        )
        self._log.debug(
            kv(
                "conto",
                equity=equity,
                libero=libero,
                valuta=self.valuta,
                pos=pos,
                apertura_pos=apertura,
                prezzo_medio=medio,
                ordini_aperti=len(aperti),
                storico=len(self.storico),
            )
        )
        return snap

    def _tutte_le_pagine(self, chiama) -> list[Ordine]:
        righe, after = [], None
        while True:
            pagina = chiama(after)
            righe.extend(Ordine.da_okx(d) for d in pagina)
            if len(pagina) < 100:
                return righe
            after = pagina[-1]["ordId"]

    def _aggiorna_storico(self, ora_ms: int) -> None:
        if not self._caricato:
            tutti = self._tutte_le_pagine(lambda after: self.client.archivio_ordini(self.inst_type, after=after))
            propri = [o for o in tutti if o.inst_id == self.inst_id]
            self.storico = sorted(propri, key=lambda o: int(o.ord_id or 0), reverse=True)
            self._caricato = True
            self._log.info(
                kv("storico_caricato", ordini=len(self.storico), altri_strumenti_ignorati=len(tutti) - len(propri))
            )
            return
        nuovi: list[Ordine] = []
        # An order can complete after a newer one did (the owner's, placed and cancelled while the bot's buy
        # rested), so the reading starts under the oldest order still open at the previous read.
        soglia = min((int(o.ord_id or 0) for o in self._aperti), default=math.inf)
        before = next((o.ord_id for o in self.storico if int(o.ord_id or 0) < soglia), None)
        while True:
            pagina = self.client.storico_ordini(self.inst_type, before=before)
            nuovi.extend(Ordine.da_okx(d) for d in pagina)
            if len(pagina) < 100:
                break
            before = max(pagina, key=lambda d: int(d["ordId"]))["ordId"]
        visti = {o.ord_id for o in self.storico}
        nuovi = [o for o in nuovi if o.ord_id not in visti]
        estranei = [o for o in nuovi if o.inst_id != self.inst_id]
        if estranei:
            raise ErroreConto(f"a new order on another instrument: {estranei[0].inst_id}")
        self.nuovi = sorted([*self.nuovi, *nuovi], key=lambda o: int(o.ord_id or 0))
        if nuovi:
            self.storico = sorted([*nuovi, *self.storico], key=lambda o: int(o.ord_id or 0), reverse=True)
            self.storico = [o for o in self.storico if (o.creato_ms or ora_ms) >= ora_ms - TRE_MESI_MS]
            for o in sorted(nuovi, key=lambda o: int(o.ord_id or 0)):
                self._log.debug(
                    kv(
                        "ordine_concluso",
                        cl_ord_id=o.cl_ord_id or None,
                        lato=o.lato,
                        tipo=o.tipo,
                        stato=o.stato,
                        riempito=o.riempito,
                        prezzo=o.prezzo,
                    )
                )
