"""Sending one user's orders to OKX, and reading each one back (§3.3, §3.4, §6.2).

An OKX answer only says the request arrived. An order counts as placed, amended or cancelled once it
has been **read back** in that state: a post-only that would have crossed is accepted and then
cancelled, and only the read-back says so. Every write is logged at INFO with what was read back.

Errors (`okx.ErroreOkx`):
- **permanent** (KYC, permissions, balance, a bad key) → `UtenteFermo`: the user stops trading and an
  alert goes out;
- **transient** (network, rate limit, clock) → re-raised: the rest of this cycle's writes wait for the
  next cycle;
- **rejected** (one order refused) → logged, the next operation goes on; the reconciler tries again at
  the next cycle.

**The action cap**: at most `TETTO_AZIONI` post-only placements and amends a minute per user (user,
2026-12-12). It is there for a reconciler running in circles (a post-only re-sent and cancelled
forever), so reduce-only market orders and cancels do not count: a stop re-sent during a crash must
never be the thing the cap stops.
"""

from __future__ import annotations

from collections import deque

from okxbot.avvio import Strumento
from okxbot.conto import Ordine
from okxbot.okx import PERMANENTE, TRANSITORIO, ErroreOkx
from okxbot.ordini import COMPRA_BANDA, TAG_ACQUISTI, Operazione, formato, id_ordine
from okxbot.registro import kv, logger

TETTO_AZIONI = 10
FINESTRA_MS = 60_000


class UtenteFermo(Exception):
    """The user stops trading until a restart or `/resume`: a permanent error or the action cap."""


class Esecutore:
    def __init__(self, client, nome: str, strumento: Strumento, pref: str):
        self.client, self.nome, self.s, self.pref = client, nome, strumento, pref
        self._azioni: deque[int] = deque()
        self._progressivo = 0
        self._sospesi: dict[tuple, str] = {}  # a desired order whose placement got no answer -> its clOrdId
        self._log = logger(f"utente.{nome}")

    def _conta(self, ora_ms: int) -> None:
        while self._azioni and self._azioni[0] <= ora_ms - FINESTRA_MS:
            self._azioni.popleft()
        if len(self._azioni) >= TETTO_AZIONI:
            raise UtenteFermo(
                f"{TETTO_AZIONI} post-only placements and amends in a minute: the reconciler is going in circles"
            )
        self._azioni.append(ora_ms)

    def _rileggi(self, cl_ord_id: str) -> Ordine | None:
        try:
            d = self.client.ordine(self.s.inst_id, cl_ord_id)
        except ErroreOkx as e:
            self._log.info(kv("rilettura_fallita", cl_ord_id=cl_ord_id, codice=e.codice, messaggio=e.messaggio))
            return None
        return Ordine.da_okx(d) if d else None

    def invia(self, op: Operazione, barra, ora_ms: int) -> Ordine | None:
        """One operation, read back. Returns the order as read back (None when it could not be read)."""
        try:
            if op.tipo == "annulla":
                return self._annulla(op)
            if op.tipo == "piazza":
                return self._piazza(op, barra, ora_ms)
            return self._modifica(op, ora_ms)
        except ErroreOkx as e:
            campi = dict(
                operazione=op.tipo,
                ruolo=op.ruolo,
                codice=e.codice,
                messaggio=e.messaggio,
                classe=e.classe,
            )
            if e.classe == PERMANENTE:
                self._log.warning(kv("errore_permanente", **campi))
                raise UtenteFermo(f"OKX refused with a permanent error {e.codice}: {e.messaggio}") from e
            if e.classe == TRANSITORIO:
                self._log.info(kv("errore_transitorio", **campi))
                raise
            self._log.warning(kv("ordine_rifiutato", **campi))
            return None

    def _annulla(self, op: Operazione) -> Ordine | None:
        o = op.ordine
        self.client.annulla(self.s.inst_id, o.cl_ord_id)
        letto = self._rileggi(o.cl_ord_id)
        self._log.info(
            kv(
                "ordine_annullato",
                ruolo=op.ruolo,
                cl_ord_id=o.cl_ord_id,
                prezzo=o.prezzo,
                sz=o.sz,
                riempito=letto.riempito if letto else None,
                stato=letto.stato if letto else "unread",
                motivo=op.motivo,
            )
        )
        return letto

    def _piazza(self, op: Operazione, barra, ora_ms: int) -> Ordine | None:
        v = op.voluto
        if v.tipo != "market":
            self._conta(ora_ms)
        chiave = (v.ruolo, v.lato, v.tipo, v.prezzo, v.sz)
        cl = self._sospesi.pop(chiave, None)
        if cl is None:
            self._progressivo += 1
            cl = id_ordine(self.pref, v.ruolo, barra, self._progressivo)
        parametri = dict(
            instId=self.s.inst_id,
            tdMode="isolated",
            side=v.lato,
            ordType=v.tipo,
            sz=formato(v.sz, self.s.lot_sz),
            clOrdId=cl,
            reduceOnly=v.solo_riduzione,
        )
        if v.prezzo is not None:
            parametri["px"] = formato(v.prezzo, self.s.tick_sz)
        if v.ruolo == COMPRA_BANDA:
            parametri["tag"] = TAG_ACQUISTI  # only the buys: Cancel All After takes them off a dead bot
        try:
            self.client.piazza(**parametri)
        except ErroreOkx as e:
            if e.classe != TRANSITORIO:
                raise
            # No answer does not mean no order: OKX may have taken it and the answer been lost.
            letto = self._rileggi(cl)
            if letto is None:
                # Not readable either: the same clOrdId goes out next time, and OKX refuses a second order
                # with the clOrdId of a pending one, so a lost answer can never become two orders.
                if len(self._sospesi) >= 8:
                    self._sospesi.clear()
                self._sospesi[chiave] = cl
                raise
            self._log.info(kv("risposta_persa", cl_ord_id=cl, stato=letto.stato, nota="the order exists: not resent"))
        else:
            letto = self._rileggi(cl)
        stato = letto.stato if letto else "unread"
        self._log.info(
            kv(
                "ordine_piazzato",
                ruolo=v.ruolo,
                lato=v.lato,
                tipo=v.tipo,
                prezzo=v.prezzo,
                sz=v.sz,
                cl_ord_id=cl,
                stato=stato,
                riempito=letto.riempito if letto else None,
                motivo=v.motivo,
            )
        )
        if letto and v.tipo == "post_only" and stato == "canceled" and letto.riempito == 0:
            self._log.info(
                kv(
                    "post_only_annullato",
                    ruolo=v.ruolo,
                    prezzo=v.prezzo,
                    nota="it would have crossed; re-placed next cycle",
                )
            )
        return letto

    def _modifica(self, op: Operazione, ora_ms: int) -> Ordine | None:
        v, o = op.voluto, op.ordine
        self._conta(ora_ms)
        self.client.modifica(
            instId=self.s.inst_id,
            clOrdId=o.cl_ord_id,
            newPx=formato(v.prezzo, self.s.tick_sz),
            newSz=formato(v.sz, self.s.lot_sz),
            cxlOnFail=True,
        )
        letto = self._rileggi(o.cl_ord_id)
        self._log.info(
            kv(
                "ordine_modificato",
                ruolo=v.ruolo,
                cl_ord_id=o.cl_ord_id,
                da_prezzo=o.prezzo,
                a_prezzo=v.prezzo,
                da_sz=o.sz,
                a_sz=v.sz,
                stato=letto.stato if letto else "unread",
                motivo=op.motivo,
            )
        )
        return letto
