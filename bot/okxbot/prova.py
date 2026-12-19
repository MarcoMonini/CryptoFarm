"""`python -m okxbot.prova`: every call and every kind of order the bot sends to OKX, one step at a time, on
the real account at the smallest size the wallet carries. Temporary and local only: Render's worker runs
`python -m okxbot` and can never start this.

Run it from `bot/` with the bot **stopped** (two processes on one account would fight over the orders). With
`TRADING_ENABLED` off it only reads the account and prints the plan; on, it trades, pausing `PAUSA_S` between
steps. It stops at the first step that fails, and whatever happens (a failed step, Ctrl-C, an exception) it
ends by cancelling its own orders and closing any position at market.

The orders go through the bot's own pieces: `riconcilia` decides place / amend / cancel, `controlla` gates
each one, `Esecutore` sends it and reads it back, `Conto` reads the wallet. Every step is checked by reading
OKX back, never by the answer alone.

With Telegram configured the messages are the bot's own: every read goes through `Bot._fill` and every market
order through `Bot._notifica_mercato`, so the chat shows what a real fill, stop or cover would send. Commands
are not read here: `/status` and the others work only while `python -m okxbot` runs.

 0  reads: clock, status, instrument, account checks, balance, positions, orders, history, funding, candles;
    Cancel All After disarmed (0 s), so a timer left by a stopped bot cannot cancel the test's orders
 1  start flat: the bot's own orders cancelled, a position left open closed at market
 2  post-only buy 2% under the price (the band buy, tag cfbbuy): read back live
 3  amend its price to 1.5% under: read back at the new price
 4  amend its size to one contract: read back at the new size
 5  cancel it: read back canceled
 6  a post-only buy over the price: OKX accepts it and cancels it, nothing fills
 7  a reduce-only sell while flat: OKX refuses it, the sender logs it and goes on
 8  Cancel All After: a tagged buy 2% under and a 10 s timer not renewed: OKX cancels it
 9  maker buy at the touch, moved to the price every cycle until it fills: long N
10  maker reduce-only sell at the touch (the take profit) of all but one contract
11  market reduce-only sell of the rest (the stop): flat
12  maker sell at the touch that opens a short of N (a manual short, which the bot adopts)
13  market reduce-only buy that closes it (a short while G is open): flat
14  reads again: flat, no order of the bot's left, equity before and after
"""

from __future__ import annotations

import math
import os
import signal
import sys
import time
from dataclasses import dataclass

import pandas as pd

from okxbot import registro, testi
from okxbot.__main__ import costruisci, leggi_file_env
from okxbot.avvio import Rifiuto, leva_da_usare, verifica_asset, verifica_utente
from okxbot.ciclo import Bot
from okxbot.conto import Conto, ErroreConto, Ordine, prefisso
from okxbot.invio import Esecutore, UtenteFermo
from okxbot.okx import TRANSITORIO, ErroreOkx, tipo_strumento
from okxbot.ordini import (
    CHIUDI_SHORT,
    COMPRA_BANDA,
    PRESA_PROFITTO,
    STOP,
    TAG_ACQUISTI,
    Voluto,
    _passi,
    controlla,
    dimensiona,
    riconcilia,
)
from okxbot.registro import kv

PAUSA_S = 15  # between steps
CICLO_S = 10  # how often a maker step reads and moves its order
ATTESA_FILL_S = 300  # how long a maker step chases the price before it fails
CAA_S = 10  # OKX's shortest Cancel All After
LONTANO, MENO_LONTANO, SOPRA = 0.02, 0.015, 0.002  # under / over the last price (the gate allows 5%)
APRI_SHORT = "x"  # the role letter of the sell that opens a short: no strategy order does that
testi.RUOLI[APRI_SHORT] = "test short"  # its name in the log and in the messages

_log = registro.logger("prova")


class Fallito(Exception):
    """A step did not do what it should: the sequence stops here and cleans up."""


@dataclass
class Prova:
    bot: Bot
    dormi: object = time.sleep
    attesa_fill_s: float = ATTESA_FILL_S

    def __post_init__(self) -> None:
        self.p = self.bot.persone[0]
        self.u, self.client = self.p.u, self.p.client
        self.trading, self.ora = self.bot.cfg.trading_abilitato, self.bot.ora
        self.asset = self.bot.asset[self.u.slot]

    # ------------------------------------------------------------------ pieces

    def ultimo(self) -> float:
        return float(self.client.candele(self.s.inst_id, "15m", 1)[0][4])

    def leggi(self):
        """The account, as a cycle reads it: what filled since the last read is logged and sent to Telegram."""
        snap = self.p.conto.leggi(self.ora())
        self.bot._fill(self.p, snap, self.asset, self.pref, registro.logger(f"utente.{self.u.nome}"))
        return snap

    def rileggi(self, cl: str) -> Ordine | None:
        d = self.client.ordine(self.s.inst_id, cl)
        return Ordine.da_okx(d) if d else None

    def invia(self, desiderati: list[Voluto]) -> list[tuple]:
        """Desired orders through the bot's reconcile, gates and sender, as one cycle would send them."""
        snap = self.leggi()
        ops = riconcilia(desiderati, snap.propri(self.pref), self.pref, self.s)
        fatti = []
        for op in ops:
            motivo = controlla(op, snap, self.s, self.u, self.leva, self.ultimo(), self.pref)
            if motivo:
                raise Fallito(f"the gate blocked a {op.tipo}: {motivo}")
            barra = pd.Timestamp(self.ora(), unit="ms").floor("15min")
            letto = self.esecutore.invia(op, barra, self.ora())
            self.bot._notifica_mercato(self.p, op, letto)
            fatti.append((op, letto))
        return fatti

    def tocco(self, lato: str) -> float:
        """One tick inside the last price, on the maker's side: at the last price a post-only could cross."""
        u, t = self.ultimo(), self.s.tick_sz
        return _passi(u - t, t, math.floor) if lato == "buy" else _passi(u + t, t, math.ceil)

    def insegui(self, obiettivo: float, ruolo: str, solo_riduzione: bool) -> str:
        """Post-only at the touch, moved to the price every cycle, until the position is `obiettivo`."""
        inizio = self.ora()
        while True:
            pos = self.leggi().pos
            resto = obiettivo - pos
            if abs(resto) < self.s.lot_sz / 2:
                return f"position {pos:g} after {(self.ora() - inizio) / 1000:.0f} s"
            if self.ora() - inizio > self.attesa_fill_s * 1000:
                self.invia([])
                raise Fallito(f"not filled in {self.attesa_fill_s:g} s: position {pos:g}, wanted {obiettivo:g}")
            lato = "buy" if resto > 0 else "sell"
            v = Voluto(ruolo, lato, "post_only", abs(resto), self.tocco(lato), solo_riduzione, f"test: {lato} at touch")
            self.invia([v])
            self.dormi(CICLO_S)

    def a_mercato(self, obiettivo: float, ruolo: str) -> str:
        """Market, reduce-only, re-sent until the position is `obiettivo`: the stop's way."""
        for _ in range(5):
            pos = self.leggi().pos
            resto = obiettivo - pos
            if abs(resto) < self.s.lot_sz / 2:
                return f"position {pos:g}"
            lato = "buy" if resto > 0 else "sell"
            self.invia([Voluto(ruolo, lato, "market", abs(resto), None, True, f"test: {lato} at market")])
            self.dormi(1)
        raise Fallito(f"still {self.leggi().pos:g} contracts after five market orders")

    def unico(self, fatti: list[tuple], tipo: str) -> Ordine | None:
        if len(fatti) != 1 or fatti[0][0].tipo != tipo:
            raise Fallito(f"expected one {tipo}, reconcile gave {[op.tipo for op, _ in fatti]}")
        return fatti[0][1]

    def post_only(self, atteso: str, ruolo: str, lato: str, sz: float, px: float, rid: bool, motivo: str):
        """One desired post-only; reconcile must turn it into exactly one `atteso` (piazza / modifica)."""
        return self.unico(self.invia([Voluto(ruolo, lato, "post_only", sz, px, rid, f"test: {motivo}")]), atteso)

    # ------------------------------------------------------------------ steps

    def p0_letture(self) -> str:
        """reads"""
        for tentativo in range(3):  # reads only, so a rate limit can be waited out (system/status: 1 in 5 s per IP)
            try:
                return self._letture()
            except ErroreOkx as e:
                if e.classe != TRANSITORIO or tentativo == 2:
                    raise
                _log.info(kv("lettura_riprovata", codice=e.codice, messaggio=e.messaggio))
                self.dormi(5)

    def _letture(self) -> str:
        scarto = self.client.ora_server_ms() - self.ora()
        self.client.stato_sistema()
        self.s = self.asset.strumento = verifica_asset(self.client, self.u.inst_id)
        self.leva, _ = leva_da_usare(self.u, self.s)
        _, valuta = verifica_utente(self.client, self.u, self.s, self.leva)
        self.pref = prefisso(self.u.n)
        self.p.conto = Conto(self.client, self.s.inst_id, valuta, self.u.nome)
        self.esecutore = Esecutore(self.client, self.u.nome, self.s, self.pref)
        snap = self.leggi()
        self.client.bollette_funding(tipo_strumento(self.s.inst_id))
        self.equity_prima = snap.equity
        if self.trading:
            self.client.annulla_tutto_dopo(0, TAG_ACQUISTI)
        return (
            f"clock {scarto} ms, equity {snap.equity:.4f} {valuta}, position {snap.pos:g}, "
            f"open orders {len(snap.aperti)} ({len(snap.propri(self.pref))} the bot's), last {self.ultimo()}"
        )

    def p1_piatto(self) -> str:
        """start flat"""
        snap = self.leggi()
        if snap.propri(self.pref):
            self.invia([])
        if snap.pos > 0:
            self.a_mercato(0, STOP)
        elif snap.pos < 0:
            self.a_mercato(0, CHIUDI_SHORT)
        snap = self.leggi()
        if snap.pos != 0 or snap.propri(self.pref):
            raise Fallito(f"not flat: position {snap.pos:g}, own orders {len(snap.propri(self.pref))}")
        self.n = dimensiona(snap, self.ultimo(), self.s, self.u, self.leva)
        if self.n < self.s.min_sz:
            raise Fallito(f"the wallet carries {self.n:g} contracts, under minSz {self.s.min_sz:g}")
        return f"flat; the steps trade {self.n:g} contracts"

    def p2_acquisto_lontano(self) -> str:
        """buy placed far from the price"""
        px = _passi(self.ultimo() * (1 - LONTANO), self.s.tick_sz, math.floor)
        o = self.post_only("piazza", COMPRA_BANDA, "buy", self.n, px, False, "far")
        if o is None or o.stato != "live" or o.prezzo != px or o.tag != TAG_ACQUISTI:
            raise Fallito(f"read back {o}")
        self.cl = o.cl_ord_id
        return f"live at {px}, tag {o.tag}"

    def p3_modifica_prezzo(self) -> str:
        """its price moved"""
        px = _passi(self.ultimo() * (1 - MENO_LONTANO), self.s.tick_sz, math.floor)
        self.px = px
        self.post_only("modifica", COMPRA_BANDA, "buy", self.n, px, False, "nearer")
        o = self.rileggi(self.cl)
        if o is None or o.stato != "live" or o.prezzo != px:
            raise Fallito(f"read back {o}")
        return f"live at {px}"

    def p4_modifica_quantita(self) -> str:
        """its size changed"""
        if self.n < 2:
            return "skipped: one contract cannot be made smaller"
        self.post_only("modifica", COMPRA_BANDA, "buy", 1, self.px, False, "smaller")
        o = self.rileggi(self.cl)
        if o is None or o.stato != "live" or o.sz != 1:
            raise Fallito(f"read back {o}")
        return "live at 1 contract"

    def p5_annulla(self) -> str:
        """cancel"""
        self.unico(self.invia([]), "annulla")
        o = self.rileggi(self.cl)
        if o is None or o.stato != "canceled":
            raise Fallito(f"read back {o}")
        return "canceled"

    def p6_post_only_che_incrocia(self) -> str:
        """a buy that would cross"""
        px = _passi(self.ultimo() * (1 + SOPRA), self.s.tick_sz, math.ceil)
        o = self.post_only("piazza", COMPRA_BANDA, "buy", 1, px, False, "cross")
        if o is None or o.stato != "canceled" or o.riempito != 0 or self.leggi().pos != 0:
            raise Fallito(f"read back {o}")
        return f"at {px}: accepted and cancelled by OKX, nothing filled"

    def p7_rifiuto(self) -> str:
        """a refused order"""
        px = _passi(self.ultimo() * (1 + LONTANO), self.s.tick_sz, math.ceil)
        o = self.post_only("piazza", PRESA_PROFITTO, "sell", 1, px, True, "refusal")
        snap = self.leggi()
        if (o is not None and o.stato != "canceled") or snap.pos != 0 or snap.propri(self.pref):
            raise Fallito(f"read back {o}, position {snap.pos:g}")
        return "refused by OKX, logged, the sender went on" if o is None else "accepted and cancelled by OKX"

    def p8_annulla_tutto_dopo(self) -> str:
        """Cancel All After"""
        px = _passi(self.ultimo() * (1 - LONTANO), self.s.tick_sz, math.floor)
        o = self.post_only("piazza", COMPRA_BANDA, "buy", self.n, px, False, "CAA")
        if o is None or o.stato != "live":
            raise Fallito(f"read back {o}")
        self.client.annulla_tutto_dopo(CAA_S, TAG_ACQUISTI)
        self.dormi(CAA_S + 10)
        letto = self.rileggi(o.cl_ord_id)
        self.client.annulla_tutto_dopo(0, TAG_ACQUISTI)
        if letto is None or letto.stato != "canceled":
            raise Fallito(f"after {CAA_S + 10} s the order is {letto and letto.stato}")
        return f"cancelled by OKX {CAA_S} s after the last renewal"

    def misura(self, lato: str) -> float:
        """Contracts the wallet carries now, at the touch: the price has moved since step 1."""
        self.n = dimensiona(self.leggi(), self.tocco(lato), self.s, self.u, self.leva)
        if self.n < self.s.min_sz:
            raise Fallito(f"the wallet carries {self.n:g} contracts, under minSz {self.s.min_sz:g}")
        return self.n

    def p9_acquisto_maker(self) -> str:
        """maker buy"""
        return self.insegui(self.misura("buy"), COMPRA_BANDA, False)

    def p10_vendita_maker(self) -> str:
        """maker sell"""
        if self.n < 2:
            return "skipped: one contract, the market sell takes it"
        return self.insegui(1, PRESA_PROFITTO, True)

    def p11_vendita_mercato(self) -> str:
        """market sell"""
        return self.a_mercato(0, STOP)

    def p12_short_maker(self) -> str:
        """maker short"""
        return self.insegui(-self.misura("sell"), APRI_SHORT, False)

    def p13_ricopertura_mercato(self) -> str:
        """market cover"""
        return self.a_mercato(0, CHIUDI_SHORT)

    def p14_controllo(self) -> str:
        """final check"""
        snap = self.leggi()
        if snap.pos != 0 or snap.propri(self.pref):
            raise Fallito(f"position {snap.pos:g}, own orders {len(snap.propri(self.pref))}")
        return f"flat; equity {self.equity_prima:.4f} -> {snap.equity:.4f} ({snap.equity - self.equity_prima:+.4f})"

    # ------------------------------------------------------------------ run

    def passi(self) -> list:
        return [getattr(self, n) for n in sorted((n for n in dir(self) if _numero(n) is not None), key=_numero)]

    def pulisci(self) -> None:
        """Own orders cancelled and the position closed at market, whatever happened before."""
        try:
            snap = self.leggi()
            if snap.propri(self.pref):
                self.invia([])
            if snap.pos:
                self.a_mercato(0, STOP if snap.pos > 0 else CHIUDI_SHORT)
            snap = self.leggi()
            _log.info(kv("pulizia", pos=snap.pos, ordini_propri=len(snap.propri(self.pref)), equity=snap.equity))
        except Exception as e:  # noqa: BLE001 - the last line of defence: say it loudly, never hide it
            _log.error(kv("pulizia_fallita", errore=f"{type(e).__name__}: {e}", nota="CHECK THE ACCOUNT ON OKX"))
            self.bot._notifica_sicura(
                None, testi.problema("The order test could not clean up. CHECK THE ACCOUNT ON OKX")
            )

    def esegui(self) -> bool:
        esiti, ok = [], True
        passi = self.passi()
        if not self.trading:
            passi = passi[:1]
        modo = "real orders" if self.trading else "reads only, no order is sent"
        self.bot._notifica_sicura(None, f"🧪 Order test started · {testi.base(self.u.inst_id)}\nMode: {modo}")
        try:
            for i, passo in enumerate(passi):
                nome = passo.__name__
                try:
                    dettaglio = passo()
                    esito = "skipped" if dettaglio.startswith("skipped") else "ok"
                    _log.info(kv("passo", n=i, nome=nome, titolo=passo.__doc__, esito=esito, dettaglio=dettaglio))
                    esiti.append((nome, esito))
                    if i + 1 < len(passi):
                        self.dormi(PAUSA_S)
                except (Fallito, UtenteFermo, ErroreOkx, ErroreConto, Rifiuto, KeyboardInterrupt) as e:
                    fermato = isinstance(e, KeyboardInterrupt)
                    dettaglio = "interrupted" if fermato else f"{type(e).__name__}: {e}"
                    _log.warning(kv("passo", n=i, nome=nome, titolo=passo.__doc__, esito="failed", dettaglio=dettaglio))
                    esiti.append((nome, "interrupted" if fermato else "FAILED"))
                    ok = False
                    break
        finally:
            if self.trading and self.p.conto is not None:
                self.pulisci()
        if not self.trading:
            _log.info(kv("solo_lettura", nota="TRADING_ENABLED is off: step 0 only"))
        _log.info(kv("riepilogo", ok=ok, **{n: e for n, e in esiti}))
        n = len(esiti) - 1
        fine = (
            f"All {n + 1} steps passed" if ok else f"Stopped at step {n}, {passi[n].__doc__}: the reason is in the log"
        )
        self.bot._notifica_sicura(None, f"{'✅ Order test passed' if ok else '❌ Order test failed'}\n{fine}")
        return ok


def _numero(nome: str) -> int | None:
    testa = nome.split("_", 1)[0]
    return int(testa[1:]) if testa[:1] == "p" and testa[1:].isdigit() else None


def main() -> int:
    bot = costruisci({**leggi_file_env(), **os.environ})  # the bot, Telegram wired in; its loop never starts
    if not bot.persone:
        _log.warning(kv("nessun_utente", nota="no USER<n> can run: nothing to test"))
        return 1
    u = bot.persone[0].u
    _log.info(kv("prova_avvio", utente=u.nome, asset=u.inst_id, trading=bot.cfg.trading_abilitato))
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a stop from the IDE cleans up like Ctrl-C
    return 0 if Prova(bot).esegui() else 1


if __name__ == "__main__":
    sys.exit(main())
