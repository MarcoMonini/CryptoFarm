"""The bot: one cycle every `CYCLE_SECONDS`, each behaving like a start (§3.2, §3.4, §3.8).

Order inside a cycle:

1. **shared**: the owner's requests (the requests seam), OKX's status (maintenance on the trading service
   stops orders for the cycle), the clock (at start, every hour, and every cycle while it is off), BTC's
   `1Dutc` candles for G and the Turtle (unreadable → no new entry for anyone);
2. **each linked asset**, once: its 15m candles and their checks, the bands, the arm replayed over the
   memory, the stop closes, G and the Turtle for the forming bar → a `Mercato`. A failure takes the asset
   down: its users place and move nothing until it is back;
3. **each user**, one after the other: start checks until they pass, the account, the desired orders,
   the reconcile diff, the gates, then the writes, each read back; Cancel All After renewed on the buys;
4. once a UTC day, the replay line: the last day's decisions and fills against `passo` replayed on the
   same candles, and the funding paid.

Nothing is sent with `TRADING_ENABLED` off (the diff is logged as "simulated"), nothing in the first
`ATTESA_AVVIO_MS` after a start (Render runs the old instance for about 60 s alongside the new one on a
deploy), and nothing once SIGTERM has arrived.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from okxbot import indicatori
from okxbot.avvio import (
    SCARTO_MAX_MS,
    Rifiuto,
    Strumento,
    leva_da_usare,
    scarto_orologio_ms,
    verifica_asset,
    verifica_utente,
)
from okxbot.candele import GIORNO_MS, QUINDICI_MS, ErroreCandele, Serie
from okxbot.config import Config, Utente
from okxbot.conto import RUOLI, Conto, ErroreConto, Istantanea, prefisso
from okxbot.eventi import Allarmi, Notifica, nessuna_notifica
from okxbot.invio import Esecutore, UtenteFermo
from okxbot.okx import ErroreOkx, Okx
from okxbot.ordini import TAG_ACQUISTI, Mercato, Richieste, controlla, riconcilia, voluti, voluti_prova
from okxbot.passo import riarma, scatta_lo_stop
from okxbot.registro import kv, logger
from okxbot.replay import barre, ripeti

ATTESA_AVVIO_MS = 120_000  # longer than the old instance's 60 s + 30 s shutdown delay on Render (§3.4)
CAA_SECONDI = 120  # Cancel All After: OKX's maximum
OROLOGIO_OGNI_MS = 3_600_000
SERVIZI_TRADING = {"5", "8", "9"}  # OKX system/status serviceType: the trading service, in full or in batches
# Bands are compared to 1 bp: the replay's memory starts a day later than the one the live close saw, and
# the KAMA's seed fades slowly when the efficiency ratio is low (7e-6 on a pure sine). A wrong formula
# moves them by percent; the arm, G and the Turtle are compared exactly.
TOLLERANZA_REPLAY = 1e-4


def _ms(t: pd.Timestamp) -> int:
    return int(t.value // 1_000_000)


@dataclass
class Asset:
    slot: str
    inst_id: str
    serie: Serie
    strumento: Strumento | None = None
    mercato: Mercato | None = None
    giu: str | None = None
    in_attesa: bool = False
    ultima_barra: pd.Timestamp | None = None
    armato: bool | None = None
    ricariche_verificate: int = 0
    decisioni: dict = field(default_factory=dict)  # bar open -> (lower, upper, armed after, G, Turtle)


@dataclass
class Persona:
    u: Utente
    client: object
    conto: Conto | None = None
    esecutore: Esecutore | None = None
    leva: int = 1
    uid: str | None = None
    pronto: bool = False
    rifiuto: str | None = None
    fermo: str | None = None
    pausa: bool = False
    azzera: bool = False
    pos: float | None = None
    snap: Istantanea | None = None
    perche: str = ""
    ultima_barra: pd.Timestamp | None = None
    ultimo_tentativo: object = None
    obiettivo_prova: str | None = None  # TEST_ORDERS: "long" or "flat", decided at the first read
    ultimi_simulati: tuple = ()
    ultimo_ciclo_ms: int | None = None
    ultima_bolletta: str | None = None

    @property
    def nome(self) -> str:
        return self.u.nome


class Bot:
    def __init__(self, cfg: Config, fabbrica: Callable | None = None, ora: Callable[[], int] | None = None):
        self.cfg = cfg
        self.fabbrica = fabbrica or (
            lambda chiave, segreto, frase, nome: Okx(cfg.url_base, chiave, segreto, frase, nome)
        )
        self.ora = ora or (lambda: int(time.time() * 1000))
        self.notifica: Notifica = nessuna_notifica
        self.prima_del_ciclo: Callable[[], None] = lambda: None
        self.pubblico = self.fabbrica(None, None, None, "pubblico")
        self.giornaliera = Serie.giornaliera()
        self.g_giorni: pd.Series | None = None
        self.t_giorni: pd.Series | None = None
        self.asset = {slot: Asset(slot, inst, Serie.quindici(inst)) for slot, inst in cfg.asset.items()}
        self.persone = [Persona(u, self.fabbrica(u.api_key, u.segreto, u.frase, u.nome)) for u in cfg.utenti]
        self.avvio_ms: int | None = None
        self.fermati = False
        self.commercio = True
        self._orologio_ms: int | None = None
        self._orologio_ok = True
        self.giorno: int | None = None
        self.allarmi = Allarmi(self._notifica_sicura)
        self._log = logger("ciclo")

    # ------------------------------------------------------------------ the seams

    def _notifica_sicura(self, utente: str | None, testo: str) -> None:
        """A notifier never stops trading: whatever it raises is logged and dropped (§3.9)."""
        try:
            self.notifica(utente, testo)
        except Exception as e:  # noqa: BLE001 - the notifier is someone else's code
            # The type only: an HTTP library's message carries the URL, and Telegram's URL carries the token.
            self._log.info(kv("notifica_fallita", errore=type(e).__name__))

    def _per_nome(self, nome: str | None) -> list[Persona]:
        return [p for p in self.persone if nome is None or p.nome == nome]

    def pausa(self, nome: str | None = None) -> list[str]:
        for p in self._per_nome(nome):
            p.pausa = True
            self._log.info(kv("pausa", utente=p.nome))
        return [p.nome for p in self._per_nome(nome)]

    def riprendi(self, nome: str | None = None) -> list[str]:
        for p in self._per_nome(nome):
            p.pausa = p.azzera = False
            if p.fermo:
                self._log.info(kv("ripreso_da_fermo", utente=p.nome, era=p.fermo))
                self.allarmi.risolvi(f"fermo:{p.nome}", p.nome)
                p.fermo = None
            self._log.info(kv("ripreso", utente=p.nome))
        return [p.nome for p in self._per_nome(nome)]

    def azzera(self, nome: str | None = None) -> list[str]:
        for p in self._per_nome(nome):
            p.azzera = p.pausa = True
            self._log.info(kv("azzeramento_richiesto", utente=p.nome))
        return [p.nome for p in self._per_nome(nome)]

    def ferma(self) -> None:
        """SIGTERM: no further order; the cycle in progress finishes and the loop exits."""
        self.fermati = True
        self._log.info(kv("sigterm", nota="no further order; the orders on the book stay"))

    # ------------------------------------------------------------------ start

    def avvia(self) -> None:
        self.avvio_ms = self.ora()
        cfg = self.cfg
        self._log.info(
            kv(
                "avvio",
                trading=cfg.trading_abilitato,
                prova=cfg.prova_ordini,
                ciclo_s=cfg.ciclo_secondi,
                asset=",".join(cfg.asset.values()) or "none",
                utenti=",".join(u.nome for u in cfg.utenti) or "none",
                url=cfg.url_base,
                attesa_s=ATTESA_AVVIO_MS // 1000,
                livello_log=cfg.livello_log,
            )
        )
        for r in cfg.ripieghi:
            self._log.warning(kv("valore_ripiegato", variabile=r.variabile, letto=r.letto, usato=r.usato))
            self._notifica_sicura(None, f"⚠️ {r.variabile}={r.letto!r} is not valid: {r.usato} is used")
        for nome, perche in cfg.esclusi:
            self._log.warning(kv("utente_escluso", utente=nome, motivo=perche))
            self._notifica_sicura(nome, f"⚠️ {nome} cannot run: {perche}")
        if cfg.prova_ordini:
            self._log.warning(
                kv("prova_ordini_attiva", nota="TEST_ORDERS: no strategy; a user buys if flat, sells if long, once")
            )
        if not cfg.utenti:
            self._log.warning(kv("nessun_utente", nota="no USER<n> can run: the bot reads markets and trades nothing"))
        modo = "trading" if cfg.trading_abilitato else "dry run: TRADING_ENABLED is off, no order is sent"
        self._notifica_sicura(None, f"started, {modo}")
        self._controlla_orologio(self.avvio_ms, forza=True)
        for a in self.asset.values():
            self._verifica_asset(a)
        for p in self.persone:
            self._verifica_persona(p)

    def _verifica_asset(self, a: Asset) -> None:
        try:
            a.strumento = verifica_asset(self.pubblico, a.inst_id)
        except (Rifiuto, ErroreOkx) as e:
            a.strumento, a.mercato, a.giu = None, None, str(e)
            self._asset_giu(a, str(e))
            return
        a.ricariche_verificate = a.serie.ricariche
        s = a.strumento
        logger(f"asset.{a.inst_id}").info(
            kv(
                "strumento",
                tipo=s.inst_type,
                ct_val=s.ct_val,
                lot_sz=s.lot_sz,
                min_sz=s.min_sz,
                tick_sz=s.tick_sz,
                leva_max=s.leva_max,
                valuta=s.valuta,
            )
        )

    def _asset_giu(self, a: Asset, perche: str) -> None:
        utenti = [p.nome for p in self.persone if p.u.slot == a.slot]
        self.allarmi.segnala(
            f"asset:{a.inst_id}",
            f"{a.inst_id} is down: {perche}. Its users do not trade: {', '.join(utenti) or 'none'}",
            log=logger(f"asset.{a.inst_id}"),
        )

    def _verifica_persona(self, p: Persona) -> None:
        a = self.asset[p.u.slot]
        log = logger(f"utente.{p.nome}")
        if a.strumento is None:
            p.rifiuto = f"its asset {a.inst_id} is down"
            return
        try:
            leva, ripiego = leva_da_usare(p.u, a.strumento)
            if ripiego is not None:
                log.warning(
                    kv("valore_ripiegato", variabile=ripiego.variabile, letto=ripiego.letto, usato=ripiego.usato)
                )
                self._notifica_sicura(
                    p.nome, f"⚠️ {ripiego.variabile}={ripiego.letto} exceeds the instrument's maximum: 1 is used"
                )
            uid, valuta = verifica_utente(p.client, p.u, a.strumento, leva)
            doppio = next((q for q in self.persone if q is not p and q.pronto and q.uid == uid), None)
            if doppio is not None:
                raise Rifiuto(f"its keys reach the same account as {doppio.nome}: one account, one user")
        except (Rifiuto, ErroreOkx) as e:
            p.pronto, p.rifiuto = False, str(e)
            self.allarmi.segnala(f"rifiuto:{p.nome}", f"{p.nome} refused: {e}", p.nome, log)
            return
        p.uid, p.leva, p.pronto, p.rifiuto = uid, leva, True, None
        p.conto = Conto(p.client, a.inst_id, valuta, p.nome)
        p.esecutore = Esecutore(p.client, p.nome, a.strumento, prefisso(p.u.n))
        self.allarmi.risolvi(f"rifiuto:{p.nome}", p.nome, log)
        log.info(
            kv(
                "utente_pronto",
                asset=a.inst_id,
                margine=valuta,
                leva=leva,
                wallet=p.u.wallet,
                max_notional=p.u.max_notional,
                prefisso=prefisso(p.u.n),
                telegram=p.u.telegram_chat_id is not None,
            )
        )

    # ------------------------------------------------------------------ the cycle

    def ciclo(self) -> None:
        ora = self.ora()
        if self.avvio_ms is None:
            self.avvia()
        try:
            self.prima_del_ciclo()
        except Exception as e:  # noqa: BLE001 - the requests seam is optional code
            self._log.info(kv("richieste_fallite", errore=f"{type(e).__name__}: {e}"))
        self.commercio = self._stato_okx(ora) & self._controlla_orologio(ora)
        self._giornaliera(ora)
        # An unexpected exception costs only the asset or the user it happened in: the others still run,
        # and an asset that failed leaves no market behind, so its users place and move nothing.
        for a in self.asset.values():
            try:
                self._asset(a, ora)
            except Exception as e:  # noqa: BLE001
                a.mercato = None
                self._imprevisto(f"asset:{a.inst_id}", e, None)
        for p in self.persone:
            try:
                self._persona(p, ora)
            except Exception as e:  # noqa: BLE001
                self._imprevisto(f"imprevisto:{p.nome}", e, p.nome)
        self._giornaliero(ora)
        self._log.debug(kv("ciclo", ms=self.ora() - ora, commercio=self.commercio))

    def _imprevisto(self, chiave: str, e: Exception, utente: str | None) -> None:
        self._log.exception(kv("eccezione", dove=chiave, errore=f"{type(e).__name__}: {e}"))
        self.allarmi.segnala(chiave, f"exception in {chiave}: {type(e).__name__}: {str(e)[:200]}", utente, self._log)

    def _stato_okx(self, ora: int) -> bool:
        try:
            righe = self.pubblico.stato_sistema()
        except ErroreOkx as e:
            self._log.debug(kv("stato_okx_illeggibile", codice=e.codice))
            return True
        problemi = [
            r
            for r in righe
            if str(r.get("serviceType")) in SERVIZI_TRADING
            and (
                r.get("state") == "ongoing"
                or (r.get("state") == "scheduled" and int(r.get("begin") or 0) - ora < QUINDICI_MS)
            )
        ]
        if problemi:
            r = problemi[0]
            self.allarmi.segnala(
                "okx_stato",
                f"OKX maintenance on the trading service ({r.get('title', '')}, {r.get('state')}): "
                "no orders until it ends",
                log=self._log,
            )
            return False
        self.allarmi.risolvi("okx_stato", log=self._log)
        return True

    def _controlla_orologio(self, ora: int, forza: bool = False) -> bool:
        if (
            not forza
            and self._orologio_ok
            and self._orologio_ms is not None
            and ora - self._orologio_ms < OROLOGIO_OGNI_MS
        ):
            return True
        try:
            scarto = scarto_orologio_ms(self.pubblico, ora)
        except ErroreOkx as e:
            self._log.debug(kv("orologio_illeggibile", codice=e.codice))
            return self._orologio_ok
        self._orologio_ms = ora
        self._orologio_ok = abs(scarto) <= SCARTO_MAX_MS
        if self._orologio_ok:
            self._log.debug(kv("orologio", scarto_ms=scarto))
            self.allarmi.risolvi("orologio", log=self._log)
        else:
            self.allarmi.segnala(
                "orologio", f"the clock is {scarto / 1000:+.1f} s off OKX's: no orders until it is back", log=self._log
            )
        return self._orologio_ok

    def _giornaliera(self, ora: int) -> None:
        try:
            self.giornaliera.aggiorna(self.pubblico, ora)
        except (ErroreCandele, ErroreOkx) as e:
            self.g_giorni = self.t_giorni = None
            self.allarmi.segnala(
                "giornaliera", f"BTC's daily candles cannot be read ({e}): no new entry for any user", log=self._log
            )
            return
        self.allarmi.risolvi("giornaliera", log=self._log)
        g, t = indicatori.gate_giornaliero(self.giornaliera.confermate), indicatori.turtle_giornaliero(
            self.giornaliera.confermate
        )
        if self.g_giorni is not None:
            for nome, prima, dopo in (("G", self.g_giorni, g), ("Turtle", self.t_giorni, t)):
                if bool(prima.iloc[-1]) != bool(dopo.iloc[-1]):
                    self._log.info(
                        kv("filtro_cambiato", filtro=nome, giorno=dopo.index[-1], acceso=bool(dopo.iloc[-1]))
                    )
                    self._notifica_sicura(
                        None,
                        f"{nome} is now {'on' if dopo.iloc[-1] else 'off'} "
                        f"(BTC daily close of {dopo.index[-1]:%Y-%m-%d})",
                    )
        self.g_giorni, self.t_giorni = g, t

    def _asset(self, a: Asset, ora: int) -> None:
        log = logger(f"asset.{a.inst_id}")
        if a.strumento is None:
            self._verifica_asset(a)
            if a.strumento is None:
                return
        try:
            a.serie.aggiorna(self.pubblico, ora)
            if a.serie.ricariche != a.ricariche_verificate:
                a.strumento = verifica_asset(self.pubblico, a.inst_id)  # again whenever the series is reloaded
                a.ricariche_verificate = a.serie.ricariche
            frame = a.serie.confermate.join(indicatori.bande(a.serie.confermate))
            tutte = barre(frame)
            armato = True
            for b in tutte[:-1]:
                armato = riarma(armato, b)
            k = tutte[-1]
            inizio = k.apertura + pd.Timedelta(milliseconds=QUINDICI_MS)
            g = (
                None
                if self.g_giorni is None
                else bool(indicatori.leggi_alle_aperture(self.g_giorni, pd.DatetimeIndex([inizio]))[0])
            )
            t = (
                None
                if self.t_giorni is None
                else bool(indicatori.leggi_alle_aperture(self.t_giorni, pd.DatetimeIndex([inizio]))[0])
            )
            chiuse, livelli = frame["Close"].to_numpy(float), frame["Livello_stop"].to_numpy(float)
            sotto = tuple(_ms(x) + QUINDICI_MS for x in frame.index[chiuse < livelli])
            a.mercato = Mercato(a.inst_id, k, _ms(inizio), armato, g, t, sotto, a.serie.ultimo_prezzo)
            a.in_attesa = a.serie.in_attesa(ora)
        except (ErroreCandele, ErroreOkx, Rifiuto) as e:
            a.mercato, a.giu = None, str(e)
            if isinstance(e, Rifiuto):
                a.strumento = None
            self._asset_giu(a, str(e))
            return
        if a.giu is not None:
            a.giu = None
            self.allarmi.risolvi(f"asset:{a.inst_id}", log=log)
        if k.apertura != a.ultima_barra:
            self._log_barra(a, frame.iloc[-1], log)
            a.ultima_barra = k.apertura
        log.debug(
            kv("mercato", barra=k.apertura, ultimo=a.mercato.ultimo_prezzo, in_attesa=a.in_attesa, righe=len(frame))
        )

    def _log_barra(self, a: Asset, riga: pd.Series, log) -> None:
        m = a.mercato
        k = m.barra
        dopo = riarma(m.armato_prima, k)
        scatta = scatta_lo_stop(k)
        if dopo and m.g and math.isfinite(k.inferiore):
            se_piatto = f"buy at {k.inferiore:.6g}"
        else:
            se_piatto = "disarmed" if not dopo else ("G closed" if m.g is False else "no entry")
        se_dentro = (
            "sell at market (stop)"
            if scatta
            else ("hold: Turtle on" if m.turtle else f"take profit at {k.superiore:.6g}")
        )
        log.info(
            kv(
                "barra",
                apertura=k.apertura,
                o=float(riga["Open"]),
                h=float(riga["High"]),
                l=float(riga["Low"]),
                c=float(riga["Close"]),
                kama=k.kama,
                inferiore=k.inferiore,
                superiore=k.superiore,
                stop=k.livello_stop,
                g=m.g,
                turtle=m.turtle,
                armato=dopo,
                stop_scatta=scatta,
                se_piatto=se_piatto,
                se_dentro=se_dentro,
            )
        )
        if a.armato is not None and a.armato != dopo:
            log.info(
                kv(
                    "riarmato" if dopo else "disarmato",
                    barra=k.apertura,
                    chiusura=k.chiusura,
                    stop=k.livello_stop,
                    kama_prec=k.kama_precedente,
                )
            )
        a.armato = dopo
        a.decisioni[k.apertura] = (k.inferiore, k.superiore, dopo, m.g, m.turtle)
        limite = k.apertura - pd.Timedelta(days=3)
        a.decisioni = {t: d for t, d in a.decisioni.items() if t >= limite}

    # ------------------------------------------------------------------ one user

    def _persona(self, p: Persona, ora: int) -> None:
        a = self.asset[p.u.slot]
        log = logger(f"utente.{p.nome}")
        if not p.pronto:
            tentativo = a.mercato.barra.apertura if a.mercato else None
            if tentativo is not None and tentativo != p.ultimo_tentativo:
                p.ultimo_tentativo = tentativo  # start checks retried once a bar until they pass
                self._verifica_persona(p)
            if not p.pronto:
                return
        if p.fermo or a.mercato is None:
            return
        try:
            snap = p.conto.leggi(ora)
        except (ErroreConto, ErroreOkx) as e:
            self.allarmi.segnala(f"conto:{p.nome}", f"{p.nome}: the account check failed: {e}", p.nome, log)
            return
        self.allarmi.risolvi(f"conto:{p.nome}", p.nome, log)
        p.snap, p.ultimo_ciclo_ms = snap, ora
        pref = prefisso(p.u.n)
        self._fill(p, snap, a, pref, log)
        if p.azzera and snap.pos == 0:
            p.azzera = False
            log.info(kv("azzerato", nota="flat; the user stays paused until /resume"))
            self._notifica_sicura(p.nome, f"{p.nome} is flat and paused")
        if a.in_attesa:
            log.debug(kv("in_attesa", nota="OKX has not confirmed the candle that just closed"))
            self._rinnova_caa(p, log)
            return

        s = a.strumento
        if self.cfg.prova_ordini:
            if p.obiettivo_prova is None:
                p.obiettivo_prova = "flat" if snap.pos > 0 else "long"
                log.warning(kv("prova_ordini", obiettivo=p.obiettivo_prova, pos=snap.pos, equity=snap.equity))
            prima = p.perche
            desiderati, p.perche = voluti_prova(a.mercato, snap, s, p.u, p.leva, pref, p.obiettivo_prova)
            if p.perche != prima:
                log.info(kv("prova_stato", stato=p.perche, ultimo=a.mercato.ultimo_prezzo))
        else:
            desiderati, p.perche = voluti(a.mercato, snap, s, p.u, p.leva, pref, Richieste(p.pausa, p.azzera))
        ops = riconcilia(desiderati, snap.propri(pref), pref, s)
        if a.mercato.barra.apertura != p.ultima_barra:
            p.ultima_barra = a.mercato.barra.apertura
            log.info(
                kv(
                    "utente_barra",
                    barra=a.mercato.barra.apertura,
                    pos=snap.pos,
                    equity=snap.equity,
                    libero=snap.margine_libero,
                    valuta=snap.valuta,
                    stato=p.perche,
                    voluti=_riassunto(desiderati),
                    propri=len(snap.propri(pref)),
                    pausa=p.pausa,
                )
            )
        log.debug(kv("riconcilia", stato=p.perche, voluti=_riassunto(desiderati), operazioni=len(ops)))

        consentite = []
        for op in ops:
            motivo = controlla(op, snap, s, p.u, p.leva, a.mercato.ultimo_prezzo, pref)
            chiave = f"cancello:{p.nome}:{op.ruolo}"
            if motivo:
                self.allarmi.segnala(
                    chiave, f"{p.nome}: {op.tipo} of the {RUOLI.get(op.ruolo, op.ruolo)} blocked: {motivo}", p.nome, log
                )
            else:
                self.allarmi.risolvi(chiave, p.nome, log)
                consentite.append(op)

        attesa = ora - (self.avvio_ms or ora) < ATTESA_AVVIO_MS
        invia = self.cfg.trading_abilitato and self.commercio and not self.fermati and not attesa
        if consentite and not invia:
            if not self.cfg.trading_abilitato:
                perche = "dry run"
            elif attesa:
                perche = "the 2-minute wait after a start"
            elif self.fermati:
                perche = "stopping"
            else:
                perche = "OKX status or the clock"
            firma = tuple(
                (op.tipo, op.ruolo, op.voluto and op.voluto.prezzo, op.voluto and op.voluto.sz) for op in consentite
            )
            scrivi = log.info if firma != p.ultimi_simulati and perche == "dry run" else log.debug
            for op in consentite:
                v = op.voluto
                scrivi(
                    kv(
                        "ordine_simulato",
                        operazione=op.tipo,
                        ruolo=op.ruolo,
                        lato=v.lato if v else op.ordine.lato,
                        tipo=v.tipo if v else None,
                        prezzo=v.prezzo if v else op.ordine.prezzo,
                        sz=v.sz if v else op.ordine.sz,
                        motivo=op.motivo,
                        perche_non_inviato=perche,
                    )
                )
            p.ultimi_simulati = firma
        elif invia:
            p.ultimi_simulati = ()
            for op in consentite:
                if self.fermati:
                    break
                try:
                    letto = p.esecutore.invia(op, a.mercato.barra.apertura, ora)
                except UtenteFermo as e:
                    p.fermo = str(e)
                    self.allarmi.segnala(
                        f"fermo:{p.nome}",
                        f"{p.nome} stopped trading: {e}. /resume or a restart brings it back",
                        p.nome,
                        log,
                    )
                    break
                except ErroreOkx:
                    break  # transient: logged by the sender; the next cycle reconciles again
                if letto is not None and op.voluto is not None and op.voluto.tipo == "market":
                    verbo = "bought" if op.voluto.lato == "buy" else "sold"
                    self._notifica_sicura(
                        p.nome,
                        f"{p.nome}: {RUOLI.get(op.ruolo, op.ruolo)} on {a.inst_id}: {verbo} {letto.riempito:g} "
                        f"of {op.voluto.sz:g} contracts at market ({letto.stato})",
                    )
        self._rinnova_caa(p, log)

    def _rinnova_caa(self, p: Persona, log) -> None:
        """Cancel All After on the buys, renewed every cycle, the 2-minute wait included (§3.4)."""
        if not (self.cfg.trading_abilitato and self.commercio and not self.fermati and not p.fermo):
            return
        try:
            p.client.annulla_tutto_dopo(CAA_SECONDI, TAG_ACQUISTI)
            log.debug(kv("caa_rinnovato", secondi=CAA_SECONDI, tag=TAG_ACQUISTI))
        except ErroreOkx as e:
            log.info(kv("caa_fallito", codice=e.codice, messaggio=e.messaggio))

    def _fill(self, p: Persona, snap: Istantanea, a: Asset, pref: str, log) -> None:
        propri_riempiti = False
        for o in p.conto.nuovi:
            if o.riempito <= 0:
                continue
            ruolo = o.ruolo(pref)
            propri_riempiti |= ruolo is not None
            log.info(
                kv(
                    "eseguito",
                    ruolo=ruolo or "manual",
                    lato=o.lato,
                    tipo=o.tipo,
                    riempito=o.riempito,
                    sz=o.sz,
                    prezzo_medio=o.prezzo_medio,
                    cl_ord_id=o.cl_ord_id or None,
                    ord_id=o.ord_id,
                )
            )
            verbo = "bought" if o.lato == "buy" else "sold"
            chi = RUOLI.get(ruolo, ruolo) if ruolo else "by hand"
            self._notifica_sicura(
                p.nome, f"{p.nome}: {verbo} {o.riempito:g} contracts of {a.inst_id} at {o.prezzo_medio:g} ({chi})"
            )
        propri_riempiti |= any(o.riempito > 0 for o in snap.propri(pref))
        if p.pos is not None and snap.pos != p.pos:
            log.info(kv("posizione", da=p.pos, a=snap.pos, apertura_pos=snap.apertura_pos_ms))
            if not propri_riempiti:
                log.info(
                    kv("allineato_al_portafoglio", da=p.pos, a=snap.pos, nota="changed by hand: the bot manages it")
                )
                self._notifica_sicura(
                    p.nome, f"{p.nome}: the position changed by hand from {p.pos:g} to {snap.pos:g}; the bot manages it"
                )
        p.pos = snap.pos

    # ------------------------------------------------------------------ once a day

    def _giornaliero(self, ora: int) -> None:
        giorno = ora // GIORNO_MS
        if self.giorno is None:
            self.giorno = giorno
            return
        if giorno == self.giorno:
            return
        self.giorno = giorno
        inizio, fine = (giorno - 1) * GIORNO_MS, giorno * GIORNO_MS
        for a in self.asset.values():
            if a.mercato is None:
                continue
            try:
                frame, trades = self._replay_asset(a, inizio, fine)
            except Exception as e:  # noqa: BLE001 - a report must never stop trading
                self._log.info(kv("replay_fallito", asset=a.inst_id, errore=f"{type(e).__name__}: {e}"))
                continue
            for p in self.persone:
                if p.u.slot == a.slot and p.pronto:
                    self._replay_persona(p, frame, trades, inizio, fine)
                    self._funding(p, inizio)

    def _replay_asset(self, a: Asset, inizio: int, fine: int):
        log = logger(f"asset.{a.inst_id}")
        frame = a.serie.confermate.join(indicatori.bande(a.serie.confermate))
        if self.giornaliera.confermate.empty:
            g = t = np.zeros(len(frame), dtype=bool)
        else:
            g, t = indicatori.filtri(self.giornaliera.confermate, frame.index)
        trades, decisioni = ripeti(frame, g, t, vendi_in_barra_entrata=True)
        inf, sup = frame["Lower_Band"].to_numpy(float), frame["Upper_Band"].to_numpy(float)
        confrontate, differenze, prima = 0, 0, None
        for k, d in enumerate(decisioni):
            vivo = a.decisioni.get(d.apertura)
            if vivo is None or not inizio <= _ms(d.apertura) < fine:
                continue
            confrontate += 1
            prossima = min(k + 1, len(frame) - 1)
            atteso = (inf[k], sup[k], d.armato, bool(g[prossima]), bool(t[prossima]))
            diverso = (
                _rel(vivo[0], atteso[0]) > TOLLERANZA_REPLAY
                or _rel(vivo[1], atteso[1]) > TOLLERANZA_REPLAY
                or vivo[2] != atteso[2]
                or (vivo[3] is not None and vivo[3] != atteso[3])
                or (vivo[4] is not None and vivo[4] != atteso[4])
            )
            if diverso:
                differenze += 1
                prima = prima or (d.apertura, vivo, atteso)
        log.info(
            kv(
                "replay_giornaliero",
                giorno=pd.Timestamp(inizio, unit="ms").date(),
                barre_confrontate=confrontate,
                differenze=differenze,
            )
        )
        if differenze:
            log.warning(kv("replay_differenze", prima_barra=prima[0], vivo=str(prima[1]), replay=str(prima[2])))
        return frame, trades

    def _replay_persona(self, p: Persona, frame: pd.DataFrame, trades, inizio: int, fine: int) -> None:
        indice = frame.index
        ingressi = sum(1 for t in trades if inizio <= _ms(indice[t.entrata]) < fine)
        uscite = sum(1 for t in trades if t.motivo != "aperta_alla_fine" and inizio <= _ms(indice[t.uscita]) < fine)
        fatti = [o for o in p.conto.storico if o.riempito > 0 and inizio <= (o.ultimo_fill_ms or 0) < fine]
        logger(f"utente.{p.nome}").info(
            kv(
                "replay_utente",
                giorno=pd.Timestamp(inizio, unit="ms").date(),
                ingressi_replay=ingressi,
                uscite_replay=uscite,
                acquisti_eseguiti=sum(1 for o in fatti if o.lato == "buy"),
                vendite_eseguite=sum(1 for o in fatti if o.lato == "sell"),
                manuali=sum(1 for o in fatti if o.ruolo(prefisso(p.u.n)) is None),
                trading=self.cfg.trading_abilitato,
            )
        )

    def _funding(self, p: Persona, inizio: int) -> None:
        log = logger(f"utente.{p.nome}")
        try:
            bollette = p.client.bollette_funding(self.asset[p.u.slot].strumento.inst_type, before=p.ultima_bolletta)
        except ErroreOkx as e:
            log.info(kv("funding_illeggibile", codice=e.codice))
            return
        for b in reversed(bollette):
            if b.get("instId") != p.conto.inst_id or (p.ultima_bolletta is None and int(b.get("ts") or 0) < inizio):
                continue
            log.info(
                kv(
                    "funding",
                    importo=float(b.get("balChg") or 0),
                    valuta=b.get("ccy"),
                    ts=b.get("ts"),
                    sottotipo=b.get("subType"),
                )
            )
        if bollette:
            p.ultima_bolletta = str(bollette[0].get("billId"))

    # ------------------------------------------------------------------ status and the loop

    def stato_testo(self, nomi: list[str] | None = None) -> str:
        """What `/status` shows: per user its asset, position, resting orders, G, Turtle, arm, last cycle."""
        righe = []
        for p in (p for p in self.persone if nomi is None or p.nome in nomi):
            a = self.asset[p.u.slot]
            m = a.mercato
            if not p.pronto:
                righe.append(f"{p.nome} · {a.inst_id}: refused — {p.rifiuto}")
                continue
            ordini = ", ".join(
                f"{RUOLI.get(o.ruolo(prefisso(p.u.n)), '?')} {o.sz - o.riempito:g}@{o.prezzo:g}"
                for o in (p.snap.propri(prefisso(p.u.n)) if p.snap else [])
            )
            quando = (
                pd.Timestamp(p.ultimo_ciclo_ms, unit="ms").strftime("%H:%M:%S UTC") if p.ultimo_ciclo_ms else "never"
            )
            filtri = (
                "asset down"
                if m is None
                else f"G {_si(m.g)}, Turtle {_si(m.turtle)}, armed {_si(riarma(m.armato_prima, m.barra))}"
            )
            stato = " · STOPPED: " + p.fermo if p.fermo else (" · paused" if p.pausa else "")
            righe.append(
                f"{p.nome} · {a.inst_id}: position {p.pos if p.pos is not None else '?'}; {p.perche or '-'}; "
                f"orders: {ordini or 'none'}; {filtri}; last cycle {quando}{stato}"
            )
        giu = [a.inst_id for a in self.asset.values() if a.giu]
        if giu:
            righe.append("down: " + ", ".join(giu))
        problemi = list(self.allarmi.attivi.values())
        if problemi:
            righe.append("open problems: " + " | ".join(problemi))
        if not self.cfg.trading_abilitato:
            righe.append("dry run: TRADING_ENABLED is off")
        return "\n".join(righe) or "no user"

    def esegui(self, dormi: Callable[[float], None] = time.sleep) -> None:
        """The loop: a cycle every `CYCLE_SECONDS` until SIGTERM. An exception costs one cycle, never the bot."""
        self.avvia()
        while not self.fermati:
            inizio = time.monotonic()
            try:
                self.ciclo()
            except Exception as e:  # noqa: BLE001 - the loop must survive any one cycle
                self._log.exception(kv("eccezione", errore=f"{type(e).__name__}: {e}"))
                self._notifica_sicura(None, f"⚠️ exception in a cycle: {type(e).__name__}: {str(e)[:200]}")
            resto = self.cfg.ciclo_secondi - (time.monotonic() - inizio)
            while resto > 0 and not self.fermati:
                dormi(min(resto, 1.0))
                resto -= 1.0
        self._log.info(kv("uscita", nota="the loop ended; resting orders stay on the book"))


def _riassunto(voluti) -> str:
    return (
        ";".join(f"{v.ruolo}:{v.lato}:{v.tipo}:{v.sz:g}@{v.prezzo if v.prezzo is not None else 'mkt'}" for v in voluti)
        or "none"
    )


def _rel(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return 0.0 if (math.isnan(a) and math.isnan(b)) else math.inf
    return abs(a / b - 1) if b else abs(a)


def _si(x: bool | None) -> str:
    return "?" if x is None else ("on" if x else "off")
