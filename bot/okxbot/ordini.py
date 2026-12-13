"""From the market and the wallet to the orders that should rest, and from those to what to change.

Three pure steps, run for each user at every cycle (§3.1, §3.3, §3.4, §3.8):

1. `voluti` — the orders that **should** rest now. The rules come from `passo` (the buy at the lower
   band, the target at the upper band, the Turtle, the arm); the wallet adds what only it can decide:
   - the position is the wallet's, whoever opened it: a manual buy is managed like the bot's own;
   - **a missed stop is executed late**: in position, and a close under `KAMA − 6·ATR` came after the
     position opened (`cTime`) → sell at market now. A buy made after that close is not sold. This rule
     also carries the stop decided at the close, and re-sends it every cycle until flat;
   - **a missed entry is never recovered**: the buy only ever rests at the last closed bar's band;
   - **an exit in this candle blocks a buy until the next one**, whoever made the exit;
   - **a short is decided by G**: G open → close it at market; G closed → leave it; no band order while
     it is open;
   - a partly filled buy keeps its unfilled rest until the close, and the take profit always covers the
     whole position, resized as it grows;
   - a pause stops buys, never the management of a position; a flatten request closes at market.
2. `riconcilia` — desired against resting: place what is missing, amend what is at the wrong price or
   size, cancel what should not be there. Only the bot's own orders are ever touched. Before a market
   order every own resting order is cancelled.
3. `controlla` — the gates before each order (§3.4): exposure cap, lot and tick, `minSz`, a price
   within 5% of the last, a finite price. A failed gate blocks that one order.

The size of a buy is computed when it is placed or moved to a new price, never on every cycle, so a
resting order is not amended (and does not lose its place in the queue) because the equity moved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Decimal

import pandas as pd

from okxbot.avvio import Strumento
from okxbot.config import Utente
from okxbot.conto import Istantanea, Ordine
from okxbot.passo import COMPRA, VENDI, Barra, Filtri, Stato, passo

PREZZO_PLAUSIBILE = 0.05  # an order more than 5% from the last price means bands on bad data (user, 2026-12-12)
MARGINE_COMMISSIONI = 0.001  # the share of the free margin kept back for fees: two taker fills of 0.05%
TAG_ACQUISTI = "cfbbuy"  # Cancel All After cancels only the orders with this tag: the buys (§3.4)

COMPRA_BANDA, PRESA_PROFITTO, STOP, CHIUDI_SHORT, AZZERA = "b", "t", "s", "c", "f"


@dataclass(frozen=True)
class Mercato:
    """One asset at this cycle, computed once from its candles and read by every user linked to it."""

    inst_id: str
    barra: Barra  # the last closed 15m bar
    inizio_barra_ms: int  # the open of the forming bar, i.e. the close of `barra`
    armato_prima: bool  # the arm before `barra`'s close; `passo` applies the close
    g: bool | None  # G for the forming bar; None when BTC's daily series cannot be read
    turtle: bool | None  # the Turtle for the forming bar; None reads as off: the target rests
    chiusure_sotto_stop_ms: tuple[int, ...]  # close times of the bars in memory that closed under the stop
    ultimo_prezzo: float


@dataclass(frozen=True)
class Voluto:
    ruolo: str
    lato: str  # buy / sell
    tipo: str  # post_only / market
    sz: float
    prezzo: float | None
    solo_riduzione: bool
    motivo: str


@dataclass(frozen=True)
class Richieste:
    """What the owner asked through the requests seam (§3.9): empty without Telegram."""

    pausa: bool = False
    azzera: bool = False


@dataclass(frozen=True)
class Operazione:
    tipo: str  # piazza / modifica / annulla
    ruolo: str
    voluto: Voluto | None = None
    ordine: Ordine | None = None
    motivo: str = ""


# ---------------------------------------------------------------------------------------------- numbers


def _passi(x: float, passo: float, verso) -> float:
    """`x` rounded to a multiple of `passo`, by `verso` (math.floor or math.ceil), exactly in decimal."""
    p = Decimal(str(passo))
    q = Decimal(repr(x)) / p
    intero = Decimal(verso(q + Decimal("1e-9")) if verso is math.floor else verso(q - Decimal("1e-9")))
    return float(intero * p)


def prezzo_acquisto(m: Mercato, s: Strumento) -> float:
    return _passi(m.barra.inferiore, s.tick_sz, math.floor)  # under the band, never above it


def prezzo_vendita(m: Mercato, s: Strumento) -> float:
    return _passi(m.barra.superiore, s.tick_sz, math.ceil)  # over the band, never below it


def formato(x: float, passo: float) -> str:
    """A price or a size as OKX wants it: the decimals of its tick or lot."""
    decimali = max(0, -Decimal(str(passo)).normalize().as_tuple().exponent)
    return f"{x:.{decimali}f}"


def dimensiona(snap: Istantanea, prezzo: float, s: Strumento, u: Utente, leva: int) -> float:
    """Contracts of a buy at `prezzo` (§3.8): the smallest of the share of equity times the leverage, the
    hard cap, and what the free margin carries less a fee margin; rounded down to the lot."""
    nozionale = min(
        snap.equity * u.wallet / 100 * leva,
        u.max_notional,
        snap.margine_libero * leva * (1 - MARGINE_COMMISSIONI),
    )
    if not nozionale > 0 or not prezzo > 0:
        return 0.0
    return _passi(nozionale / (prezzo * s.ct_val), s.lot_sz, math.floor)


# ---------------------------------------------------------------------------------------------- desired


def stop_mancato(m: Mercato, snap: Istantanea) -> bool:
    """A close under the stop level after the position opened: what the backtest would have sold."""
    aperta = snap.apertura_pos_ms or 0
    return any(t > aperta for t in m.chiusure_sotto_stop_ms)


def voluti(
    m: Mercato,
    snap: Istantanea,
    s: Strumento,
    u: Utente,
    leva: int,
    pref: str,
    richieste: Richieste = Richieste(),
) -> tuple[list[Voluto], str]:
    """The orders that should rest now, and the state in words for the log."""
    pos = snap.pos
    propri = snap.propri(pref)

    if richieste.azzera:
        if pos:
            lato = "sell" if pos > 0 else "buy"
            return [Voluto(AZZERA, lato, "market", abs(pos), None, True, "flatten requested")], "flatten requested"
        return [], "flat after a flatten request: paused"

    if pos < 0:
        if m.g:
            v = Voluto(CHIUDI_SHORT, "buy", "market", abs(pos), None, True, "a short while G is open: closed at market")
            return [v], f"short {abs(pos):g} with G open"
        return [], f"short {abs(pos):g} with G {'closed' if m.g is False else 'unreadable'}: left open"

    filtri = Filtri(g=bool(m.g), turtle=bool(m.turtle))

    if pos > 0:
        if stop_mancato(m, snap):
            v = Voluto(STOP, "sell", "market", pos, None, True, "a close under KAMA - 6 ATR since the position opened")
            return [v], f"long {pos:g}: stop"
        out = []
        px_b = prezzo_acquisto(m, s) if math.isfinite(m.barra.inferiore) else None
        for o in propri:
            # The unfilled rest of this bar's buy waits for the close; at the close the band moves and it goes.
            if o.ruolo(pref) == COMPRA_BANDA and o.riempito > 0 and px_b is not None and o.prezzo == px_b:
                out.append(
                    Voluto(
                        COMPRA_BANDA,
                        "buy",
                        "post_only",
                        o.sz - o.riempito,
                        o.prezzo,
                        False,
                        "rest of a partly filled buy",
                    )
                )
        # The stop is the wallet's rule (`stop_mancato` knows when the position opened), so `passo` is
        # asked only what rests while in position: the bar with its stop level blanked.
        _, azioni = passo(
            Stato(in_posizione=True, armato=m.armato_prima), replace(m.barra, livello_stop=math.nan), filtri
        )
        vendi = [a for a in azioni if a.tipo == VENDI]
        if vendi:
            out.append(
                Voluto(
                    PRESA_PROFITTO,
                    "sell",
                    "post_only",
                    pos,
                    prezzo_vendita(m, s),
                    True,
                    "take profit at the upper band",
                )
            )
            return out, f"long {pos:g}: take profit at the upper band"
        return out, f"long {pos:g}: Turtle on, the target is suspended"

    # Flat: `passo` decides, the stop's disarm at this close included.
    stato, azioni = passo(Stato(armato=m.armato_prima), m.barra, filtri)
    armato = stato.armato
    if richieste.pausa:
        return [], "flat, paused: no buy"
    if not any(a.tipo == COMPRA for a in azioni):
        if not armato:
            return [], "flat, disarmed since a close under the stop"
        if not m.g:
            return [], "flat, G closed" if m.g is False else "flat, G unreadable: no entry"
        return [], "flat, the bands are not ready"
    if snap.uscita_dopo(m.inizio_barra_ms):
        return [], "flat, an exit in this candle: no buy until the next"
    px = prezzo_acquisto(m, s)
    esistente = next((o for o in propri if o.ruolo(pref) == COMPRA_BANDA and o.prezzo == px), None)
    sz = esistente.sz - esistente.riempito if esistente is not None else dimensiona(snap, px, s, u, leva)
    if sz < s.min_sz:
        return [], f"flat, a buy of {sz:g} contracts is under minSz {s.min_sz:g}: none placed"
    return [
        Voluto(COMPRA_BANDA, "buy", "post_only", sz, px, False, "buy at the lower band")
    ], "flat, buy at the lower band"


def voluti_prova(
    m: Mercato, snap: Istantanea, s: Strumento, u: Utente, leva: int, pref: str, obiettivo: str
) -> tuple[list[Voluto], str]:
    """`TEST_ORDERS` (temporary, local only): the strategy replaced by one action, decided once at the first
    read of the wallet, sent through the same reconcile, gates and sender as the real orders.

    - `obiettivo` "long" (flat at start): a post-only buy one tick under the last price, sized like the band
      buy, moved to the price every cycle until something fills;
    - `obiettivo` "flat" (long at start): the whole position sold at market, reduce-only, re-sent until flat.

    Done, it wants nothing: a filled buy is left without a target or a stop.
    """
    pos = snap.pos
    if obiettivo == "flat":
        if pos > 0:
            return [Voluto(AZZERA, "sell", "market", pos, None, True, "test: close the position")], (
                f"test: long {pos:g}, selling at market"
            )
        return [], f"test done: {'flat' if pos == 0 else f'short {pos:g}, left alone'}"
    if pos != 0:
        return [], f"test done: {'long' if pos > 0 else 'short'} {abs(pos):g}"
    px = _passi(m.ultimo_prezzo - s.tick_sz, s.tick_sz, math.floor)  # at the last price it could cross
    esistente = next((o for o in snap.propri(pref) if o.ruolo(pref) == COMPRA_BANDA), None)
    # A resting buy keeps its size and only moves: its frozen margin would shrink a size computed again.
    sz = esistente.sz - esistente.riempito if esistente is not None else dimensiona(snap, px, s, u, leva)
    if sz < s.min_sz:
        return [], f"test: a buy of {sz:g} contracts is under minSz {s.min_sz:g}: none placed"
    return [Voluto(COMPRA_BANDA, "buy", "post_only", sz, px, False, "test: buy one tick under the last price")], (
        f"test: buying {sz:g} at {px:g}"
    )


# ---------------------------------------------------------------------------------------------- reconcile


def riconcilia(desiderati: list[Voluto], propri: list[Ordine], pref: str, s: Strumento) -> list[Operazione]:
    """Desired against the bot's own resting orders: cancels first, then amends and placements.

    A desired size is what should still rest; a resting order's is compared by its unfilled rest. OKX's
    `newSz` is the order's new total, filled part included, so an amend asks for the rest plus the fill.
    """
    ops: list[Operazione] = []
    if any(v.tipo == "market" for v in desiderati):
        # Every own order goes before a market order: the stop "cancels the resting orders and sells".
        ops += [Operazione("annulla", o.ruolo(pref), ordine=o, motivo="before a market order") for o in propri]
        ops += [Operazione("piazza", v.ruolo, voluto=v, motivo=v.motivo) for v in desiderati]
        return ops
    per_ruolo: dict[str, list[Ordine]] = {}
    for o in propri:
        per_ruolo.setdefault(o.ruolo(pref), []).append(o)
    voluti_per_ruolo = {v.ruolo: v for v in desiderati}
    for ruolo, ordini in per_ruolo.items():
        if ruolo not in voluti_per_ruolo:
            ops += [Operazione("annulla", ruolo, ordine=o, motivo="no longer wanted") for o in ordini]
        else:
            ops += [Operazione("annulla", ruolo, ordine=o, motivo="a duplicate") for o in ordini[1:]]
    for v in desiderati:
        ordini = per_ruolo.get(v.ruolo, [])
        if not ordini:
            ops.append(Operazione("piazza", v.ruolo, voluto=v, motivo=v.motivo))
            continue
        o = ordini[0]
        stesso_prezzo = abs(o.prezzo - v.prezzo) < s.tick_sz / 2
        if not stesso_prezzo or abs((o.sz - o.riempito) - v.sz) >= s.lot_sz / 2:
            ops.append(
                Operazione(
                    "modifica",
                    v.ruolo,
                    voluto=replace(v, sz=v.sz + o.riempito),
                    ordine=o,
                    motivo="new band" if not stesso_prezzo else "new size",
                )
            )
    return ops


# ---------------------------------------------------------------------------------------------- gates


def controlla(
    op: Operazione, snap: Istantanea, s: Strumento, u: Utente, leva: int, ultimo_prezzo: float, pref: str
) -> str | None:
    """Why this order must not be sent, or None. Cancels always pass.

    Every check **fails closed**: a comparison with NaN is False, so each one is written as "not within the
    limit" and a missing number blocks the order instead of waving it through. The exposure cap counts the
    whole long side, the position and every own resting buy plus this order: a buy duplicated by a lost
    answer, or one placed beside a position, cannot take it past `USER<n>_MAX_NOTIONAL`.
    """
    if op.tipo == "annulla" or op.voluto is None:
        return None
    v = op.voluto
    riempito = op.ordine.riempito if op.ordine is not None else 0.0
    if not (v.sz - riempito > 0 and v.sz >= s.min_sz):
        return f"size {v.sz:g} under minSz {s.min_sz:g}"
    if not abs(v.sz / s.lot_sz - round(v.sz / s.lot_sz)) <= 1e-6:
        return f"size {v.sz:g} not a multiple of lotSz {s.lot_sz:g}"
    if v.tipo == "market":
        # A market order only ever closes: the stop, a short, /flat. One that could open is a bug.
        return None if v.solo_riduzione else "a market order that is not reduce-only"
    if v.prezzo is None or not (math.isfinite(v.prezzo) and v.prezzo > 0):
        return f"no valid price ({v.prezzo})"
    if not abs(v.prezzo / s.tick_sz - round(v.prezzo / s.tick_sz)) <= 1e-6:
        return f"price {v.prezzo} not a multiple of tickSz {s.tick_sz:g}"
    if not (math.isfinite(ultimo_prezzo) and ultimo_prezzo > 0):
        return f"no last price to check {v.prezzo} against"
    scarto = abs(v.prezzo / ultimo_prezzo - 1)
    if not scarto <= PREZZO_PLAUSIBILE:
        return f"price {v.prezzo} is {scarto:.1%} from the last {ultimo_prezzo}: bad data?"
    if v.solo_riduzione:
        return None
    ct = s.ct_val
    aggiunge = (v.sz - riempito) * v.prezzo * ct  # what this order adds to the long side once it fills
    tiene = (op.ordine.sz - riempito) * op.ordine.prezzo * ct if op.ordine is not None else 0.0
    altri = sum(
        (o.sz - o.riempito) * o.prezzo * ct
        for o in snap.propri(pref)
        if o.lato == "buy" and (op.ordine is None or o.cl_ord_id != op.ordine.cl_ord_id)
    )
    posizione = max(snap.pos, 0.0) * v.prezzo * ct
    totale = posizione + altri + aggiunge
    parti = f"position {posizione:.2f} + resting buys {altri:.2f} + this {aggiunge:.2f}"
    if not totale <= u.max_notional * (1 + 1e-9):
        return f"exposure {totale:.2f} ({parti}) over USER{u.n}_MAX_NOTIONAL {u.max_notional:g}"
    tetto = snap.equity * u.wallet / 100 * leva
    if not totale <= tetto * (1 + 1e-9):
        return f"exposure {totale:.2f} ({parti}) over {u.wallet:g}% of equity {snap.equity:.2f} x {leva}"
    if not aggiunge <= (snap.margine_libero * leva + tiene) * (1 + 1e-9):
        return f"notional {aggiunge:.2f} over what the free margin {snap.margine_libero:.2f} carries at {leva}x"
    return None


def id_ordine(pref: str, ruolo: str, barra: pd.Timestamp, progressivo: int) -> str:
    """`cfb<n>u` + role + the bar `yymmddHHMM` + a 2-digit counter: at most 32 alphanumerics (§6.2)."""
    return f"{pref}{ruolo}{barra:%y%m%d%H%M}{progressivo % 100:02d}"
