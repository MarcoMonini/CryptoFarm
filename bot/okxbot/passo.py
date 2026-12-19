"""The strategy step: the only place the rules of «ATR Bands» live in the bot (§3.1).

`passo(stato, barra, filtri) -> (stato, azioni)` runs at each 15m close. It reads the bar that just
closed and returns the orders that should rest during the next bar:

- **flat, armed, G open** → a buy resting at this bar's lower band;
- **in position, Turtle off** → a sell resting at this bar's upper band (the target);
- **in position, Turtle on** → nothing resting: the Turtle suspends the target, it does not exit;
- **a close under `KAMA − 6·ATR`** → disarms entries, and in position sells at market now (the
  backtest's "next open"). It is decided at the close only, never on a wick inside the bar;
- **re-arm** when a high reaches the previous bar's KAMA, tested before the stop at the same close, so
  entries come back from the bar after.

It is `trade_book.traccia_difesa` turned inside out, one bar at a time. Fills are not its business:
whether the position is open comes in through `stato.in_posizione` (the replay sets it from the candles,
the live bot from the wallet). `tests/test_bot_parity.py` replays it over the store against the trade book.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

COMPRA = "compra"
VENDI = "vendi"
VENDI_MERCATO = "vendi_mercato"


@dataclass(frozen=True)
class Barra:
    """A closed 15m bar and what the rules read of it."""

    apertura: pd.Timestamp
    alto: float
    chiusura: float
    kama: float
    kama_precedente: float  # the previous bar's KAMA: a high reaching it re-arms entries
    inferiore: float
    superiore: float
    livello_stop: float  # KAMA − 6·ATR; NaN while the ATR is not seeded


@dataclass(frozen=True)
class Filtri:
    """G and the Turtle for the **next** bar: the daily flags as they read at its open."""

    g: bool
    turtle: bool


@dataclass(frozen=True)
class Stato:
    in_posizione: bool = False
    armato: bool = True
    entrata: pd.Timestamp | None = None  # open time of the entry bar, for the log


@dataclass(frozen=True)
class Azione:
    tipo: str  # COMPRA, VENDI or VENDI_MERCATO
    prezzo: float | None = None  # None for a market order


def riarma(armato: bool, barra: Barra) -> bool:
    """The arm after this close: re-armed by a high at the previous KAMA, disarmed by a close under the stop."""
    if not armato and barra.alto >= barra.kama_precedente:
        armato = True
    return False if scatta_lo_stop(barra) else armato


def scatta_lo_stop(barra: Barra) -> bool:
    # A comparison with NaN is False: no stop before the ATR is seeded.
    return barra.chiusura < barra.livello_stop


def passo(stato: Stato, barra: Barra, filtri: Filtri) -> tuple[Stato, list[Azione]]:
    armato = riarma(stato.armato, barra)
    nuovo = replace(stato, armato=armato)
    if stato.in_posizione:
        if scatta_lo_stop(barra):
            return nuovo, [Azione(VENDI_MERCATO)]
        if filtri.turtle or not math.isfinite(barra.superiore):
            return nuovo, []
        return nuovo, [Azione(VENDI, barra.superiore)]
    if armato and filtri.g and math.isfinite(barra.inferiore):
        return nuovo, [Azione(COMPRA, barra.inferiore)]
    return nuovo, []
