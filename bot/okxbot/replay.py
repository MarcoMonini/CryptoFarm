"""`passo` replayed over candles, with the exchange simulated on them (§3.1, §3.5).

The orders `passo` returns at a close rest during the next bar and fill as the backtest's «Previous
bar's band» execution fills them: a buy when the bar's low reaches its price, at `min(open, price)`; a
sell when the high reaches it, at `max(open, price)`; a market sell at the bar's open. It is what the
parity test compares with `trade_book.costruisci`, and what the bot's daily line compares its own
decisions and fills with.

`vendi_in_barra_entrata` is the one rule where the bot differs from the backtest (§3.3): a take profit
placed inside the bar that fills the entry can fill in that same bar. The backtest cannot assume it,
because a 15m candle does not say whether the high came after the low; off for parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from okxbot.passo import COMPRA, VENDI, VENDI_MERCATO, Azione, Barra, Filtri, Stato, passo

OBIETTIVO = "obiettivo"
STOP = "stop"
APERTA = "aperta_alla_fine"


@dataclass(frozen=True)
class Trade:
    entrata: int  # bar positions in the frame
    uscita: int  # the last bar for a trade still open
    prezzo_entrata: float
    prezzo_uscita: float
    motivo: str


@dataclass(frozen=True)
class Decisione:
    """What `passo` decided at one close: the arm, and the orders for the next bar."""

    apertura: pd.Timestamp
    armato: bool
    azioni: tuple[Azione, ...]


def barre(frame: pd.DataFrame) -> list[Barra]:
    """The frame's rows as `Barra`, the frame carrying the columns of `indicatori.bande`."""
    # Python floats, not numpy's: they reach the log lines and the decimal rounding of order prices.
    kama = frame["KAMA"].to_numpy(float).tolist()
    precedente = [math.nan, *kama[:-1]]
    colonne = [frame[c].to_numpy(float).tolist() for c in ("High", "Close", "Lower_Band", "Upper_Band", "Livello_stop")]
    return [
        Barra(t, alto, chiusura, k, kp, inf, sup, stop)
        for t, alto, chiusura, k, kp, inf, sup, stop in zip(frame.index, *colonne[:2], kama, precedente, *colonne[2:])
    ]


def ripeti(
    frame: pd.DataFrame,
    g: np.ndarray,
    turtle: np.ndarray,
    vendi_in_barra_entrata: bool = False,
    stato: Stato | None = None,
) -> tuple[list[Trade], list[Decisione]]:
    """Every trade and every close's decision over `frame`. `g[k]` and `turtle[k]` read at bar k's open."""
    apertura, alto, basso, chiusura = (frame[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
    superiore = frame["Upper_Band"].to_numpy(float)
    n = len(frame)
    stato = stato or Stato()
    ordini: list[Azione] = []
    trades: list[Trade] = []
    decisioni: list[Decisione] = []
    b, prezzo_b = -1, math.nan

    def esci(k: int, prezzo: float, motivo: str) -> None:
        nonlocal stato
        trades.append(Trade(b, k, prezzo_b, prezzo, motivo))
        stato = Stato(in_posizione=False, armato=stato.armato)

    for k, barra in enumerate(barre(frame)):
        for azione in ordini:
            if azione.tipo == VENDI_MERCATO:
                esci(k, apertura[k], STOP)
            elif azione.tipo == COMPRA and basso[k] <= azione.prezzo:
                b, prezzo_b = k, min(apertura[k], azione.prezzo)
                stato = Stato(in_posizione=True, armato=stato.armato, entrata=frame.index[k])
                if vendi_in_barra_entrata and not turtle[k] and k > 0 and alto[k] >= superiore[k - 1]:
                    esci(k, superiore[k - 1], OBIETTIVO)
            elif azione.tipo == VENDI and alto[k] >= azione.prezzo:
                esci(k, max(apertura[k], azione.prezzo), OBIETTIVO)
        prossima = min(k + 1, n - 1)
        stato, ordini = passo(stato, barra, Filtri(bool(g[prossima]), bool(turtle[prossima])))
        decisioni.append(Decisione(barra.apertura, stato.armato, tuple(ordini)))
    if stato.in_posizione:
        trades.append(Trade(b, n - 1, prezzo_b, chiusura[n - 1], APERTA))
    return trades, decisioni
