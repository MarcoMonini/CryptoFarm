"""The indicators of «ATR Bands» as the bot reads them: the bands, the stop level, G and the Turtle.

The formulas are the backtest's, written again because the bot never imports `cryptofarm`
(`.claude/docs/live-bot-okx.md` §3.10):

- KAMA and the Wilder ATR come from `ta` 0.11, the library `trading/indicators.add_technical_indicator`
  uses, with the bands `KAMA ± 3·ATR` blanked for the first `ATR_FINESTRA` rows as it does;
- the stop level is `KAMA − 6·ATR`, blank where `ta` still holds the ATR at zero before its seed, as in
  `strategies._StopDifensivo`;
- G is BTC's daily close above its 100-day mean (`exit_conditions.gate_orso`), the Turtle flag is on at
  the highest close of 20 days and off at the lowest of 10 (`turtle_giornaliero`). Both are read at each
  15m bar's **open** on the last closed daily bar (`mtf.align_to_lower`): a daily bar labelled `d` is
  known from `d + 1 day`.

`tests/test_bot_indicatori.py`, in the project's suite, holds every one of them equal to the original.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import KAMAIndicator
from ta.volatility import AverageTrueRange

# The strategy's parameters: one set for every asset (§3.8), the baseline every measurement ran on
# (`config.ATR_BANDS_BASE["15m"]`, the 6-ATR stop, G at 100 days, the Turtle 20/10).
KAMA_FINESTRA = 96
KAMA_POW1 = 2
KAMA_POW2 = 30
ATR_FINESTRA = 32
ATR_MOLTIPLICATORE = 3.0
STOP_ATR = 6.0
G_MEDIA = 100
TURTLE_ALTO = 20
TURTLE_BASSO = 10

GIORNO = pd.Timedelta(days=1)


def bande(candele: pd.DataFrame) -> pd.DataFrame:
    """KAMA, ATR, the two bands and the stop level for every row of `candele` (Open/High/Low/Close).

    Only confirmed candles go in: a forming row would move the last bar's bands with the price.
    """
    alto, basso, chiusura = (candele[c].astype(float) for c in ("High", "Low", "Close"))
    kama = KAMAIndicator(close=chiusura, window=KAMA_FINESTRA, pow1=KAMA_POW1, pow2=KAMA_POW2).kama()
    if len(chiusura) < ATR_FINESTRA:
        atr = pd.Series(np.nan, index=chiusura.index)
    else:
        atr = AverageTrueRange(high=alto, low=basso, close=chiusura, window=ATR_FINESTRA).average_true_range()
    superiore = kama + ATR_MOLTIPLICATORE * atr
    inferiore = kama - ATR_MOLTIPLICATORE * atr
    superiore.iloc[:ATR_FINESTRA] = np.nan
    inferiore.iloc[:ATR_FINESTRA] = np.nan
    livello_stop = (kama - STOP_ATR * atr).where(atr > 0)
    return pd.DataFrame(
        {"KAMA": kama, "ATR": atr, "Lower_Band": inferiore, "Upper_Band": superiore, "Livello_stop": livello_stop},
        index=candele.index,
    )


def gate_giornaliero(giornaliere: pd.DataFrame) -> pd.Series:
    """G per daily bar: the close above its `G_MEDIA`-day mean. Off until the mean exists."""
    chiuse = giornaliere["Close"].astype(float)
    media = chiuse.rolling(G_MEDIA).mean()
    return (chiuse > media) & media.notna()


def turtle_giornaliero(giornaliere: pd.DataFrame) -> pd.Series:
    """The Turtle flag per daily bar: on at the highest close of 20 days, off at the lowest of 10."""
    chiuse = giornaliere["Close"].astype(float)
    valori = chiuse.to_numpy()
    massimo = chiuse.rolling(TURTLE_ALTO).max().to_numpy()
    minimo = chiuse.rolling(TURTLE_BASSO).min().to_numpy()
    acceso = np.zeros(len(valori), dtype=bool)
    stato = False
    for i, x in enumerate(valori):
        if not stato and x >= massimo[i]:
            stato = True
        elif stato and x <= minimo[i]:
            stato = False
        acceso[i] = stato
    return pd.Series(acceso, index=chiuse.index)


def leggi_alle_aperture(serie_giornaliera: pd.Series, aperture: pd.DatetimeIndex) -> np.ndarray:
    """A daily flag as it reads at each instant of `aperture`: the value of the last daily bar closed by then.

    A daily bar labelled `d` closes at `d + 1 day`. Before the first close the flag is off: the macro
    picture is unknown and the rule is to abstain.
    """
    disponibile = pd.Series(serie_giornaliera.to_numpy(dtype=float), index=serie_giornaliera.index + GIORNO)
    letto = disponibile.reindex(pd.DatetimeIndex(aperture), method="ffill").to_numpy()
    return np.nan_to_num(letto, nan=0.0) > 0.5


def filtri(giornaliere: pd.DataFrame, aperture: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """G and the Turtle for bars opening at `aperture`, from BTC's daily candles."""
    return (
        leggi_alle_aperture(gate_giornaliero(giornaliere), aperture),
        leggi_alle_aperture(turtle_giornaliero(giornaliere), aperture),
    )
