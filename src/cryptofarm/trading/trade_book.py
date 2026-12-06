"""The trade book: every «ATR Bands» trade with the bars it lived through.

Built for `.claude/docs/atr-bands-exits.md`: to find a defensive exit that avoids the bad trades
without touching the winners, one needs the trades *and* their intermediate bars, not a list of
profits. The structure is three layers.

- **F**, the indicator frame, comes from the caller (`indicators.add_technical_indicator`) and is
  never copied. `Riferimenti` extracts its columns as numpy arrays once, because per-row reads of a
  DataFrame are where the simulator used to spend its time (CLAUDE.md, "Per-row reads go through
  numpy arrays extracted before the loop").
- **S**, the signals, are per-bar arrays: the entry and exit conditions and the price each would be
  filled at. They do **not** depend on the position, because the bands do not: that is what makes
  `prossima_uscita` — the first bar from `i` on which the target is touched — a single reverse scan
  instead of a simulation.
- **T**, one row per trade, with the state at entry (ATR₀, KAMA₀, the bands, the regime flag) and the
  excursions MAE/MFE in ATR₀ units. The screening of §5.4 reads this table.

What the design in §5.1 also asked for and is **deliberately not here**: the parquet cache keyed by a
hash of the parameters, and **P**, the per-bar table with CSR offsets. The frame builds in 0.7 s over
nine years of 15m candles and the trace is instant, so the cache would guard nothing; and P was only
ever "the fast path" for conditions that §5.3 says must be written on a leg anyway — two
implementations of one thing, with a test to keep them equal. Conditions read the leg directly
(`exit_conditions.py`). Add either back when a measurement is actually too slow.

The **gate G** of §3.1 lives in `traccia`, not in `strategies.atr_buy_sell_simulation`: it changes
which entries happen, and keeping it here leaves the page's strategy and the golden master alone
until something passes screening. `test_trade_book.py` pins the trace against that strategy's own
signals for all three executions, which is what stops the two from drifting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptofarm.trading.pnl import FEE_PERCENT, TAKER_FEE_PERCENT
from cryptofarm.trading.strategies import ATR_BANDS_EXECUTIONS, _LiveBands, _StopDifensivo

# Which side of the book each execution fills on, and so which fee its legs pay. The close execution
# is a market order at the close (taker); the two band executions are resting limit orders (maker).
# A defensive exit is always taker: either a market order at the next open, or a stop that becomes
# one when it is hit (§4.1).
COMMISSIONE_ESECUZIONE = {
    "chiusura": TAKER_FEE_PERCENT,
    "banda": FEE_PERCENT,
    "precedente": FEE_PERCENT,
}
# Allowance for the stop orders of §4.1, in percent of the price. Starting value from the design.
SLIPPAGGIO_PERCENT = 0.05


@dataclass(frozen=True)
class Riferimenti:
    """F's columns as numpy arrays. One instance per frame, shared by every condition and leg."""

    apertura: np.ndarray
    massimo: np.ndarray
    minimo: np.ndarray
    chiusura: np.ndarray
    kama: np.ndarray
    atr: np.ndarray
    inferiore: np.ndarray
    superiore: np.ndarray
    indice: pd.DatetimeIndex

    @property
    def n(self) -> int:
        return len(self.chiusura)


def riferimenti(frame: pd.DataFrame) -> Riferimenti:
    colonne = ("Open", "High", "Low", "Close", "KAMA", "ATR", "Lower_Band", "Upper_Band")
    apertura, massimo, minimo, chiusura, kama, atr, inferiore, superiore = (
        frame[c].to_numpy(dtype=float) for c in colonne
    )
    return Riferimenti(apertura, massimo, minimo, chiusura, kama, atr, inferiore, superiore, frame.index)


@dataclass(frozen=True)
class Segnali:
    """The per-bar entry/exit conditions and their fills, plus `prossima_uscita`.

    `prossima_uscita[i]` is the first `j >= i` with `uscita[j]`, or `n` if there is none. A trade
    entered at bar `b` and left to its target exits at `prossima_uscita[b + 1]` — entry and exit
    never share a bar — so the *shadow trade* of any bar costs one array lookup (§5.5).
    """

    esecuzione: str
    entrata: np.ndarray
    prezzo_entrata: np.ndarray
    uscita: np.ndarray
    prezzo_uscita: np.ndarray
    prossima_uscita: np.ndarray


def segnali(
    frame: pd.DataFrame,
    esecuzione: str = "precedente",
    kama_window: int = 10,
    kama_pow1: int = 2,
    kama_pow2: int = 30,
    atr_window: int = 6,
    atr_multiplier: float = 1.6,
    penetrazione_bp: float = 0.0,
) -> Segnali:
    """The signal layer of «ATR Bands», for one of the three executions of PR #17.

    `penetrazione_bp` is the queue-position question of §8 item 4, in a form that can be measured.
    The design asked for *touch versus trade-through* — `Low[i] <= level` against `Low[i] < level` —
    but over five years of real BTC 15m candles the two give **the same 33,661 bars**: the band is a
    float computed from KAMA and ATR, not a round tick, so an exact tie never happens and the strict
    inequality asks for nothing. What the concern is really about is that at the level there is a
    queue ahead of the order, so it fills only if the price goes *past* it. That is a margin, not an
    inequality: the limit fills when `Low[i] <= level·(1 − penetrazione_bp/10⁴)`. Zero is today's
    behaviour. It only changes the `precedente` execution, the only one that rests an order.
    """
    if esecuzione not in ATR_BANDS_EXECUTIONS:
        raise ValueError(f"esecuzione must be one of {ATR_BANDS_EXECUTIONS}, not {esecuzione!r}")
    rif = riferimenti(frame)
    n = rif.n
    entrata = np.zeros(n, dtype=bool)
    uscita = np.zeros(n, dtype=bool)
    prezzo_entrata = np.full(n, np.nan)
    prezzo_uscita = np.full(n, np.nan)

    if esecuzione == "chiusura":
        entrata[1:] = rif.minimo[1:] <= rif.inferiore[1:]
        uscita[1:] = rif.massimo[1:] >= rif.superiore[1:]
        prezzo_entrata[1:] = rif.chiusura[1:]
        prezzo_uscita[1:] = rif.chiusura[1:]
    elif esecuzione == "precedente":
        giu, su = rif.inferiore[:-1], rif.superiore[:-1]
        margine = penetrazione_bp / 1e4
        entrata[1:] = rif.minimo[1:] <= giu * (1 - margine)
        uscita[1:] = rif.massimo[1:] >= su * (1 + margine)
        # The fill is still at the resting level, not at the penetrated price: the margin says
        # whether the order filled at all, it does not improve its price.
        prezzo_entrata[1:] = np.minimum(rif.apertura[1:], giu)
        prezzo_uscita[1:] = np.maximum(rif.apertura[1:], su)
    else:
        live = _LiveBands(frame, kama_window, kama_pow1, kama_pow2, atr_window, atr_multiplier)
        for i in range(live.first, n):
            acquisto = live.buy_price(i)
            if acquisto is not None:
                entrata[i], prezzo_entrata[i] = True, acquisto
            vendita = live.sell_price(i)
            if vendita is not None:
                uscita[i], prezzo_uscita[i] = True, vendita

    # First `j >= i` with an exit signal, from one reverse scan; `n` where there is none.
    prossima = np.full(n + 1, n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        prossima[i] = i if uscita[i] else prossima[i + 1]
    return Segnali(esecuzione, entrata, prezzo_entrata, uscita, prezzo_uscita, prossima)


def traccia(seg: Segnali, regime: np.ndarray | None = None) -> list[tuple[int, int]]:
    """The baseline sequence of trades as `(entry bar, exit bar)`, the exit `-1` when still open.

    Equal by construction to the loop in `strategies.atr_buy_sell_simulation`: enter on the first
    signalling bar, exit at the target on a **later** bar, and look for the next entry from the bar
    after that exit — so entry and exit never share a bar, in either direction.

    `regime` is the gate **G** of §3.1: a boolean per bar, `False` where no new position may be
    opened. The gate acts on entries only (option (i)): a trade already open runs to its target.
    """
    n = len(seg.entrata)
    ammessa = seg.entrata if regime is None else (seg.entrata & np.asarray(regime, dtype=bool))
    trades: list[tuple[int, int]] = []
    i = 0
    while i < n:
        candidate = np.flatnonzero(ammessa[i:])
        if not len(candidate):
            break
        b = i + int(candidate[0])
        x = int(seg.prossima_uscita[b + 1])
        trades.append((b, x if x < n else -1))
        if x >= n:
            break
        i = x + 1
    return trades


def traccia_difesa(
    seg: Segnali,
    guardia: _StopDifensivo | None,
    regime: np.ndarray | None = None,
    tieni: np.ndarray | None = None,
) -> list[tuple[int, int, bool]]:
    """`traccia` with the defensive stop: `(entry bar, exit bar, by the stop)`, the exit `-1` when open.

    A bar loop, because the disarm is a state the reverse scan cannot carry. Order inside bar `k`, as
    in `strategies.atr_buy_sell_simulation`: a stop decided at the previous close fills at the open;
    then a base entry if flat, armed and admitted (never on the bar of an exit); then the target on a
    bar after the entry; then, at the close, the re-arm and the stop.

    `guardia` None is no stop. `tieni` is the Turtle flag: where True the target does not sell.
    """
    n = len(seg.entrata)
    vende = np.ones(n, dtype=bool) if tieni is None else ~np.asarray(tieni, dtype=bool)
    ammessa = seg.entrata if regime is None else (seg.entrata & np.asarray(regime, dtype=bool))
    trades: list[tuple[int, int, bool]] = []
    b, dentro, pendente = -1, False, False
    for k in range(n):
        uscito = False
        if pendente:
            trades.append((b, k, True))
            dentro, pendente, uscito = False, False, True
        if not dentro and not uscito and (guardia is None or guardia.armato) and ammessa[k]:
            b, dentro = k, True
        elif dentro and k > b and seg.uscita[k] and vende[k]:
            trades.append((b, k, False))
            dentro = False
        if guardia is not None:
            pendente = guardia.fine_barra(k, dentro, float(seg.prezzo_entrata[b]) if dentro else 0.0)
    if dentro:
        trades.append((b, -1, False))
    return trades


# ---------------------------------------------------------------------------------------------
# T, one row per trade
# ---------------------------------------------------------------------------------------------

COLONNE_T = (
    "trade_id",
    "barra_entrata",
    "barra_uscita",
    "tempo_entrata",
    "tempo_uscita",
    "prezzo_entrata",
    "prezzo_uscita",
    "motivo_uscita",
    "lordo_%",
    "netto_%",
    "barre",
    "atr0",
    "kama0",
    "inferiore0",
    "superiore0",
    "mae_%",
    "mfe_%",
    "mae_atr0",
    "mfe_atr0",
    "barre_a_mae",
    "barre_a_mfe",
    "regime0",
)


@dataclass
class TradeBook:
    """F, S and T together, plus the parameters they were built with."""

    frame: pd.DataFrame
    rif: Riferimenti
    seg: Segnali
    trades: pd.DataFrame
    parametri: dict

    def gamba(self, j: int) -> Gamba:
        riga = self.trades.iloc[j]
        return Gamba(
            entrata=int(riga["barra_entrata"]),
            prezzo=float(riga["prezzo_entrata"]),
            atr0=float(riga["atr0"]),
            ultima=int(riga["barra_uscita"]),
        )


@dataclass(frozen=True)
class Gamba:
    """One stretch of being long: where it started, at what price, with which ATR₀, and its last bar.

    A condition is written on a leg and not on a trade because a re-entry inside an episode (§4.2) is
    a new leg with its own entry price, ATR₀ and bar count, while being the same trade's episode.
    """

    entrata: int
    prezzo: float
    atr0: float
    ultima: int

    @property
    def barre(self) -> np.ndarray:
        """The bars a condition may read: from the one **after** the entry to the last, inclusive."""
        return np.arange(self.entrata + 1, self.ultima + 1)


def costruisci(
    frame: pd.DataFrame,
    seg: Segnali | None = None,
    regime: np.ndarray | None = None,
    stop: str | None = None,
    stop_atr: float = 6.0,
    stop_percent: float = 4.0,
    tieni: np.ndarray | None = None,
    **parametri,
) -> TradeBook:
    """F + S + T for one configuration. `parametri` are the indicator and execution parameters.

    `stop` is the defensive stop of `strategies._StopDifensivo`; its exits are `motivo_uscita = "stop"`,
    filled at the open of the bar after the deciding close. They and a trade still open at the end pay
    the taker fee on the exit in `netto_%`. `tieni` is the Turtle flag (`traccia_difesa`).
    """
    if seg is None:
        seg = segnali(frame, **parametri)
    rif = riferimenti(frame)
    n = rif.n
    if stop is None and tieni is None:
        coppie = [(b, x, False) for b, x in traccia(seg, regime)]
    else:
        guardia = None if stop is None else _StopDifensivo(frame, stop, stop_atr, stop_percent)
        coppie = traccia_difesa(seg, guardia, regime, tieni)
    commissione = COMMISSIONE_ESECUZIONE[seg.esecuzione] / 100.0
    regime_array = None if regime is None else np.asarray(regime, dtype=bool)

    righe = []
    for j, (b, x, da_stop) in enumerate(coppie):
        aperta = x < 0
        ultima = n - 1 if aperta else x
        entrata_prezzo = float(seg.prezzo_entrata[b])
        if aperta:
            uscita_prezzo = float(rif.chiusura[ultima])
        elif da_stop:
            uscita_prezzo = float(rif.apertura[x])
        else:
            uscita_prezzo = float(seg.prezzo_uscita[x])
        lordo = (uscita_prezzo / entrata_prezzo - 1) * 100
        # A stop is a market order; a trade open at the end is closed at market too, as the batch
        # backtest and `scripts.atr_exit_lab.operazioni` price it.
        f_uscita = max(TAKER_FEE_PERCENT / 100.0, commissione) if (da_stop or aperta) else commissione
        netto = ((uscita_prezzo / entrata_prezzo) * (1 - commissione) * (1 - f_uscita) - 1) * 100
        # A stop fills at the open of its exit bar: the rest of that bar happened after the trade.
        barre = np.arange(b + 1, ultima if da_stop else ultima + 1)
        if len(barre):
            minimi, massimi = rif.minimo[barre], rif.massimo[barre]
            i_mae, i_mfe = int(np.argmin(minimi)), int(np.argmax(massimi))
            mae = (minimi[i_mae] / entrata_prezzo - 1) * 100
            mfe = (massimi[i_mfe] / entrata_prezzo - 1) * 100
            barre_mae, barre_mfe = i_mae + 1, i_mfe + 1
        else:  # a trade that exits on the bar after its entry has no bar of its own to excurse in
            mae = mfe = 0.0
            barre_mae = barre_mfe = 0
        atr0 = float(rif.atr[b])
        righe.append(
            {
                "trade_id": j,
                "barra_entrata": b,
                "barra_uscita": ultima,
                "tempo_entrata": rif.indice[b],
                "tempo_uscita": rif.indice[ultima],
                "prezzo_entrata": entrata_prezzo,
                "prezzo_uscita": uscita_prezzo,
                "motivo_uscita": "aperta_alla_fine" if aperta else ("stop" if da_stop else "obiettivo"),
                "lordo_%": lordo,
                "netto_%": netto,
                "barre": ultima - b,
                "atr0": atr0,
                "kama0": float(rif.kama[b]),
                "inferiore0": float(rif.inferiore[b]),
                "superiore0": float(rif.superiore[b]),
                "mae_%": mae,
                "mfe_%": mfe,
                "mae_atr0": mae / 100 * entrata_prezzo / atr0 if atr0 > 0 else np.nan,
                "mfe_atr0": mfe / 100 * entrata_prezzo / atr0 if atr0 > 0 else np.nan,
                "barre_a_mae": barre_mae,
                "barre_a_mfe": barre_mfe,
                "regime0": True if regime_array is None else bool(regime_array[b]),
            }
        )
    trades = pd.DataFrame(righe, columns=list(COLONNE_T))
    parametri = dict(parametri)
    if stop is not None:
        parametri.update(stop=stop, stop_atr=stop_atr, stop_percent=stop_percent)
    return TradeBook(frame=frame, rif=rif, seg=seg, trades=trades, parametri=parametri)


def classi(netto: np.ndarray, quantile_grandi: float = 0.10) -> np.ndarray:
    """`vincente` / `perdente_piccolo` / `perdente_grande`, the classes of §5.4.

    A large loser is the **worst `quantile_grandi`** of trades by net result (the user's decision of
    2026-12-03), computed on the baseline trades of the period being read, so the threshold is a
    property of that period and is printed with the table.
    """
    netto = np.asarray(netto, dtype=float)
    out = np.where(netto > 0, "vincente", "perdente_piccolo").astype(object)
    if len(netto):
        soglia = float(np.quantile(netto, quantile_grandi))
        out[(netto <= soglia) & (netto <= 0)] = "perdente_grande"
    return out.astype(str)


def soglia_grandi(netto: np.ndarray, quantile_grandi: float = 0.10) -> float:
    netto = np.asarray(netto, dtype=float)
    return float(np.quantile(netto, quantile_grandi)) if len(netto) else float("nan")
