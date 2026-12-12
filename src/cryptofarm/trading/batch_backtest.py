"""Batch backtest: «ATR Bands» against buy & hold, batch by batch, over the whole local store.

The project's standard comparison against buy & hold (`.claude/docs/batch-backtest.md`). One period
compared against holding is decided by its start date, so the history is cut into **calendar
batches** — 3 and 6 months, anchored on 1 January — and every batch asks the same question: from
its first bar to its last, did the strategy return more than holding the asset?

Rules, all agreed with the user (2026-12-03 / 2026-12-04):

- **a batch holding an open trade is extended until that trade closes**, and the next batch starts
  there (`pnl.batch_estesi`). No trade is dropped or marked to an arbitrary price, and buy & hold is
  measured on exactly the same dates. The two variants share their batches: a batch ends when both
  are flat;
- **indicators are continuous**: they are computed once over the whole store, so a batch starts with
  KAMA and ATR built on the previous batch's candles. Only the very first batch of the store has a
  warm-up, during which no trade opens (`Configurazione.barre_riscaldamento`). A run that starts
  later than the store (`inizio`) uses the candles before it as warm-up;
- **two variants**: `atr`, the strategy alone, and `atr_g`, the same strategy with the bear-market
  gate G — no new long while BTC's daily close is under its 100-day mean, read on the last closed
  daily bar (`exit_conditions.gate_orso`). G blocks entries only; an open trade runs to its target.
  Where the mean does not exist yet the gate is closed. The rows of `atr` also say which of its
  trades G would have blocked and what they returned: whether the gate blocks useful periods;
- **execution «Previous bar's band»** by default: a limit order resting at the bands of the last
  closed bar, the one a bot can place. Maker fee on both legs; a trade still open at the end of the
  data is marked to the last close and charged the taker fee on its exit.

A batch where the strategy stays flat (0%) while holding loses money **is won**: the measure is the
excess `strategy − buy & hold`, and a batch is won when it is above zero.

**The short side** (`Configurazione.verso = "short"`, `.claude/docs/atr-short.md`): every rule
mirrored — short at the upper band, cover at the lower, a stop on a close above `KAMA + k·ATR`, the
down-trend Turtle, entries only while G is **closed**. It is the long rule run on the price reflected
around a constant (`riflessa`), so the trade book is the long code; the money is computed on the real
price (`_equity`, `_netti`, `_al_reale`). Its batch benchmark is the **passive short** of the batch,
`1 − last/first`, in place of buy & hold (`riferimento_%`); buy & hold stays in the tables and charts.

The library has no Streamlit and no network: `esegui` takes candles, `carica_dati` reads the store.
`scripts/atr_batch_backtest.py` is the command line, `trading/batch_view.py` the page.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from cryptofarm import paths
from cryptofarm.trading import trade_book as tb
from cryptofarm.trading.config import ATR_BANDS_BASE
from cryptofarm.trading.exit_conditions import bandiera_turtle, gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.pnl import TAKER_FEE_PERCENT, batch_estesi, drawdown
from cryptofarm.trading.strategies import ATR_BANDS_EXECUTIONS, ATR_BANDS_STOPS

VARIANTI = {"atr": "ATR Bands", "atr_g": "ATR Bands + G"}
VARIANTI_SHORT = {"atr": "ATR Bands short", "atr_g": "ATR Bands short + G closed"}
VERSI = ("long", "short")
RIFERIMENTO = {"long": "buy & hold", "short": "passive short"}


def nomi_varianti(verso: str = "long") -> dict[str, str]:
    return VARIANTI_SHORT if verso == "short" else VARIANTI


DURATE_PREDEFINITE = (3, 6)
WALLET = 100.0
VERSIONE_FORMATO = 1
FILE_META, FILE_BATCH, FILE_TRADE, FILE_SINTESI, FILE_CURVE, FILE_REPORT = (
    "meta.json",
    "batches.csv",
    "trades.csv",
    "summary.csv",
    "curves.parquet",
    "report.md",
)


def cartella_risultati() -> Path:
    """Where runs are saved: `reports/batch_backtest/`, next to the other reports."""
    return paths.PROJECT_ROOT / "reports" / "batch_backtest"


@dataclass(frozen=True)
class Configurazione:
    """Everything a run depends on. Saved with the results, so a run can be reproduced."""

    simbolo: str = "BTCUSDT"
    intervallo: str = "15m"
    inizio: str | None = None  # first day of the run, inclusive; None = first candle of the store
    fine: str | None = None  # last day of the run, inclusive; None = last candle of the store
    durate: tuple[int, ...] = DURATE_PREDEFINITE
    esecuzione: str = "precedente"
    # The baseline frozen by the user on 2026-12-03: KAMA 24 h and ATR 8 h at 15m, chosen by calendar
    # duration and not fitted (`.claude/docs/atr-bands-exits.md` §1).
    kama_window: int = ATR_BANDS_BASE["15m"]["EMA_SHORT"]
    kama_pow1: int = ATR_BANDS_BASE["15m"]["KAMA_POW1"]
    kama_pow2: int = ATR_BANDS_BASE["15m"]["KAMA_POW2"]
    atr_window: int = ATR_BANDS_BASE["15m"]["ATR_WINDOW"]
    atr_multiplier: float = ATR_BANDS_BASE["15m"]["ATR_MULTIPLIER"]
    gate_media: int = 100
    gate_riferimento: str = "BTCUSDT"
    # G as a crossover (`.claude/docs/atr-regimes.md`): the `gate_veloce`-day mean above the
    # `gate_media`-day one, both `gate_tipo`. None = the close against its `gate_media`-day SMA.
    gate_veloce: int | None = None
    gate_tipo: str = "sma"
    # Entries only while the side's Turtle flag is on as well as G (the down-trend one for the short).
    solo_in_turtle: bool = False
    # The defensive stop with its disarm (`strategies._StopDifensivo`), on by default since 2026-12-04
    # (user). `None` is off; its exits fill at the next open and pay the taker fee.
    stop: str | None = "atr"
    stop_atr: float = 6.0
    stop_percent: float = 5.0
    # The Turtle trend hold (`.claude/docs/atr-trend-capture.md`): while the reference's daily close
    # flag (20-day high on, 10-day low off) is on, the upper band does not sell. Applies to both variants.
    # On by default since 2026-12-06 (user): «ATR Bands» is ATR + G + Turtle with the stop.
    turtle: bool = True
    commissione: float | None = None  # per leg, %; None = the execution's own (maker, taker on close)
    controlli: int = 200  # block shifts of the matched-exposure control, per batch
    seme: int = 0
    riscaldamento: int | None = None  # bars; None = three times the longest indicator window
    # "short": the mirror of every rule, entries only while G is closed (`.claude/docs/atr-short.md`).
    verso: str = "long"

    def __post_init__(self) -> None:
        if self.verso not in VERSI:
            raise ValueError(f"verso must be one of {VERSI}, not {self.verso!r}")
        if self.verso == "short" and self.stop == "percentuale":
            # The short is the long rule on the reflected price, and a percentage of the reflection is
            # not a percentage of the price: the % stop would not be the mirror.
            raise ValueError("the short side offers the ATR stop only")
        if self.gate_tipo not in ("sma", "ema"):
            raise ValueError(f"gate_tipo must be 'sma' or 'ema', not {self.gate_tipo!r}")
        if self.gate_veloce is not None and not 0 < self.gate_veloce < self.gate_media:
            raise ValueError("gate_veloce must be shorter than gate_media")
        if self.solo_in_turtle and not self.turtle:
            raise ValueError("solo_in_turtle needs the Turtle on")
        if self.esecuzione not in ATR_BANDS_EXECUTIONS:
            raise ValueError(f"esecuzione must be one of {ATR_BANDS_EXECUTIONS}, not {self.esecuzione!r}")
        if self.stop is not None and self.stop not in ATR_BANDS_STOPS:
            raise ValueError(f"stop must be None or one of {ATR_BANDS_STOPS}, not {self.stop!r}")
        if not self.durate or any(int(m) < 1 or 12 % int(m) for m in self.durate):
            raise ValueError(f"batch lengths must divide 12 months, not {self.durate!r}")
        object.__setattr__(self, "durate", tuple(int(m) for m in self.durate))

    @property
    def barre_riscaldamento(self) -> int:
        """KAMA needs its own window to settle and the band is blank for `atr_window` bars: three of
        the longest, as `scripts.atr_exit_lab` uses."""
        return int(self.riscaldamento) if self.riscaldamento is not None else 3 * max(self.kama_window, self.atr_window)

    @property
    def argomenti(self) -> dict:
        return dict(
            kama_window=self.kama_window,
            kama_pow1=self.kama_pow1,
            kama_pow2=self.kama_pow2,
            atr_window=self.atr_window,
            atr_multiplier=self.atr_multiplier,
        )

    @property
    def commissioni(self) -> tuple[float, float, float]:
        """Fee in %, per leg: entry, exit at the target, taker exit (a stop, or a trade open at the end)."""
        if self.commissione is not None:
            return float(self.commissione), float(self.commissione), float(self.commissione)
        base = tb.COMMISSIONE_ESECUZIONE[self.esecuzione]
        return base, base, max(base, TAKER_FEE_PERCENT)

    def come_dict(self) -> dict:
        d = asdict(self)
        d["durate"] = list(self.durate)
        return d

    @classmethod
    def da_dict(cls, d: dict) -> Configurazione:
        noti = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        noti.setdefault("stop", None)  # a run saved before the stop existed ran without it
        noti.setdefault("turtle", False)  # and one saved before the Turtle hold ran without that
        if "durate" in noti:
            noti["durate"] = tuple(noti["durate"])
        return cls(**noti)


@dataclass
class Risultato:
    """A run: its configuration, what it ran on, and five tables.

    - `batch`: one row per (batch length, variant, batch) — the heatmaps and the equity charts;
    - `sintesi`: one row per (batch length, variant) — the comparison of 3 against 6 months;
    - `trade`: every trade of both variants, with the batch it belongs to for each length;
    - `curve`: per bar, the candle, KAMA, the bands, the stop level, both equity curves, the gate, the
      Turtle flag and the positions — the charts.
    """

    configurazione: Configurazione
    meta: dict
    batch: pd.DataFrame
    sintesi: pd.DataFrame
    trade: pd.DataFrame
    curve: pd.DataFrame
    cartella: Path | None = field(default=None)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def carica_dati(cfg: Configurazione, store_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The asset's candles and the gate's daily reference from the local store (`data/klines.py`).

    The whole history is read, whatever `inizio` says: the candles before it are the warm-up.
    """
    from cryptofarm.data.klines import load_klines

    cartella = Path(store_dir) if store_dir is not None else paths.MARKET_DATA_DIR
    candele = load_klines(cfg.simbolo, cfg.intervallo, store_dir=cartella)
    giornaliere = load_klines(cfg.gate_riferimento, "1d", store_dir=cartella)
    return candele, giornaliere


def copertura_store(simbolo: str, store_dir: Path | None = None) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """First and last candle of a symbol in the store, or None when it is not there."""
    from cryptofarm.data.klines import store_path

    percorso = store_path(simbolo, Path(store_dir) if store_dir is not None else paths.MARKET_DATA_DIR)
    if not percorso.exists():
        return None
    indice = pd.read_parquet(percorso, columns=["Close"]).index
    return (indice[0], indice[-1]) if len(indice) else None


def simboli_nello_store(store_dir: Path | None = None) -> list[str]:
    from cryptofarm.data.klines import BASE_INTERVAL

    cartella = Path(store_dir) if store_dir is not None else paths.MARKET_DATA_DIR
    return sorted(p.stem.rsplit("-", 1)[0] for p in cartella.glob(f"*-{BASE_INTERVAL}.parquet"))


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------


def primo_giorno_del_gate(giornaliere: pd.DataFrame | None, media: int) -> pd.Timestamp | None:
    """When the gate's mean first exists and its daily bar has closed: the earliest G can decide."""
    if giornaliere is None or giornaliere.empty:
        return None
    sma = giornaliere["Close"].rolling(media).mean()
    primo = sma.first_valid_index()
    return None if primo is None else pd.Timestamp(primo) + pd.Timedelta(days=1)


def _taglia(frame: pd.DataFrame, cfg: Configurazione, gate_da: pd.Timestamp | None) -> pd.DataFrame:
    """The run's bars, with indicators already built on the whole history.

    The run starts at the first bar on which **every** indicator either variant reads exists — KAMA,
    ATR and the bands after the warm-up counted from the store's first candle, and the gate's daily
    mean — and not before `inizio`. Both variants therefore start trading on the same bar. The
    candles before it are warm-up and belong to no batch; the frame keeps the one bar before it, so
    the first batch is measured from the close at the instant the run starts.
    """
    colonne = ["KAMA", "ATR", "Lower_Band", "Upper_Band"]
    validi = np.flatnonzero(np.isfinite(frame[colonne].to_numpy(dtype=float)).all(axis=1))
    primo = max(int(validi[0]) if len(validi) else len(frame), cfg.barre_riscaldamento)
    if gate_da is not None:
        passo = frame.index[1] - frame.index[0] if len(frame) > 1 else pd.Timedelta(0)
        primo = max(primo, int((frame.index + passo).searchsorted(gate_da)))
    if cfg.inizio is not None:
        primo = max(primo, int(frame.index.searchsorted(pd.Timestamp(cfg.inizio))))
    if cfg.fine is not None:
        frame = frame[frame.index < pd.Timestamp(cfg.fine) + pd.Timedelta(days=1)]
    return frame.iloc[max(primo - 1, 0) :]


def descrivi_stop(cfg: Configurazione) -> str:
    if cfg.stop is None:
        return "off"
    if cfg.verso == "short":
        return (
            f"a close above KAMA + {cfg.stop_atr:g}·ATR, covered at the next open, shorts disarmed until a low "
            "reaches KAMA"
        )
    livello = f"KAMA − {cfg.stop_atr:g}·ATR" if cfg.stop == "atr" else f"entry − {cfg.stop_percent:g}%"
    return f"a close under {livello}, sold at the next open, entries disarmed until a high reaches KAMA"


def descrivi_gate(cfg: Configurazione) -> str:
    """What G reads, in words: the close against its mean, or a crossover of two means."""
    if cfg.gate_veloce is None:
        testo = f"{cfg.gate_riferimento} daily close above its {cfg.gate_media}-day mean"
    else:
        tipo = cfg.gate_tipo.upper()
        testo = f"{cfg.gate_riferimento} daily {tipo} {cfg.gate_veloce} above its {tipo} {cfg.gate_media}"
    return testo + (", and the side's Turtle on" if cfg.solo_in_turtle else "")


def descrivi_turtle(cfg: Configurazione) -> str:
    if not cfg.turtle:
        return "off"
    if cfg.verso == "short":
        return (
            f"no cover at the lower band while {cfg.gate_riferimento}'s daily down-trend flag "
            "(20-day low on / 10-day high off) is on"
        )
    return (
        f"no sale at the upper band while {cfg.gate_riferimento}'s daily Turtle flag "
        "(20-day high / 10-day low) is on"
    )


def _equity(
    chiusure: np.ndarray, trades: pd.DataFrame, commissioni: tuple[float, float, float], corto: bool = False
) -> np.ndarray:
    """Account value at every bar's close, from WALLET, all in on every trade.

    On the entry bar the position is marked at that bar's close; on the exit bar the account is cash.
    A trade still open at the end is marked to the last close and pays the exit fee of an open trade.

    A short sells the whole account `C` at the entry `E`: marked at a close `c` it is worth
    `C · (2 − f_in − c/E)`, and covered at `X` it leaves `C · (2 − f_in − X/E · (1 + f_out))`. An
    account cannot go below zero: there it is gone, and nothing is traded after.
    """
    f_in, f_out, f_aperta = (c / 100.0 for c in commissioni)
    n = len(chiusure)
    equity = np.empty(n, dtype=float)
    contante, cursore = WALLET, 0
    for riga in trades.itertuples(index=False):
        b, x = int(riga.barra_entrata), int(riga.barra_uscita)
        equity[cursore:b] = contante
        entrata, uscita_prezzo = float(riga.prezzo_entrata), float(riga.prezzo_uscita)
        uscita = f_aperta if riga.motivo_uscita in ("aperta_alla_fine", "stop") else f_out
        if corto:
            equity[b:x] = np.maximum(contante * (2 - f_in - chiusure[b:x] / entrata), 0.0)
            contante = max(contante * (2 - f_in - uscita_prezzo / entrata * (1 + uscita)), 0.0)
        else:
            quantita = contante * (1 - f_in) / entrata
            equity[b:x] = quantita * chiusure[b:x]
            contante = quantita * uscita_prezzo * (1 - uscita)
        equity[x] = contante
        cursore = x + 1
    equity[cursore:] = contante
    return equity


def _posizione(n: int, trades: pd.DataFrame) -> np.ndarray:
    """1 on the bars whose log return the position earns: from the bar after entry to the exit bar."""
    pos = np.zeros(n, dtype=float)
    for b, x in zip(trades["barra_entrata"].to_numpy(), trades["barra_uscita"].to_numpy()):
        pos[int(b) + 1 : int(x) + 1] = 1.0
    return pos


def percentile_quando(chiusure: np.ndarray, posizione: np.ndarray, controlli: int, seme: int) -> float:
    """Percentile of the gross log return of these holds against the same holds shifted in block.

    Exposure, trade count and durations are preserved; only the *when* is random. NaN when there is
    nothing to shift (no position, or fewer than ten bars).

    Bar 0 is the start price: a hold there earns a return from before the window. A batch that
    starts on the exit bar of the previous batch's trade carries that 1, which scored zero here and
    a real return once shifted, so it is dropped.
    """
    posizione = np.asarray(posizione, dtype=float).copy()
    if len(posizione):
        posizione[0] = 0.0
    if len(chiusure) < 10 or posizione.sum() == 0 or controlli <= 0:
        return float("nan")
    rendimenti = np.r_[0.0, np.diff(np.log(chiusure))]
    vero = float((posizione * rendimenti).sum())
    rng = np.random.default_rng(seme)
    spostati = np.array(
        [(np.roll(posizione, int(k)) * rendimenti).sum() for k in rng.integers(1, len(chiusure), controlli)]
    )
    return float((spostati < vero).mean() * 100)


def _netti(trades: pd.DataFrame, commissioni: tuple[float, float, float], corto: bool = False) -> np.ndarray:
    """Net % of each trade, fees in: the same number `_equity` compounds."""
    f_in, f_out, f_aperta = (c / 100.0 for c in commissioni)
    uscita = np.where(np.isin(trades["motivo_uscita"].to_numpy(), ("aperta_alla_fine", "stop")), f_aperta, f_out)
    rapporto = trades["prezzo_uscita"].to_numpy(dtype=float) / trades["prezzo_entrata"].to_numpy(dtype=float)
    if corto:
        return (1 - f_in - rapporto * (1 + uscita)) * 100
    return (rapporto * (1 - f_in) * (1 - uscita) - 1) * 100


def riflessa(candele: pd.DataFrame, specchio: float) -> pd.DataFrame:
    """The candles reflected around `specchio / 2`: `P' = specchio − P`, high and low swapped.

    The long rule on these is the short rule on the real price: KAMA reflects (its recursion is an
    affine average), the ATR does not change (true ranges are differences), so the reflected lower
    band is the real upper band, and a low of `P'` reaching it is a high of `P` reaching the real one.
    With `specchio` twice the highest high the reflected price stays above zero.
    """
    r = candele.copy()
    r["Open"], r["Close"] = specchio - candele["Open"], specchio - candele["Close"]
    r["High"], r["Low"] = specchio - candele["Low"], specchio - candele["High"]
    return r


def _al_reale(t: pd.DataFrame, specchio: float) -> pd.DataFrame:
    """A trade book built on the reflected price, read back on the real one, as shorts."""
    t = t.copy()
    e_r = t["prezzo_entrata"].to_numpy(dtype=float)
    entrata = specchio - e_r
    uscita = specchio - t["prezzo_uscita"].to_numpy(dtype=float)
    # The reflected lowest low is the real highest high: the short's adverse excursion, and vice versa.
    peggiore = specchio - e_r * (1 + t["mae_%"].to_numpy(dtype=float) / 100)
    migliore = specchio - e_r * (1 + t["mfe_%"].to_numpy(dtype=float) / 100)
    atr0 = t["atr0"].to_numpy(dtype=float)
    t["prezzo_entrata"], t["prezzo_uscita"] = entrata, uscita
    t["lordo_%"] = (1 - uscita / entrata) * 100
    t["mae_%"] = (1 - peggiore / entrata) * 100
    t["mfe_%"] = (1 - migliore / entrata) * 100
    with np.errstate(divide="ignore", invalid="ignore"):
        t["mae_atr0"] = np.where(atr0 > 0, t["mae_%"] / 100 * entrata / atr0, np.nan)
        t["mfe_atr0"] = np.where(atr0 > 0, t["mfe_%"] / 100 * entrata / atr0, np.nan)
    t["kama0"] = specchio - t["kama0"]
    t["inferiore0"], t["superiore0"] = specchio - t["superiore0"], specchio - t["inferiore0"]
    return t


def _riferimento(prezzi: np.ndarray, corto: bool) -> np.ndarray:
    """The batch benchmark as a curve from 1: holding the asset, or shorting it passively (at zero
    once the price has doubled)."""
    rapporto = prezzi / prezzi[0]
    return np.maximum(2 - rapporto, 0.0) if corto else rapporto


def _composto(netti_pct: np.ndarray) -> float:
    return float((np.prod(1 + np.asarray(netti_pct, dtype=float) / 100) - 1) * 100) if len(netti_pct) else 0.0


def esegui(
    cfg: Configurazione,
    candele: pd.DataFrame,
    giornaliere: pd.DataFrame | None,
    libro: Callable[[pd.DataFrame, tb.Segnali, np.ndarray | None], pd.DataFrame] | None = None,
) -> Risultato:
    """The whole batch backtest of one configuration on the given candles.

    `libro(frame, seg, regime)` replaces the trade book of each variant (`regime` is G for `atr_g`,
    None for `atr`) with any rule a lab wants measured on the same batches: it returns rows with
    `barra_entrata`, `barra_uscita`, `prezzo_entrata`, `prezzo_uscita` and `motivo_uscita`, and the
    fees, batches and controls are this module's. A "stop" exit pays the taker fee.
    """
    if candele is None or candele.empty:
        raise ValueError(f"no candles for {cfg.simbolo} {cfg.intervallo}")
    corto = cfg.verso == "short"
    # The short is the long rule on the reflected price (`riflessa`); the money reads the real one.
    specchio = 2 * float(candele["High"].max()) if corto else None
    completo = add_technical_indicator(
        riflessa(candele, specchio) if corto else candele,
        con_psar=False,
        ema_window=cfg.kama_window,
        atr_window=cfg.atr_window,
        atr_multiplier=cfg.atr_multiplier,
        kama_pow1=cfg.kama_pow1,
        kama_pow2=cfg.kama_pow2,
    )
    gate_disponibile = giornaliere is not None and not giornaliere.empty
    gate_da = primo_giorno_del_gate(giornaliere, cfg.gate_media)
    frame = _taglia(completo, cfg, gate_da)
    n = len(frame)
    if n < 3:
        raise ValueError("not enough candles in the chosen period once the indicators' warm-up is taken out")
    primo = 1
    indice = frame.index
    reale = candele.loc[indice]
    chiusure = reale["Close"].to_numpy(dtype=float)
    gate = (
        gate_orso(indice, giornaliere, media=cfg.gate_media, veloce=cfg.gate_veloce, tipo=cfg.gate_tipo)
        if gate_disponibile
        else np.zeros(n, dtype=bool)
    )
    # The variant's entry filter: G open for the long, G closed for the short. Without the daily
    # reference neither can decide, and neither trades.
    filtro = (~gate if corto else gate) if gate_disponibile else np.zeros(n, dtype=bool)
    tieni = None
    if cfg.turtle and gate_disponibile:
        # The down-trend flag is the Turtle on the reflected daily close: its 20-day high is the
        # real 20-day low, its 10-day low the real 10-day high.
        riferimento = riflessa(giornaliere, 2 * float(giornaliere["High"].max())) if corto else giornaliere
        tieni = bandiera_turtle(indice, riferimento)
        if cfg.solo_in_turtle:
            filtro = filtro & tieni

    seg = tb.segnali(frame, esecuzione=cfg.esecuzione, **cfg.argomenti)
    ammessa = seg.entrata.copy()
    ammessa[:primo] = False
    seg = tb.Segnali(seg.esecuzione, ammessa, seg.prezzo_entrata, seg.uscita, seg.prezzo_uscita, seg.prossima_uscita)

    commissioni = cfg.commissioni
    libri, curve, posizioni = {}, {}, {}
    for variante in VARIANTI:
        regime = filtro if variante == "atr_g" else None
        if libro is not None:
            t = libro(frame, seg, regime).reset_index(drop=True)
        else:
            t = tb.costruisci(
                frame,
                seg=seg,
                regime=regime,
                esecuzione=cfg.esecuzione,
                stop=cfg.stop,
                stop_atr=cfg.stop_atr,
                stop_percent=cfg.stop_percent,
                tieni=tieni,
                **cfg.argomenti,
            ).trades
        if corto:
            t = _al_reale(t, specchio)
        t["netto_%"] = _netti(t, commissioni, corto)
        # Whether the variant's filter admitted the entry: G open for the long, G closed for the short.
        t["gate_all_entrata"] = filtro[t["barra_entrata"].to_numpy(dtype=np.int64)] if len(t) else []
        libri[variante] = t
        curve[variante] = _equity(chiusure, t, commissioni, corto)
        posizioni[variante] = _posizione(n, t)

    coppie = {
        v: [
            (int(b), -1 if m == "aperta_alla_fine" else int(x))
            for b, x, m in zip(t["barra_entrata"], t["barra_uscita"], t["motivo_uscita"])
        ]
        for v, t in libri.items()
    }

    righe_batch = []
    for mesi in cfg.durate:
        finestre = batch_estesi(indice, mesi, [coppie["atr"], coppie["atr_g"]], inizio=0)
        etichette = np.empty(n, dtype=object)
        for numero, f in enumerate(finestre, start=1):
            s, e = f["inizio"], f["fine"]
            etichette[s + 1 : e + 1] = f["etichetta"]
            for variante, t in libri.items():
                righe_batch.append(
                    _riga_batch(
                        cfg,
                        mesi,
                        numero,
                        f,
                        variante,
                        t,
                        libri["atr"],
                        curve[variante],
                        posizioni[variante],
                        chiusure,
                        filtro,
                        indice,
                    )
                )
        if len(finestre):
            etichette[0] = finestre[0]["etichetta"]
        for t in libri.values():
            t[f"batch_{mesi}m"] = etichette[t["barra_entrata"].to_numpy(dtype=np.int64)] if len(t) else []

    batch = pd.DataFrame(righe_batch)
    pieni = [t.assign(variante=v) for v, t in libri.items() if len(t)]
    trade = pd.concat(pieni, ignore_index=True) if pieni else libri["atr"].assign(variante=pd.Series(dtype=str))
    if len(trade):
        trade = trade[["variante"] + [c for c in trade.columns if c != "variante"]]
    # The single-batch chart draws candles, bands, the stop level and the Turtle hold from these, all
    # on the real price: the short's stop sits above KAMA.
    atr = frame["ATR"].to_numpy(dtype=float)
    kama = frame["KAMA"].to_numpy(dtype=float)
    banda_su, banda_giu = frame["Upper_Band"].to_numpy(dtype=float), frame["Lower_Band"].to_numpy(dtype=float)
    if corto:
        kama, banda_su, banda_giu = specchio - kama, specchio - banda_giu, specchio - banda_su
    livello_stop = kama + (1 if corto else -1) * cfg.stop_atr * atr if cfg.stop == "atr" else np.nan
    tabella_curve = pd.DataFrame(
        {
            "open": reale["Open"].to_numpy(dtype=float),
            "high": reale["High"].to_numpy(dtype=float),
            "low": reale["Low"].to_numpy(dtype=float),
            "close": chiusure,
            "kama": kama,
            "banda_su": banda_su,
            "banda_giu": banda_giu,
            "stop": livello_stop,
            "equity_atr": curve["atr"],
            "equity_atr_g": curve["atr_g"],
            "gate": gate,
            "turtle": tieni if tieni is not None else np.zeros(n, dtype=bool),
            "pos_atr": posizioni["atr"].astype(np.int8),
            "pos_atr_g": posizioni["atr_g"].astype(np.int8),
        },
        index=indice,
    )
    sintesi = _sintesi(cfg, batch, libri, curve, posizioni, chiusure, indice)
    meta = {
        "versione_formato": VERSIONE_FORMATO,
        "creato": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _commit(),
        "dati_da": str(candele.index[0]),
        "dati_a": str(candele.index[-1]),
        "run_da": str(indice[0]),
        "run_a": str(indice[-1]),
        "barre": n,
        "verso": cfg.verso,
        "specchio": specchio,
        "primo_trade_possibile": str(indice[primo]),
        "gate_disponibile": bool(gate_disponibile),
        "gate_primo_aperto": str(indice[int(np.argmax(gate))]) if gate.any() else None,
        "commissioni_percento": {
            "entrata": commissioni[0],
            "uscita": commissioni[1],
            "aperta_alla_fine": commissioni[2],
        },
    }
    return Risultato(cfg, meta, batch, sintesi, trade, tabella_curve)


def _riga_batch(
    cfg: Configurazione,
    mesi: int,
    numero: int,
    f: dict,
    variante: str,
    t: pd.DataFrame,
    base: pd.DataFrame,
    equity: np.ndarray,
    posizione: np.ndarray,
    chiusure: np.ndarray,
    gate: np.ndarray,
    indice: pd.DatetimeIndex,
) -> dict:
    s, e = f["inizio"], f["fine"]
    tratto = equity[s : e + 1]
    prezzi = chiusure[s : e + 1]
    entrate = t["barra_entrata"].to_numpy(dtype=np.int64)
    dentro = t[(entrate > s) & (entrate <= e)]
    netti = dentro["netto_%"].to_numpy(dtype=float)
    vinti, persi = netti[netti > 0].sum(), -netti[netti < 0].sum()
    strategia = (tratto[-1] / tratto[0] - 1) * 100
    buy_hold = (prezzi[-1] / prezzi[0] - 1) * 100
    corto = cfg.verso == "short"
    curva_rif = _riferimento(prezzi, corto)
    riferimento = (curva_rif[-1] - 1) * 100
    riga = {
        "durata_mesi": mesi,
        "variante": variante,
        "numero": numero,
        "etichetta": f["etichetta"],
        "anno": f["anno"],
        "periodo": f["periodo"],
        "inizio": indice[s],
        "fine": indice[e],
        "fine_nominale": indice[f["fine_nominale"]],
        "esteso": f["esteso"],
        "giorni": (indice[e] - indice[s]).total_seconds() / 86400,
        "barre": e - s,
        "strategia_%": strategia,
        "buy_hold_%": buy_hold,
        "riferimento_%": riferimento,
        "eccesso_pt": strategia - riferimento,
        "vinto": bool(strategia - riferimento > 0),
        "dd_strategia_%": drawdown(tratto),
        "dd_buy_hold_%": drawdown(prezzi),
        "dd_riferimento_%": drawdown(curva_rif),
        "n_trade": len(dentro),
        "win_rate_%": float((netti > 0).mean() * 100) if len(netti) else float("nan"),
        "profit_factor": float(vinti / persi) if persi > 0 else (float("inf") if vinti > 0 else float("nan")),
        "netto_medio_%": float(netti.mean()) if len(netti) else float("nan"),
        "esposizione_%": float(posizione[s + 1 : e + 1].mean() * 100),
        "gate_aperto_%": float(gate[s + 1 : e + 1].mean() * 100),
        # The short earns the inverted price's log return: the control shifts its holds on that.
        "percentile_quando": percentile_quando(
            1 / prezzi if corto else prezzi, posizione[s : e + 1], cfg.controlli, cfg.seme + numero
        ),
        "aperto_alla_fine": bool((dentro["motivo_uscita"] == "aperta_alla_fine").any()),
    }
    # What G blocks: the strategy's own trades whose entry fell while the gate was closed. On the
    # `atr` rows only — they are the trades the `atr_g` variant does not have (or not at that bar).
    if variante == "atr":
        bloccati = dentro[~dentro["gate_all_entrata"].astype(bool)]
        netti_b = bloccati["netto_%"].to_numpy(dtype=float)
        riga["bloccati_da_g"] = len(bloccati)
        riga["bloccati_vincenti"] = int((netti_b > 0).sum())
        riga["bloccati_netto_%"] = _composto(netti_b)
    else:
        riga["bloccati_da_g"] = riga["bloccati_vincenti"] = 0
        riga["bloccati_netto_%"] = float("nan")
    return riga


def _sintesi(
    cfg: Configurazione,
    batch: pd.DataFrame,
    libri: dict[str, pd.DataFrame],
    curve: dict[str, np.ndarray],
    posizioni: dict[str, np.ndarray],
    chiusure: np.ndarray,
    indice: pd.DatetimeIndex,
) -> pd.DataFrame:
    """One row per (batch length, variant): the readings that do not depend on the start date.

    Rising and falling batches are the market's (buy & hold's sign) for both sides; captures, excess and
    the lower-drawdown share are against the side's benchmark, buy & hold or the passive short.
    """
    corto = cfg.verso == "short"
    rendimento = 1 / chiusure if corto else chiusure  # what a hold of this side earns, as a price
    righe = []
    for (mesi, variante), b in batch.groupby(["durata_mesi", "variante"], sort=True):
        su, giu = b[b["buy_hold_%"] > 0], b[b["buy_hold_%"] <= 0]

        def _cattura(parte: pd.DataFrame) -> float:
            media = parte["riferimento_%"].mean()
            return float(parte["strategia_%"].mean() / media) if len(parte) and media else float("nan")

        t = libri[variante]
        netti = t["netto_%"].to_numpy(dtype=float)
        lordi = t["lordo_%"].to_numpy(dtype=float) if "lordo_%" in t else np.array([])
        wr_batch = b["win_rate_%"].dropna()  # a batch without trades has no win rate
        riga = {
            "durata_mesi": int(mesi),
            "variante": variante,
            "batch": len(b),
            "vinti_%": float(b["vinto"].mean() * 100),
            "batch_rialzo": len(su),
            "vinti_in_rialzo_%": float(su["vinto"].mean() * 100) if len(su) else float("nan"),
            "batch_ribasso": len(giu),
            "vinti_in_ribasso_%": float(giu["vinto"].mean() * 100) if len(giu) else float("nan"),
            "eccesso_mediano_pt": float(b["eccesso_pt"].median()),
            "eccesso_medio_pt": float(b["eccesso_pt"].mean()),
            "cattura_rialzi": _cattura(su),
            "cattura_ribassi": _cattura(giu),
            "dd_inferiore_%": float((b["dd_strategia_%"] < b["dd_riferimento_%"]).mean() * 100),
            "strategia_composta_%": float((np.prod(1 + b["strategia_%"] / 100) - 1) * 100),
            "buy_hold_composto_%": float((np.prod(1 + b["buy_hold_%"] / 100) - 1) * 100),
            "riferimento_composto_%": float((np.prod(1 + b["riferimento_%"] / 100) - 1) * 100),
            "dd_max_%": drawdown(curve[variante]),
            "dd_buy_hold_%": drawdown(chiusure),
            "dd_riferimento_%": drawdown(_riferimento_concatenato(chiusure, indice, b, corto)),
            "n_trade": len(t),
            "win_rate_%": float((netti > 0).mean() * 100) if len(netti) else float("nan"),
            "win_rate_batch_min_%": float(wr_batch.min()) if len(wr_batch) else float("nan"),
            "win_rate_batch_max_%": float(wr_batch.max()) if len(wr_batch) else float("nan"),
            "lordo_medio_%": float(lordi.mean()) if len(lordi) else float("nan"),
            "lordo_mediano_%": float(np.median(lordi)) if len(lordi) else float("nan"),
            "netto_medio_%": float(netti.mean()) if len(netti) else float("nan"),
            "esposizione_%": float(posizioni[variante].mean() * 100),
            "percentile_quando": percentile_quando(rendimento, posizioni[variante], cfg.controlli, cfg.seme),
            "batch_estesi": int(b["esteso"].sum()),
            "giorni_mediani": float(b["giorni"].median()),
        }
        if variante == "atr":
            riga["bloccati_da_g"] = int(b["bloccati_da_g"].sum())
            riga["bloccati_vincenti"] = int(b["bloccati_vincenti"].sum())
            bloccati = t[~t["gate_all_entrata"].astype(bool)]["netto_%"].to_numpy(dtype=float)
            riga["bloccati_netto_%"] = _composto(bloccati)
        else:
            base = batch[(batch["durata_mesi"] == mesi) & (batch["variante"] == "atr")]
            riga["g_meglio_di_atr_%"] = float(
                (b["strategia_%"].to_numpy() > base["strategia_%"].to_numpy()).mean() * 100
            )
        righe.append(riga)
    return pd.DataFrame(righe)


def _riferimento_concatenato(
    chiusure: np.ndarray, indice: pd.DatetimeIndex, batch: pd.DataFrame, corto: bool
) -> np.ndarray:
    """The benchmark over the run with each batch restarted from where the last one ended: for the
    long it is the close itself; the passive short is reopened at every batch's first close."""
    if not corto:
        return chiusure
    curva = np.ones(len(chiusure))
    livello = 1.0
    for s, e in zip(
        indice.get_indexer(pd.DatetimeIndex(batch["inizio"])), indice.get_indexer(pd.DatetimeIndex(batch["fine"]))
    ):
        curva[s : e + 1] = livello * _riferimento(chiusure[s : e + 1], True)
        livello = curva[e]
    return curva


def _commit() -> str | None:
    try:
        uscita = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=paths.PROJECT_ROOT, capture_output=True, text=True, timeout=5
        )
        return uscita.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------------------------
# Saving and reading back
# ---------------------------------------------------------------------------------------------


def nome_run(cfg: Configurazione, meta: dict) -> str:
    da = pd.Timestamp(meta["run_da"]).strftime("%Y%m%d")
    a = pd.Timestamp(meta["run_a"]).strftime("%Y%m%d")
    adesso = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    lato = "_short" if cfg.verso == "short" else ""
    return f"{cfg.simbolo}_{cfg.intervallo}{lato}_{cfg.esecuzione}_{da}-{a}_{adesso}"


def salva(ris: Risultato, cartella: Path | None = None) -> Path:
    """Write a run to its own folder: meta, the four tables and a Markdown report. Returns the folder.

    CSV for the tables a person reads (batches, summary, trades), parquet for the per-bar curves,
    which run to hundreds of thousands of rows.
    """
    cartella = Path(cartella) if cartella is not None else cartella_risultati() / nome_run(ris.configurazione, ris.meta)
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / FILE_META).write_text(
        json.dumps({"configurazione": ris.configurazione.come_dict(), "meta": ris.meta}, indent=2, default=str)
    )
    ris.batch.to_csv(cartella / FILE_BATCH, index=False)
    ris.sintesi.to_csv(cartella / FILE_SINTESI, index=False)
    ris.trade.to_csv(cartella / FILE_TRADE, index=False)
    ris.curve.to_parquet(cartella / FILE_CURVE)
    (cartella / FILE_REPORT).write_text(rapporto(ris))
    ris.cartella = cartella
    return cartella


def carica(cartella: Path) -> Risultato:
    """Read a saved run back, with the same types `esegui` returns."""
    cartella = Path(cartella)
    letto = json.loads((cartella / FILE_META).read_text())
    cfg = Configurazione.da_dict(letto["configurazione"])
    date = ["inizio", "fine", "fine_nominale"]
    batch = pd.read_csv(cartella / FILE_BATCH, parse_dates=date)
    trade = pd.read_csv(cartella / FILE_TRADE, parse_dates=["tempo_entrata", "tempo_uscita"])
    sintesi = pd.read_csv(cartella / FILE_SINTESI)
    curve = pd.read_parquet(cartella / FILE_CURVE)
    # A run saved before the short side existed is a long run, and its benchmark was buy & hold.
    for tabella, rif, bh in (
        (batch, "riferimento_%", "buy_hold_%"),
        (batch, "dd_riferimento_%", "dd_buy_hold_%"),
        (sintesi, "riferimento_composto_%", "buy_hold_composto_%"),
        (sintesi, "dd_riferimento_%", "dd_buy_hold_%"),
    ):
        if rif not in tabella and bh in tabella:
            tabella[rif] = tabella[bh]
    return Risultato(cfg, letto["meta"], batch, sintesi, trade, curve, cartella=cartella)


def elenca_run(base: Path | None = None) -> list[Path]:
    """Saved runs, newest first."""
    base = Path(base) if base is not None else cartella_risultati()
    if not base.exists():
        return []
    return sorted(
        (p for p in base.iterdir() if (p / FILE_META).exists()), key=lambda p: p.stat().st_mtime, reverse=True
    )


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------


COLONNE_SINTESI = {
    "batch": "batches",
    "vinti_%": "won %",
    "vinti_in_rialzo_%": "won in up %",
    "vinti_in_ribasso_%": "won in down %",
    "eccesso_mediano_pt": "median excess pt",
    "cattura_rialzi": "up capture",
    "cattura_ribassi": "down capture",
    "dd_inferiore_%": "lower DD %",
    "strategia_composta_%": "strategy %",
    "buy_hold_composto_%": "buy & hold %",
    "riferimento_composto_%": "benchmark %",
    "dd_max_%": "max DD %",
    "n_trade": "trades",
    "win_rate_%": "trade win rate %",
    "win_rate_batch_min_%": "worst batch win rate %",
    "win_rate_batch_max_%": "best batch win rate %",
    "lordo_medio_%": "mean gross per trade %",
    "lordo_mediano_%": "median gross per trade %",
    "esposizione_%": "exposure %",
    "percentile_quando": "when pctl",
    "batch_estesi": "extended",
}


def tabella_sintesi(sintesi: pd.DataFrame, verso: str = "long") -> pd.DataFrame:
    """The summary with readable column names, one row per (length, variant). The benchmark is buy &
    hold for the long and the passive short for the short."""
    t = sintesi.copy()
    nomi = nomi_varianti(verso)
    t.insert(0, "run", [f"{m} months · {nomi[v]}" for m, v in zip(t["durata_mesi"], t["variante"])])
    # `reindex`: a run saved before a column existed reads back without it, and shows it empty.
    return t.reindex(columns=["run", *COLONNE_SINTESI]).rename(columns=COLONNE_SINTESI)


def markdown(tabella: pd.DataFrame, decimali: int = 2) -> str:
    """A DataFrame as a Markdown table, without the optional `tabulate` dependency."""

    def _cella(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:,.{decimali}f}"
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d %H:%M")
        return str(v)

    intestazione = "| " + " | ".join(str(c) for c in tabella.columns) + " |"
    separatore = "|" + "|".join("---" for _ in tabella.columns) + "|"
    corpo = ["| " + " | ".join(_cella(v) for v in riga) + " |" for riga in tabella.itertuples(index=False)]
    return "\n".join([intestazione, separatore, *corpo])


def rapporto(ris: Risultato) -> str:
    """A Markdown report of the run: what it ran on, the summary, G, and every batch."""
    cfg, meta = ris.configurazione, ris.meta
    nomi, rif = nomi_varianti(cfg.verso), RIFERIMENTO[cfg.verso]
    lato = (
        "«ATR Bands» short, every rule mirrored: short at the upper band, cover at the lower, entries only "
        "while G is closed (`.claude/docs/atr-short.md`)"
        if cfg.verso == "short"
        else "«ATR Bands»"
    )
    righe = [
        f"# Batch backtest — {cfg.simbolo} {cfg.intervallo}" + (" — short" if cfg.verso == "short" else ""),
        "",
        f"Run {meta['run_da']} → {meta['run_a']} ({meta['barre']:,} bars), created {meta['creato']}"
        + (f", commit `{meta['commit']}`" if meta.get("commit") else "")
        + ".",
        "",
        f"- strategy: {lato}, execution `{cfg.esecuzione}`, KAMA {cfg.kama_window} "
        f"({cfg.kama_pow1}/{cfg.kama_pow2}), ATR {cfg.atr_window} × {cfg.atr_multiplier}",
        f"- defensive stop: {descrivi_stop(cfg)}",
        f"- Turtle trend hold: {descrivi_turtle(cfg)}",
        "- fees per leg: {entrata}% entry, {uscita}% exit at the target, {aperta_alla_fine}% on a stop or a trade "
        "still open at the end".format(**meta["commissioni_percento"]),
        f"- first bar a trade may open on: {meta['primo_trade_possibile']}",
        f"- gate G: {descrivi_gate(cfg)}"
        + ("" if meta["gate_disponibile"] else " — **daily reference not in the store: G never opens**"),
        f"- a batch holding an open trade is extended until it closes; won = strategy − {rif} > 0",
        "",
        "## Summary",
        "",
        markdown(tabella_sintesi(ris.sintesi, cfg.verso)),
        "",
        "## What G blocks",
        "",
    ]
    for _, r in ris.sintesi[ris.sintesi["variante"] == "atr"].iterrows():
        righe.append(
            f"- {int(r['durata_mesi'])} months: {int(r['bloccati_da_g'])} trades of «{nomi['atr']}» opened while G "
            f"was {'open' if cfg.verso == 'short' else 'closed'}, {int(r['bloccati_vincenti'])} of them winners, "
            "compounded net "
            f"**{r['bloccati_netto_%']:.2f}%**"
        )
    righe.append("")
    for mesi in cfg.durate:
        parte = ris.batch[ris.batch["durata_mesi"] == mesi]
        if parte.empty:
            continue
        righe += [f"## Batches of {mesi} months", "", markdown(tabella_batch(parte, cfg.verso)), ""]
    return "\n".join(righe)


def tabella_batch(batch: pd.DataFrame, verso: str = "long") -> pd.DataFrame:
    """One row per batch of one length, both variants side by side, readable column names. Excess is
    over the side's benchmark: buy & hold for the long, the passive short for the short."""
    base = batch[batch["variante"] == "atr"].set_index("numero")
    gate = batch[batch["variante"] == "atr_g"].set_index("numero")
    corto = verso == "short"
    a, g = ("short", "short+G closed") if corto else ("ATR", "ATR+G")
    colonne = {
        "batch": base["etichetta"],
        "from": base["inizio"],
        "to": base["fine"],
        "extended": base["esteso"].map({True: "yes", False: ""}),
        "buy & hold %": base["buy_hold_%"],
    }
    if corto:
        colonne["passive short %"] = base["riferimento_%"]
    colonne |= {
        f"{a} %": base["strategia_%"],
        f"{a} excess pt": base["eccesso_pt"],
        f"{a} trades": base["n_trade"],
        f"{g} %": gate["strategia_%"],
        f"{g} excess pt": gate["eccesso_pt"],
        f"{g} trades": gate["n_trade"],
        ("G closed %" if corto else "G open %"): base["gate_aperto_%"],
        ("taken with G open" if corto else "blocked by G"): base["bloccati_da_g"],
        "blocked net %": base["bloccati_netto_%"],
    }
    return pd.DataFrame(colonne).reset_index(drop=True)


def con(cfg: Configurazione, **modifiche) -> Configurazione:
    """A copy of `cfg` with some fields changed (the page and the CLI build on the defaults)."""
    return replace(cfg, **modifiche)
