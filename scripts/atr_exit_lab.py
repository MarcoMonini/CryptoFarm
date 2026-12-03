"""Bench for «ATR Bands»' defensive exits: does any of them avoid the bad trades?

The strategy has no stop, so every trade eventually exits at the upper band and a loser is a trade
whose band came down below the entry before the price reached it. `.claude/docs/atr-bands-exits.md`
designs eleven candidate exits and a bear-market gate; this is the bench that screens them.

What is fixed **before** looking at any number, because fixing it after would be another selection:

- **the baseline**, frozen by the user on 2026-12-03 and not co-optimised with the exits: KAMA 96
  (24 hours at 15m), ATR 32 (8 hours), multiplier 3, KAMA constants 2/30, execution «Previous bar's
  band». Chosen by calendar duration, not fitted. The 15m tuned defaults are stale (§8 item 5);
- **the periods**: discovery 2021-01-01 → 2023-12-31, validation 2024-01-01 → 2026-08-19, and
  **forward** after 2026-08-19, the end of the store every earlier measurement in this project was
  taken on. The forward window is read once, after the choice;
- **the grid**: forty cells over eleven conditions (`exit_conditions.CONDIZIONI`), plus the gate;
- **what success means** (§2): the primary measure is the maximum drawdown of the **bar-level**
  equity, not of the realised trades — a losing trade does its damage while it is open. The win rate
  is explicitly not the target: every defensive exit lowers it;
- **the reference criterion** of §6, printed point by point with its value and whether it is met.
  Agreed with the user as a reference, not a binding rule: the decision is taken on the real data,
  and printing it is what keeps that decision visible against what was declared beforehand.

Three guardrails, because in this project in-sample rank has never predicted out-of-sample rank
(confluence ρ = +0.056, rotation ρ = −0.69):

- **the random-walk null.** On a driftless walk no exit can raise the expected gross result, but
  almost any stop lowers the drawdown and the tail: part of any "saving" is mechanical. Each
  shortlisted condition is run on driftless walks and has to do better on the store than there;
- **quarterly windows** instead of one period, with the extension rule of `backtest-strategie.md`
  §8 defect 6: a window holding an open trade extends until it closes;
- **the matched-exposure control**: the same positions shifted in block, which says whether the
  *when* is worth more than chance.

    python -m scripts.atr_exit_lab --selfcheck                   # without the store, fake candles
    python -m scripts.atr_exit_lab --stage baseline              # the three executions, by windows
    python -m scripts.atr_exit_lab --stage screen                # the screening table of §5.4
    python -m scripts.atr_exit_lab --stage screen --periodo convalida
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from cryptofarm.data.klines import load_klines
from cryptofarm.paths import PROJECT_ROOT
from cryptofarm.trading import exit_conditions as ec
from cryptofarm.trading import trade_book as tb
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.pnl import (
    FEE_PERCENT,
    TAKER_FEE_PERCENT,
    drawdown,
    simulate_trading_with_commisions,
)
from scripts.strategy_sweep import _bar_equity

WALLET = 100.0
# The baseline frozen by the user on 2026-12-03 (§1, §6). `ema_window` is what the frame calls the
# KAMA window: `add_technical_indicator` builds KAMA on it.
BASE = dict(ema_window=96, atr_window=32, atr_multiplier=3.0)
ARGOMENTI = dict(kama_window=96, kama_pow1=2, kama_pow2=30, atr_window=32, atr_multiplier=3.0)
ESECUZIONE = "precedente"
FINE_CONVALIDA = "2026-08-19"
PERIODI: dict[str, tuple[str, str | None]] = {
    "scoperta": ("2021-01-01", "2024-01-01"),
    "convalida": ("2024-01-01", FINE_CONVALIDA),
    "avanti": (FINE_CONVALIDA, None),
}
SIMBOLO = "BTCUSDT"
CONFERMA = "ETHUSDT"
INTERVALLO = "15m"
QUANTILE_GRANDI = 0.10
FINESTRA = "QS"  # quarterly, the windows of §6
CONTROLLI = 400
CAMMINI = 20  # driftless walks for the null of §6
BARRE_CAMMINO = 20_000
OUTPUT_DIR = PROJECT_ROOT / "reports"
# The choice, written before the untouched asset is read. §6 keeps ETHUSDT for one reading after the
# decision, and a confirmation that can be taken after seeing the answer confirms nothing: the file
# is the lock. It is tracked, so what was declared stays on the record.
FILE_SCELTA = PROJECT_ROOT / "reports" / "atr_exits_scelta.json"
# Warm-up handed to the frame before the period starts, so KAMA and the ATR are formed on bar one.
# Three KAMA windows: the band is blanked for `atr_window` bars and KAMA needs its own to settle.
RISCALDAMENTO = 3 * max(BASE["ema_window"], BASE["atr_window"])


# ---------------------------------------------------------------------------------------------
# Loading, and the book of one period
# ---------------------------------------------------------------------------------------------


def carica(simbolo: str = SIMBOLO, intervallo: str = INTERVALLO, candele: pd.DataFrame | None = None) -> pd.DataFrame:
    """The indicator frame over the whole history, built once: periods are slices of it.

    Building it per period would give a different KAMA and ATR at the start of each one, and the
    discovery/validation boundary would then sit on two different strategies.
    """
    grezze = load_klines(simbolo, intervallo) if candele is None else candele
    if grezze.empty:
        raise SystemExit(f"no candles for {simbolo} {intervallo}: run `python -m cryptofarm.data.klines --update`")
    return add_technical_indicator(grezze, con_psar=False, **BASE)


def fetta(frame: pd.DataFrame, periodo: str) -> tuple[pd.DataFrame, int]:
    """A period's bars, preceded by the warm-up its indicators need, which no trade may enter in."""
    da, a = PERIODI[periodo]
    inizio = frame.index.searchsorted(pd.Timestamp(da))
    fine = len(frame) if a is None else int(frame.index.searchsorted(pd.Timestamp(a)))
    return frame.iloc[max(0, inizio - RISCALDAMENTO) : fine], max(0, min(inizio, RISCALDAMENTO))


def libro(
    frame: pd.DataFrame,
    primo: int = 0,
    regime: np.ndarray | None = None,
    esecuzione: str = ESECUZIONE,
) -> tb.TradeBook:
    """The trade book of a frame, with no trade allowed to open before bar `primo` (the warm-up)."""
    seg = tb.segnali(frame, esecuzione=esecuzione, **ARGOMENTI)
    if primo:
        ammessa = seg.entrata.copy()
        ammessa[:primo] = False
        seg = tb.Segnali(
            seg.esecuzione, ammessa, seg.prezzo_entrata, seg.uscita, seg.prezzo_uscita, seg.prossima_uscita
        )
    return tb.costruisci(frame, seg=seg, regime=regime, esecuzione=esecuzione, **ARGOMENTI)


def contesto(lib: tb.TradeBook) -> ec.Contesto:
    return ec.Contesto(rif=lib.rif, atr_multiplier=BASE["atr_multiplier"])


# ---------------------------------------------------------------------------------------------
# From the book (plus optional defensive exits) to operations and metrics
# ---------------------------------------------------------------------------------------------


def operazioni(
    lib: tb.TradeBook,
    accese: dict[int, ec.Accensione] | None = None,
    wallet: float = WALLET,
) -> list[dict]:
    """The operation list, with each trade exiting at its first fire where there is one.

    The fee differs by leg — maker on the band's limit orders, taker on a defensive market order or
    stop — and `simulate_trading_with_commisions` knows one fee. The difference is folded **into the
    exit price**, the same trick `pnl.maker_fills` uses for its taker fallback, so the engine pays it
    without changing signature.

    A trade still open at the end of the period is marked to the last close and charged the taker
    fee: `simulate_trading_with_commisions` would otherwise drop it (`backtest-strategie.md` §8
    defect 6), and for a band strategy without a stop that trade is usually the loser still waiting.
    """
    accese = accese or {}
    maker = FEE_PERCENT
    acquisti, vendite = [], []
    for j, riga in enumerate(lib.trades.itertuples(index=False)):
        acquisti.append((riga.tempo_entrata, float(riga.prezzo_entrata)))
        acc = accese.get(j)
        if acc is not None:
            prezzo, commissione, quando = acc.prezzo, acc.commissione, lib.rif.indice[acc.barra_uscita]
        elif riga.motivo_uscita == "aperta_alla_fine":
            prezzo, commissione, quando = float(riga.prezzo_uscita), TAKER_FEE_PERCENT, riga.tempo_uscita
        else:
            prezzo, commissione, quando = float(riga.prezzo_uscita), maker, riga.tempo_uscita
        vendite.append((quando, prezzo * (1 - (commissione - maker) / 100.0)))
    return simulate_trading_with_commisions(acquisti, vendite, wallet, fee_percent=maker)


def metriche(frame: pd.DataFrame, ops: list[dict], wallet: float = WALLET) -> dict:
    """The measures of §2: bar-level drawdown first, then return, profit factor, win rate, exposure."""
    equity = _bar_equity(frame, ops, wallet)
    profitti = np.array([o["Profit"] for o in ops], dtype=float)
    vinti, persi = profitti[profitti > 0].sum(), -profitti[profitti < 0].sum()
    dentro = sum(
        int(frame.index.searchsorted(o["Sell_Time"])) - int(frame.index.searchsorted(o["Buy_Time"])) for o in ops
    )
    return {
        "n_trade": len(ops),
        "rendimento_%": (equity[-1] / wallet - 1) * 100,
        "max_drawdown_%": drawdown(equity),
        "profit_factor": float(vinti / persi) if persi > 0 else float("inf"),
        "win_rate_%": float((profitti > 0).mean() * 100) if len(profitti) else float("nan"),
        "esposizione_%": 100.0 * dentro / max(len(frame), 1),
        "equity": equity,
    }


def accensioni(lib: tb.TradeBook, ctx: ec.Contesto, cond: ec.Condizione, parametri: dict) -> dict[int, ec.Accensione]:
    """Where the condition fires first, per trade. Absent means it never fired on that trade."""
    fuochi = {}
    for j in range(len(lib.trades)):
        acc = ec.prima_accensione(cond, ctx, lib.gamba(j), **parametri)
        if acc is not None:
            fuochi[j] = acc
    return fuochi


# ---------------------------------------------------------------------------------------------
# The screening table of §5.4
# ---------------------------------------------------------------------------------------------


def wilson(successi: int, prove: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval on a share. At n = 45 — the size of the worst decile here — it is ±15 points,
    which is the reason §6 asks for it to be printed rather than the bare share."""
    if prove == 0:
        return float("nan"), float("nan")
    p = successi / prove
    d = 1 + z * z / prove
    centro = (p + z * z / (2 * prove)) / d
    meta = z * np.sqrt(p * (1 - p) / prove + z * z / (4 * prove * prove)) / d
    return 100 * (centro - meta), 100 * (centro + meta)


def riga_screening(
    lib: tb.TradeBook,
    ctx: ec.Contesto,
    base: dict,
    cls: np.ndarray,
    cond: ec.Condizione,
    parametri: dict,
) -> dict:
    """One row: where the condition fires, what it saves, what it gives up, and what that is worth.

    Counts alone mislead. At a 68% win rate there are two winners per loser, so "10% of winners
    against 80% of losers" is 7 winners cut for every 26 losers saved per 100 trades, and whether
    that pays is decided by the money columns, not by the shares (§5.4).
    """
    fuochi = accensioni(lib, ctx, cond, parametri)
    t = lib.trades
    netto = t["netto_%"].to_numpy()
    ops = operazioni(lib, fuochi)
    nuove = metriche(lib.frame, ops)

    riga = {
        "condizione": cond.nome,
        "parametri": ", ".join(f"{k}={v}" for k, v in parametri.items()) or "-",
        "accende_%": 100.0 * len(fuochi) / max(len(t), 1),
    }
    for nome, etichetta in (("vincente", "vinc"), ("perdente_piccolo", "perd_p"), ("perdente_grande", "perd_G")):
        maschera = cls == nome
        n = int(maschera.sum())
        k = int(sum(1 for j in np.flatnonzero(maschera) if j in fuochi))
        basso, alto = wilson(k, n)
        riga[f"accende_{etichetta}_%"] = 100.0 * k / n if n else float("nan")
        riga[f"ci_{etichetta}"] = f"[{basso:.0f},{alto:.0f}]"
        entrate = t["barra_entrata"].to_numpy()
        ritardi = [fuochi[j].barra_segnale - int(entrate[j]) for j in np.flatnonzero(maschera) if j in fuochi]
        riga[f"barre_{etichetta}"] = float(np.median(ritardi)) if ritardi else float("nan")

    # Money. For a trade that fires, the result it would have had instead of the one it had.
    def _risultato(j: int, acc: ec.Accensione) -> float:
        entrata = float(t["prezzo_entrata"].iloc[j])
        return ((acc.prezzo / entrata) * (1 - FEE_PERCENT / 100) * (1 - acc.commissione / 100) - 1) * 100

    # Both columns are positive when the exit did what it is for: it improved a loser, or it cost
    # a winner. The first version wrote `baseline - counterfactual` in both and had to be read
    # backwards in one of them.
    perdenti = [j for j in fuochi if netto[j] <= 0]
    vincenti = [j for j in fuochi if netto[j] > 0]
    salvato = [(_risultato(j, fuochi[j]) - netto[j]) for j in perdenti]
    ceduto = [(netto[j] - _risultato(j, fuochi[j])) for j in vincenti]
    riga["perdita_evitata_pt"] = float(np.sum(salvato)) if salvato else 0.0
    riga["profitto_ceduto_pt"] = float(np.sum(ceduto)) if ceduto else 0.0
    riga["vinc_diventati_perd"] = int(sum(1 for j in vincenti if _risultato(j, fuochi[j]) <= 0))
    riga["vinc_diventati_perd_%"] = 100.0 * riga["vinc_diventati_perd"] / max(int((cls == "vincente").sum()), 1)

    riga["rendimento_%"] = nuove["rendimento_%"]
    riga["d_rendimento_pt"] = nuove["rendimento_%"] - base["rendimento_%"]
    riga["max_drawdown_%"] = nuove["max_drawdown_%"]
    riga["d_drawdown_pt"] = nuove["max_drawdown_%"] - base["max_drawdown_%"]
    riga["d_drawdown_rel_%"] = 100.0 * riga["d_drawdown_pt"] / base["max_drawdown_%"]
    riga["profit_factor"] = nuove["profit_factor"]
    riga["d_win_rate_pt"] = nuove["win_rate_%"] - base["win_rate_%"]
    riga["esposizione_%"] = nuove["esposizione_%"]
    return riga


def tabella_screening(lib: tb.TradeBook, condizioni: tuple[ec.Condizione, ...] = ec.CONDIZIONI) -> pd.DataFrame:
    """Every condition × grid value against the baseline, on the book's own trades."""
    ctx = contesto(lib)
    base = metriche(lib.frame, operazioni(lib))
    cls = tb.classi(lib.trades["netto_%"].to_numpy(), QUANTILE_GRANDI)
    righe = [riga_screening(lib, ctx, base, cls, c, p) for c in condizioni for p in c.celle()]
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# Quarterly windows, with the extension rule of `backtest-strategie.md` §8 defect 6
# ---------------------------------------------------------------------------------------------


def finestre_estese(
    indice: pd.DatetimeIndex, ops: list[dict], frequenza: str = FINESTRA
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive windows where one holding an open trade **extends until that trade closes**.

    One comparison over a single period is decided by its start date, and cutting the history into
    fixed calendar windows instead drops or marks to an arbitrary price whatever trade straddles a
    boundary — for a band strategy without a stop, usually the loser still waiting for its exit.
    The rule decided on 2026-12-03: the boundary moves to that trade's exit, and the next window
    starts there. A window that ends flat closes on its nominal date.
    """
    if len(indice) == 0:
        return []
    nominali = list(pd.date_range(indice[0].ceil("D"), indice[-1], freq=frequenza))
    confini = [t for t in nominali if indice[0] < t < indice[-1]]
    aperte = [(o["Buy_Time"], o["Sell_Time"]) for o in ops]
    finestre, inizio = [], indice[0]
    for confine in confini:
        if confine <= inizio:
            continue
        fine = confine
        for entrata, uscita in aperte:
            if entrata <= confine < uscita:
                fine = max(fine, uscita)
                break
        if fine < indice[-1]:
            finestre.append((inizio, fine))
            inizio = fine
    finestre.append((inizio, indice[-1]))
    return finestre


def contro_buy_hold(
    frame: pd.DataFrame, equity: np.ndarray, finestre: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> pd.DataFrame:
    """Strategy against the asset held, window by window, plus each window's own drawdown."""
    chiusure = frame["Close"].to_numpy(dtype=float)
    righe = []
    for inizio, fine in finestre:
        a, b = int(frame.index.searchsorted(inizio)), int(frame.index.searchsorted(fine))
        if b <= a:
            continue
        tratto = equity[a : b + 1]
        righe.append(
            {
                "da": inizio,
                "a": fine,
                "giorni": (fine - inizio).total_seconds() / 86400,
                "strategia_%": (tratto[-1] / tratto[0] - 1) * 100,
                "buy_hold_%": (chiusure[b] / chiusure[a] - 1) * 100,
                "drawdown_%": drawdown(tratto),
            }
        )
    tabella = pd.DataFrame(righe)
    if len(tabella):
        tabella["eccesso_%"] = tabella["strategia_%"] - tabella["buy_hold_%"]
    return tabella


# ---------------------------------------------------------------------------------------------
# G, the gate: a variant of its own (§3.1)
# ---------------------------------------------------------------------------------------------


def gate(frame: pd.DataFrame, riferimento: str = SIMBOLO, media: int = 100, isteresi: int = 1) -> np.ndarray:
    giornaliere = ec.giornaliere_di_riferimento(riferimento)
    return ec.gate_orso(frame.index, giornaliere, media=media, isteresi=isteresi)


def lettura_gratuita_del_gate(lib: tb.TradeBook, cls: np.ndarray, acceso: np.ndarray) -> pd.DataFrame:
    """The screening estimate of §3.1: which baseline trades G would have blocked at their entry.

    The gate has to be handed in. Reading `lib.trades["regime0"]` instead — as the first version did
    — reads the flag of the **baseline** book, built with no regime at all, so it is True for every
    trade by construction and the table reports nothing blocked next to a re-simulation that drops
    half the trades.

    It is an estimate and not the result: when the gate reopens while the baseline is still inside a
    blocked trade, baseline + G can open a trade the baseline never had. The exact comparison is the
    re-simulation, which is why G is also run as a variant of its own.
    """
    spento = ~np.asarray(acceso, dtype=bool)[lib.trades["barra_entrata"].to_numpy()]
    netto = lib.trades["netto_%"].to_numpy()
    righe = []
    for nome in ("vincente", "perdente_piccolo", "perdente_grande"):
        maschera = cls == nome
        n = int(maschera.sum())
        k = int((maschera & spento).sum())
        basso, alto = wilson(k, n)
        righe.append(
            {
                "classe": nome,
                "n": n,
                "bloccati": k,
                "bloccati_%": 100.0 * k / n if n else float("nan"),
                "ci": f"[{basso:.0f},{alto:.0f}]",
                "netto_bloccato_pt": float(netto[maschera & spento].sum()),
            }
        )
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# C11, the continuation map of §5.4
# ---------------------------------------------------------------------------------------------


def mappa_continuazione(lib: tb.TradeBook, bin_k: int = 6, bin_d: int = 6) -> pd.DataFrame:
    """What holding from here has delivered, by state `(bars since entry, unrealised in ATR₀)`.

    The continuation table behind the user's "10% of winners against 80% of losers", read in money
    instead of counts: for every cell, the mean of `final result − current result` over the trades
    that passed through it. The exit region is where that is negative. The grid stays coarse — the
    design allows about 6 × 6 — because the risk here is fitting the noise of a few hundred trades.
    """
    rif = lib.rif
    stati = []
    for j in range(len(lib.trades)):
        gamba = lib.gamba(j)
        barre = gamba.barre
        if not len(barre):
            continue
        finale = (float(lib.trades["prezzo_uscita"].iloc[j]) / gamba.prezzo - 1) * 100
        corrente = (rif.chiusura[barre] / gamba.prezzo - 1) * 100
        stati.append(
            pd.DataFrame(
                {
                    "k": np.arange(1, len(barre) + 1),
                    "d": (rif.chiusura[barre] - gamba.prezzo) / gamba.atr0,
                    "resta": finale - corrente,
                }
            )
        )
    if not stati:
        return pd.DataFrame()
    righe = pd.concat(stati, ignore_index=True)
    righe["bin_k"] = pd.qcut(righe["k"], bin_k, duplicates="drop")
    righe["bin_d"] = pd.qcut(righe["d"], bin_d, duplicates="drop")
    tabella = righe.groupby(["bin_k", "bin_d"], observed=True)["resta"].agg(["mean", "count"]).reset_index()
    # A cell estimated on a handful of bars says nothing: the design asks for a floor per cell.
    tabella.loc[tabella["count"] < 200, "mean"] = np.nan
    return tabella


# ---------------------------------------------------------------------------------------------
# The random-walk null and the matched-exposure control (§6)
# ---------------------------------------------------------------------------------------------


def cammino_senza_deriva(barre: int, seme: int, vol: float = 0.004, sotto: int = 12) -> pd.DataFrame:
    """Candles from a driftless walk: log drift −σ²/2, so the **price** is a martingale.

    The distinction matters and the design says so: `_candles` in `tests/test_atr_bands.py` has zero
    *log* drift, which makes the price drift upward by σ²/2 a bar and would flatter any long rule.
    """
    rng = np.random.default_rng(seme)
    s = vol / np.sqrt(sotto)
    passi = rng.normal(-0.5 * s * s, s, barre * sotto)
    percorso = 100 * np.exp(np.cumsum(passi)).reshape(barre, sotto)
    apertura = np.r_[100.0, percorso[:-1, -1]]
    return pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(percorso.max(axis=1), apertura),
            "Low": np.minimum(percorso.min(axis=1), apertura),
            "Close": percorso[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2000-01-01", periods=barre, freq="15min", name="Open time"),
    )


def nullo_random_walk(
    celle: list[tuple[ec.Condizione, dict]], cammini: int = CAMMINI, barre: int = BARRE_CAMMINO
) -> pd.DataFrame:
    """Each condition's Δ drawdown and Δ return on driftless walks, where no exit can add value.

    Optional stopping says no rule can raise the expected gross result of a martingale, but almost
    any stop lowers the drawdown and the tail, at the price of the win rate and the fees. So part of
    any drawdown reduction is the **shape of a stop**, not skill: on the store a condition has to do
    better than it does here.
    """
    accumulo: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for seme in range(cammini):
        frame = add_technical_indicator(cammino_senza_deriva(barre, seme), con_psar=False, **BASE)
        lib = libro(frame, primo=RISCALDAMENTO)
        if lib.trades.empty:
            continue
        ctx = contesto(lib)
        base = metriche(frame, operazioni(lib))
        for cond, parametri in celle:
            chiave = (cond.nome, ", ".join(f"{k}={v}" for k, v in parametri.items()) or "-")
            nuove = metriche(frame, operazioni(lib, accensioni(lib, ctx, cond, parametri)))
            accumulo.setdefault(chiave, []).append(
                (
                    100.0 * (nuove["max_drawdown_%"] - base["max_drawdown_%"]) / max(base["max_drawdown_%"], 1e-9),
                    nuove["rendimento_%"] - base["rendimento_%"],
                )
            )
    righe = [
        {
            "condizione": nome,
            "parametri": parametri,
            "cammini": len(valori),
            "d_drawdown_rel_%_null": float(np.median([v[0] for v in valori])),
            "d_rendimento_pt_null": float(np.median([v[1] for v in valori])),
        }
        for (nome, parametri), valori in accumulo.items()
    ]
    return pd.DataFrame(righe)


def percentile_del_quando(frame: pd.DataFrame, ops: list[dict], controlli: int = CONTROLLI, seme: int = 0) -> float:
    """The gross return of these holds against the same holds shifted in block by a random offset.

    Exposure, trade count and durations are all preserved; only the *when* is random. It is the
    control `swing_structure.control` runs, in the one-asset form.
    """
    chiusure = frame["Close"].to_numpy(dtype=float)
    registro = np.log(chiusure[1:] / chiusure[:-1])
    posizione = np.zeros(len(frame), dtype=float)
    for o in ops:
        a = int(frame.index.searchsorted(o["Buy_Time"]))
        v = int(frame.index.searchsorted(o["Sell_Time"]))
        posizione[a + 1 : v + 1] = 1.0
    vero = float((posizione[1:] * registro).sum())
    rng = np.random.default_rng(seme)
    nulli = [
        float((np.roll(posizione, int(x))[1:] * registro).sum()) for x in rng.integers(0, len(frame), size=controlli)
    ]
    return 100.0 * float(np.mean(np.asarray(nulli) < vero))


# ---------------------------------------------------------------------------------------------
# The reference criterion of §6, printed point by point
# ---------------------------------------------------------------------------------------------


def criterio(
    riga: pd.Series,
    finestre: pd.DataFrame,
    finestre_base: pd.DataFrame,
    vicini_concordi: bool | None,
) -> list[dict]:
    """The six points of §6, each with its value and whether it is met.

    **A reference, not a binding rule** (user, 2026-12-03): the decision to adopt an exit is taken on
    what the real data show. What keeps the reference useful is that it was written before the run
    and that every point is printed, so a decision can be read against what was declared.
    """
    quarti = 0, 0
    if len(finestre) and len(finestre_base):
        comuni = min(len(finestre), len(finestre_base))
        migliori = int(
            (finestre["drawdown_%"].to_numpy()[:comuni] < finestre_base["drawdown_%"].to_numpy()[:comuni]).sum()
        )
        quarti = migliori, comuni
    return [
        {
            "punto": "1. bar-level max drawdown falls by >= 20%",
            "valore": f"{-riga['d_drawdown_rel_%']:.1f}%",
            "soddisfatto": bool(riga["d_drawdown_rel_%"] <= -20),
        },
        {
            "punto": "2. >= 60% of the quarters have a lower drawdown",
            "valore": f"{100 * quarti[0] / quarti[1]:.0f}% ({quarti[0]}/{quarti[1]})" if quarti[1] else "-",
            "soddisfatto": bool(quarti[1] and quarti[0] / quarti[1] >= 0.60),
        },
        {
            "punto": "3. net return falls by no more than 10% (relative)",
            "valore": f"{riga['d_rendimento_pt']:+.2f} pt",
            "soddisfatto": bool(riga["d_rendimento_pt"] >= -0.10 * abs(riga["rendimento_%"] - riga["d_rendimento_pt"])),
        },
        {
            "punto": "4. <= 5% of the baseline winners become losers",
            "valore": f"{riga['vinc_diventati_perd_%']:.1f}%",
            "soddisfatto": bool(riga["vinc_diventati_perd_%"] <= 5.0),
        },
        {
            "punto": "5. the chosen cell sits on a plateau (in discovery)",
            "valore": "yes" if vicini_concordi else ("no" if vicini_concordi is False else "-"),
            "soddisfatto": bool(vicini_concordi),
        },
        {
            "punto": "6. same sign of delta drawdown on ETHUSDT 15m",
            "valore": "read once, after the choice",
            "soddisfatto": False,
        },
    ]


def plateau(tabella: pd.DataFrame, condizione: str, parametri: str) -> bool | None:
    """Do the neighbouring cells of the same condition keep the sign of Δ drawdown? (§6 point 5)

    **The table must be the discovery one**, whatever period is being reported: §6 says "both
    neighbours on each axis keep the sign of Δ drawdown **in discovery**". Reading it on the period
    being printed is a different, easier question — C2b at 12 ATR₀ sits on a plateau in validation
    and not in discovery, so the two answers genuinely differ.

    Picking the maximum of a grid is the mistake this project has measured twice (CLAUDE.md, "The
    starting values depend on the interval"): the maximum is the luckiest cell. A plateau is the
    weakest form of the check that the cell is not alone.
    """
    celle = tabella[tabella["condizione"] == condizione].reset_index(drop=True)
    dove = celle.index[celle["parametri"] == parametri]
    if not len(dove) or len(celle) < 2:
        return None
    i = int(dove[0])
    vicini = [k for k in (i - 1, i + 1) if 0 <= k < len(celle)]
    segno = np.sign(celle.loc[i, "d_drawdown_pt"])
    return bool(all(np.sign(celle.loc[k, "d_drawdown_pt"]) == segno for k in vicini))


# ---------------------------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------------------------

COLONNE_SCREEN = [
    "condizione",
    "parametri",
    "accende_%",
    "accende_vinc_%",
    "accende_perd_p_%",
    "accende_perd_G_%",
    "ci_perd_G",
    "barre_perd_G",
    "vinc_diventati_perd_%",
    "perdita_evitata_pt",
    "profitto_ceduto_pt",
    "d_rendimento_pt",
    "d_drawdown_rel_%",
    "d_win_rate_pt",
]


def stampa_screening(tabella: pd.DataFrame, base: dict, soglia: float, titolo: str) -> None:
    print(f"\n=== {titolo} ===")
    print(
        f"baseline: {base['n_trade']} trades, net {base['rendimento_%']:+.2f}%, "
        f"bar-level max drawdown {base['max_drawdown_%']:.2f}%, WR {base['win_rate_%']:.1f}%, "
        f"PF {base['profit_factor']:.3f}, exposure {base['esposizione_%']:.1f}%"
    )
    print(f"large loser = worst {QUANTILE_GRANDI:.0%} of trades, threshold {soglia:.2f}% net\n")
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_rows", 200):
        print(tabella[COLONNE_SCREEN].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def stampa_criterio(punti: list[dict]) -> None:
    print("\nreference criterion (§6) — a reference agreed with the user, not a binding rule:")
    for p in punti:
        print(f"  [{'x' if p['soddisfatto'] else ' '}] {p['punto']:<52} {p['valore']}")


# ---------------------------------------------------------------------------------------------
# Stage «baseline»: the three executions by windows against buy & hold (HANDOFF, open work 9)
# ---------------------------------------------------------------------------------------------


def stage_baseline(frame: pd.DataFrame, periodi: tuple[str, ...]) -> pd.DataFrame:
    """«ATR Bands» in its three executions, by quarterly windows, with the matched-exposure control.

    Every ATR Bands number written before 2026-12-03 used the old fill — the band computed with the
    bar's own close, a price no order could get — so none of them has been redone. This is the
    re-measurement, with the window extension of §8 defect 6 and against the asset held, window by
    window, because a single comparison is decided by its start date.
    """
    righe = []
    for periodo in periodi:
        parte, primo = fetta(frame, periodo)
        if parte.empty:
            continue
        for esecuzione in ("chiusura", "banda", "precedente"):
            lib = libro(parte, primo=primo, esecuzione=esecuzione)
            if lib.trades.empty:
                continue
            ops = operazioni(lib)
            m = metriche(parte, ops)
            fin = contro_buy_hold(parte, m["equity"], finestre_estese(parte.index, ops))
            chiusure = parte["Close"].to_numpy(dtype=float)
            righe.append(
                {
                    "periodo": periodo,
                    "esecuzione": esecuzione,
                    "n_trade": m["n_trade"],
                    "rendimento_%": m["rendimento_%"],
                    "buy_hold_%": (chiusure[-1] / chiusure[0] - 1) * 100,
                    "max_drawdown_%": m["max_drawdown_%"],
                    "bh_drawdown_%": drawdown(chiusure / chiusure[0] * WALLET),
                    "win_rate_%": m["win_rate_%"],
                    "profit_factor": m["profit_factor"],
                    "esposizione_%": m["esposizione_%"],
                    "finestre": len(fin),
                    "finestre_vinte_%": float((fin["eccesso_%"] > 0).mean() * 100) if len(fin) else float("nan"),
                    "eccesso_mediano_pt": float(fin["eccesso_%"].median()) if len(fin) else float("nan"),
                    "percentile_quando": percentile_del_quando(parte, ops),
                }
            )
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# Stage «gate»: G in full, on both assets, with the control that matters for it
# ---------------------------------------------------------------------------------------------


def stage_gate(simboli: tuple[str, ...], intervallo: str = INTERVALLO) -> pd.DataFrame:
    """G as a variant of its own: by windows against buy & hold, and against random gating.

    G cuts the time spent long from about 50% to about 27%, so the first objection to any drawdown
    it saves is that being out of the market lowers a drawdown by itself. Two readings answer it:

    - **the matched-exposure percentile**, the same positions shifted in block, which keeps the
      exposure, the trade count and the durations and randomises only the *when*. It is the control
      `swing_structure.control` runs, and the one the rest of this project is judged by;
    - **the windows against the asset held**, because a rule that is out of the market half the
      time loses most bull quarters by construction and that is not the question.
    """
    righe = []
    for simbolo in simboli:
        frame = carica(simbolo, intervallo)
        for periodo in PERIODI:
            parte, primo = fetta(frame, periodo)
            if parte.empty:
                continue
            # The gate reads BTC's daily mean whatever the asset is: for an alt that is the regime
            # that matters (§3.1), and on BTC itself it is the asset's own mean.
            acceso = gate(parte, riferimento=SIMBOLO)
            for nome, regime in (("baseline", None), ("baseline+G", acceso)):
                lib = libro(parte, primo=primo, regime=regime)
                if lib.trades.empty:
                    righe.append({"simbolo": simbolo, "periodo": periodo, "variante": nome, "n_trade": 0})
                    continue
                ops = operazioni(lib)
                m = metriche(parte, ops)
                fin = contro_buy_hold(parte, m["equity"], finestre_estese(parte.index, ops))
                chiusure = parte["Close"].to_numpy(dtype=float)
                righe.append(
                    {
                        "simbolo": simbolo,
                        "periodo": periodo,
                        "variante": nome,
                        "n_trade": m["n_trade"],
                        "rendimento_%": m["rendimento_%"],
                        "buy_hold_%": (chiusure[-1] / chiusure[0] - 1) * 100,
                        "max_drawdown_%": m["max_drawdown_%"],
                        "win_rate_%": m["win_rate_%"],
                        "profit_factor": m["profit_factor"],
                        "esposizione_%": m["esposizione_%"],
                        "finestre_vinte_%": float((fin["eccesso_%"] > 0).mean() * 100) if len(fin) else float("nan"),
                        "eccesso_mediano_pt": float(fin["eccesso_%"].median()) if len(fin) else float("nan"),
                        "percentile_quando": percentile_del_quando(parte, ops),
                    }
                )
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# Self-check, without the store
# ---------------------------------------------------------------------------------------------


def _selfcheck() -> None:
    """The bench on fake candles: the pieces that could silently disagree, checked against each other."""
    frame = add_technical_indicator(cammino_senza_deriva(6000, 3), con_psar=False, **BASE)
    lib = libro(frame, primo=RISCALDAMENTO)
    assert len(lib.trades) > 20, f"only {len(lib.trades)} trades: the self-check would prove nothing"
    ctx = contesto(lib)

    # 1. No trade opens inside the warm-up.
    assert (lib.trades["barra_entrata"] >= RISCALDAMENTO).all()

    # 2. With no defensive exit, the operations are the baseline's and the equity ends where the
    #    last wallet says. The open trade at the end is counted, which the engine alone would drop.
    ops = operazioni(lib)
    base = metriche(frame, ops)
    assert len(ops) == len(lib.trades), f"{len(ops)} operations for {len(lib.trades)} trades"
    assert np.isclose(base["equity"][-1], ops[-1]["Wallet_After"])

    # 3. A condition that never fires leaves the baseline exactly as it is.
    mai = ec.Condizione("MAI", {}, lambda ctx, gamba: np.zeros(len(gamba.barre), dtype=bool))
    assert accensioni(lib, ctx, mai, {}) == {}
    assert metriche(frame, operazioni(lib, {}))["rendimento_%"] == base["rendimento_%"]

    # 4. A condition that fires on every bar exits each trade one bar after its entry, which is the
    #    earliest a causal exit can be, and never later than the baseline.
    sempre = ec.Condizione("SEMPRE", {}, lambda ctx, gamba: np.ones(len(gamba.barre), dtype=bool))
    fuochi = accensioni(lib, ctx, sempre, {})
    for j, acc in fuochi.items():
        gamba = lib.gamba(j)
        assert acc.barra_uscita <= gamba.ultima
        assert acc.barra_segnale == gamba.entrata + 1

    # 5. The windows tile the period without gaps or overlaps, and one holding an open trade is
    #    extended past its nominal end.
    finestre = finestre_estese(frame.index, ops)
    assert finestre[0][0] == frame.index[0] and finestre[-1][1] == frame.index[-1]
    assert all(a[1] == b[0] for a, b in zip(finestre, finestre[1:]))
    for inizio, fine in finestre[:-1]:
        assert not any(o["Buy_Time"] <= fine < o["Sell_Time"] for o in ops), "a window ends inside a trade"

    # 6. The gate: always on changes nothing, always off trades nothing.
    acceso = np.ones(len(frame), dtype=bool)
    assert len(libro(frame, primo=RISCALDAMENTO, regime=acceso).trades) == len(lib.trades)
    assert libro(frame, primo=RISCALDAMENTO, regime=~acceso).trades.empty

    # 7. The screening table runs over every cell and its shares are shares.
    tabella = tabella_screening(lib)
    assert len(tabella) == sum(len(c.celle()) for c in ec.CONDIZIONI)
    for colonna in ("accende_%", "accende_vinc_%", "accende_perd_G_%", "vinc_diventati_perd_%"):
        valori = tabella[colonna].dropna()
        assert ((valori >= -1e-9) & (valori <= 100 + 1e-9)).all(), colonna

    # 8. The continuation map is coarse and its cells are populated.
    mappa = mappa_continuazione(lib)
    assert len(mappa) <= 36 and mappa["count"].sum() > 0

    # 9. On a driftless walk the baseline's gross result is zero: no edge, as optional stopping says.
    #    It needs a sample that can carry the claim — one 6,000-bar walk has a standard error of
    #    about 0.4 points on this distribution, so a single walk proves nothing and an assertion on
    #    one would fail at random. Five walks of 20,000 bars put the error near 0.18.
    lordi = []
    for seme in range(100, 105):
        candele = cammino_senza_deriva(20_000, seme)
        altro = libro(add_technical_indicator(candele, con_psar=False, **BASE), RISCALDAMENTO)
        chiuse = altro.trades[altro.trades["motivo_uscita"] == "obiettivo"]
        lordi.append(chiuse["lordo_%"].to_numpy())
    lordo = np.concatenate(lordi)
    errore = lordo.std() / np.sqrt(len(lordo))
    assert abs(lordo.mean()) < 3 * errore, (
        f"gross {lordo.mean():+.3f}% a trade over {len(lordo)} trades on a martingale "
        f"({abs(lordo.mean()) / errore:.1f} standard errors): the fill model is optimistic"
    )

    print(f"selfcheck ok — {len(lib.trades)} trades, {len(tabella)} cells, {len(finestre)} windows")
    print(
        f"  martingale null: gross {lordo.mean():+.4f}% a trade over {len(lordo)} trades "
        f"(+-{errore:.3f}), win rate {100 * (lordo > 0).mean():.1f}%"
    )


# ---------------------------------------------------------------------------------------------
# The choice, and the one reading of the untouched asset (§6 point 6)
# ---------------------------------------------------------------------------------------------


def _cella(descrizione: str) -> tuple[ec.Condizione, dict]:
    """`C2b=profondita=12.0` -> the condition and the keyword arguments of that grid cell."""
    nome, _, resto = descrizione.partition("=")
    if nome not in ec.PER_NOME:
        raise SystemExit(f"unknown condition {nome!r}; known: {', '.join(ec.PER_NOME)}")
    cond = ec.PER_NOME[nome]
    for parametri in cond.celle():
        if (", ".join(f"{k}={v}" for k, v in parametri.items()) or "-") == (resto or "-"):
            return cond, parametri
    disponibili = [", ".join(f"{k}={v}" for k, v in p.items()) or "-" for p in cond.celle()]
    raise SystemExit(f"{nome} has no cell {resto!r}; it has: {disponibili}")


def scrivi_scelta(descrizione: str) -> None:
    """Write the chosen cell down. It is what makes the confirmation on `CONFERMA` worth anything."""
    cond, parametri = _cella(descrizione)
    if FILE_SCELTA.exists():
        precedente = json.loads(FILE_SCELTA.read_text())
        print(f"a choice was already declared on {precedente['data']}: {precedente['cella']}")
        print("overwriting it after seeing the confirmation would be a second selection; keeping it")
        return
    FILE_SCELTA.parent.mkdir(exist_ok=True)
    FILE_SCELTA.write_text(
        json.dumps(
            {
                "data": date.today().isoformat(),
                "cella": descrizione,
                "condizione": cond.nome,
                "parametri": parametri,
                "base": BASE,
                "esecuzione": ESECUZIONE,
                "scelto_su": f"{SIMBOLO} {INTERVALLO}, {PERIODI['scoperta']} + {PERIODI['convalida']}",
                "conferma_attesa": f"{CONFERMA} {INTERVALLO}, same sign of delta drawdown",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"declared: {descrizione} -> {FILE_SCELTA}")
    print(f"now `--conferma` may read {CONFERMA} once")


def conferma() -> None:
    """Read the untouched asset, once, against the declared choice. Refused without a declaration."""
    if not FILE_SCELTA.exists():
        raise SystemExit(
            f"no choice declared: write it first with --scelta, otherwise reading {CONFERMA} "
            "confirms nothing — a confirmation taken after seeing the answer is a second selection"
        )
    scelta = json.loads(FILE_SCELTA.read_text())
    cond, parametri = _cella(scelta["cella"])
    print(f"declared on {scelta['data']}: {scelta['cella']}")
    print(f"expected: {scelta['conferma_attesa']}\n")
    frame = carica(CONFERMA, INTERVALLO)
    for periodo in PERIODI:
        parte, primo = fetta(frame, periodo)
        lib = libro(parte, primo=primo)
        if lib.trades.empty:
            continue
        base = metriche(parte, operazioni(lib))
        nuove = metriche(parte, operazioni(lib, accensioni(lib, contesto(lib), cond, parametri)))
        relativo = 100 * (nuove["max_drawdown_%"] - base["max_drawdown_%"]) / base["max_drawdown_%"]
        acceso = gate(parte, riferimento=SIMBOLO)
        lib_g = libro(parte, primo=primo, regime=acceso)
        riga_g = ""
        if not lib_g.trades.empty:
            mg = metriche(parte, operazioni(lib_g))
            riga_g = (
                f"   | G: net {mg['rendimento_%']:+.2f}% "
                f"DD {100 * (mg['max_drawdown_%'] - base['max_drawdown_%']) / base['max_drawdown_%']:+.1f}%"
            )
        print(
            f"{CONFERMA} {periodo:<10} baseline {base['n_trade']:>4} trades "
            f"net {base['rendimento_%']:+7.2f}% DD {base['max_drawdown_%']:5.2f}%  ->  "
            f"net {nuove['rendimento_%']:+7.2f}% ({nuove['rendimento_%'] - base['rendimento_%']:+.2f} pt) "
            f"DD {nuove['max_drawdown_%']:5.2f}% ({relativo:+.1f}%){riga_g}"
        )


# ---------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selfcheck", action="store_true", help="run on fake candles, without the store")
    parser.add_argument("--stage", choices=("baseline", "screen", "gate"), default="screen")
    parser.add_argument("--symbol", default=SIMBOLO)
    parser.add_argument("--interval", default=INTERVALLO)
    parser.add_argument("--periodo", default="scoperta", choices=(*PERIODI, "tutti"))
    parser.add_argument("--gate", action="store_true", help="also run the bear-market gate G as its own variant")
    parser.add_argument("--null", action="store_true", help="run the random-walk null on the shortlist")
    parser.add_argument("--top", type=int, default=6, help="how many cells the shortlist keeps")
    parser.add_argument("--save", action="store_true", help=f"write the tables under {OUTPUT_DIR}")
    parser.add_argument(
        "--scelta",
        metavar="CONDIZIONE=PARAMETRI",
        help=f"declare the chosen cell (e.g. 'C2b=profondita=12.0') and write it to {FILE_SCELTA.name}",
    )
    parser.add_argument(
        "--conferma",
        action="store_true",
        help=f"read the untouched asset ({CONFERMA}) once, against the declared choice. Refused without it",
    )
    argomenti = parser.parse_args()

    if argomenti.selfcheck:
        return _selfcheck()

    if argomenti.scelta:
        return scrivi_scelta(argomenti.scelta)
    if argomenti.conferma:
        return conferma()

    frame = carica(argomenti.symbol, argomenti.interval)
    periodi = tuple(PERIODI) if argomenti.periodo == "tutti" else (argomenti.periodo,)
    print(f"{argomenti.symbol} {argomenti.interval}: {len(frame)} bars, {frame.index[0]} -> {frame.index[-1]}")
    print(
        f"baseline frozen by the user: KAMA {BASE['ema_window']}, "
        f"ATR {BASE['atr_window']}, x{BASE['atr_multiplier']}"
    )

    if argomenti.stage == "gate":
        tabella = stage_gate((argomenti.symbol, CONFERMA) if argomenti.symbol == SIMBOLO else (argomenti.symbol,))
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print("\n=== G, the bear-market gate, as a variant of its own (§3.1) ===")
            print(tabella.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        if argomenti.save:
            OUTPUT_DIR.mkdir(exist_ok=True)
            tabella.to_csv(OUTPUT_DIR / f"atr_gate_{argomenti.interval}.csv", index=False)
        return

    if argomenti.stage == "baseline":
        tabella = stage_baseline(frame, periodi)
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print("\n=== the three executions, by quarterly windows (§8 item 2) ===")
            print(tabella.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        if argomenti.save:
            OUTPUT_DIR.mkdir(exist_ok=True)
            tabella.to_csv(OUTPUT_DIR / f"atr_baseline_{argomenti.symbol}_{argomenti.interval}.csv", index=False)
        return

    for periodo in periodi:
        parte, primo = fetta(frame, periodo)
        lib = libro(parte, primo=primo)
        if lib.trades.empty:
            print(f"\n=== {periodo}: no trade ===")
            continue
        base = metriche(parte, operazioni(lib))
        cls = tb.classi(lib.trades["netto_%"].to_numpy(), QUANTILE_GRANDI)
        tabella = tabella_screening(lib)
        titolo = f"screening — {argomenti.symbol} {argomenti.interval} {periodo} {PERIODI[periodo]}"
        stampa_screening(tabella, base, tb.soglia_grandi(lib.trades["netto_%"].to_numpy(), QUANTILE_GRANDI), titolo)

        print("\nMAE of the baseline trades by class, in ATR0 units (the distribution C2b depends on):")
        for nome in ("vincente", "perdente_piccolo", "perdente_grande"):
            mae = lib.trades["mae_atr0"].to_numpy()[cls == nome]
            if len(mae):
                print(
                    f"  {nome:<18} n={len(mae):>4}  median {np.median(mae):>6.2f}   "
                    f"p5 {np.percentile(mae, 5):>6.2f}   p1 {np.percentile(mae, 1):>6.2f}   min {mae.min():>7.2f}"
                )
        print("\nholding time of the baseline trades, in bars:")
        for nome in ("vincente", "perdente_piccolo", "perdente_grande"):
            barre = lib.trades["barre"].to_numpy()[cls == nome]
            if len(barre):
                print(
                    f"  {nome:<18} median {np.median(barre):>6.0f}   p90 {np.percentile(barre, 90):>6.0f}   "
                    f"max {barre.max():>6.0f}"
                )

        if argomenti.gate:
            print("\n=== G, the bear-market gate (§3.1) ===")
            print("free reading off `regime0`: which baseline trades it would have blocked")
            acceso = gate(parte, riferimento=argomenti.symbol)
            print(lettura_gratuita_del_gate(lib, cls, acceso).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
            lib_g = libro(parte, primo=primo, regime=acceso)
            if lib_g.trades.empty:
                print("baseline + G: no trade at all")
            else:
                mg = metriche(parte, operazioni(lib_g))
                print(
                    f"\nre-simulation — baseline: {base['n_trade']} trades, net {base['rendimento_%']:+.2f}%, "
                    f"DD {base['max_drawdown_%']:.2f}%, exposure {base['esposizione_%']:.1f}%"
                )
                print(
                    f"               baseline+G: {mg['n_trade']} trades, net {mg['rendimento_%']:+.2f}%, "
                    f"DD {mg['max_drawdown_%']:.2f}%, exposure {mg['esposizione_%']:.1f}%"
                )
                print(
                    f"               delta: net {mg['rendimento_%'] - base['rendimento_%']:+.2f} pt, "
                    f"drawdown {100 * (mg['max_drawdown_%'] - base['max_drawdown_%']) / base['max_drawdown_%']:+.1f}% "
                    f"relative, time long {mg['esposizione_%'] - base['esposizione_%']:+.1f} pt"
                )

        # Ranking by delta drawdown alone puts the rules that cut everything on top: C2b at 2 ATR0
        # halves the drawdown and turns 41% of the winners into losers. "Does not touch the winners"
        # is the constraint (criterion point 4), the drawdown is the objective, so the shortlist is
        # taken among the cells that respect the constraint. The unconstrained head is printed too,
        # because which rules it holds is itself the finding.
        passano = tabella[(tabella["vinc_diventati_perd_%"] <= 5.0) & (tabella["accende_%"] > 0)]
        corti = passano.sort_values("d_drawdown_rel_%").head(argomenti.top)
        print(f"\nhead by delta bar-level drawdown, constraint ignored ({len(tabella)} cells):")
        print(
            tabella.sort_values("d_drawdown_rel_%")
            .head(argomenti.top)[COLONNE_SCREEN]
            .to_string(index=False, float_format=lambda v: f"{v:.2f}")
        )
        print(
            f"\nshortlist: cells that spare the winners (<= 5% become losers), by delta drawdown "
            f"({len(passano)} of {len(tabella)} qualify):"
        )
        if passano.empty:
            print("  none: no cell in the grid lowers the drawdown without turning winners into losers")
        else:
            print(corti[COLONNE_SCREEN].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

        ops_base = operazioni(lib)
        fin_base = contro_buy_hold(parte, base["equity"], finestre_estese(parte.index, ops_base))
        ctx = contesto(lib)
        # Point 5 is defined on discovery. When another period is being reported, the discovery
        # table has to be built for it rather than reusing this period's, which asks less.
        if periodo == "scoperta":
            tabella_plateau = tabella
        else:
            parte_s, primo_s = fetta(frame, "scoperta")
            tabella_plateau = tabella_screening(libro(parte_s, primo=primo_s))
        for _, riga in corti.iterrows():
            cond = ec.PER_NOME[riga["condizione"]]
            parametri = next(
                p for p in cond.celle() if (", ".join(f"{k}={v}" for k, v in p.items()) or "-") == riga["parametri"]
            )
            ops = operazioni(lib, accensioni(lib, ctx, cond, parametri))
            fin = contro_buy_hold(parte, metriche(parte, ops)["equity"], finestre_estese(parte.index, ops))
            print(f"\n--- {riga['condizione']} ({riga['parametri']}) ---")
            stampa_criterio(
                criterio(riga, fin, fin_base, plateau(tabella_plateau, riga["condizione"], riga["parametri"]))
            )

        print("\n=== C11, the continuation map (§5.4): mean of `final - current` by state, in points ===")
        print("holding from here has delivered this much more; the exit region is where it is negative")
        mappa = mappa_continuazione(lib)
        if len(mappa):
            griglia = mappa.pivot(index="bin_k", columns="bin_d", values="mean")
            print(griglia.to_string(float_format=lambda v: f"{v:+.2f}"))
            print("rows: bars since entry. columns: unrealised result in ATR0 units.")

        if argomenti.null:
            celle = [
                (
                    ec.PER_NOME[r["condizione"]],
                    next(
                        p
                        for p in ec.PER_NOME[r["condizione"]].celle()
                        if (", ".join(f"{k}={v}" for k, v in p.items()) or "-") == r["parametri"]
                    ),
                )
                for _, r in corti.iterrows()
            ]
            print(f"\n=== random-walk null, {CAMMINI} driftless walks of {BARRE_CAMMINO} bars (§6) ===")
            print("a saving that is no bigger on the store than here is the shape of a stop, not skill")
            print(nullo_random_walk(celle).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

        if argomenti.save:
            OUTPUT_DIR.mkdir(exist_ok=True)
            tabella.to_csv(OUTPUT_DIR / f"atr_exits_{argomenti.symbol}_{argomenti.interval}_{periodo}.csv", index=False)
            mappa_continuazione(lib).to_csv(
                OUTPUT_DIR / f"atr_c11_{argomenti.symbol}_{argomenti.interval}_{periodo}.csv", index=False
            )
            print(f"\nwritten to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
