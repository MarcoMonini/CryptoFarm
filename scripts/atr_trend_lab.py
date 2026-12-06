"""«ATR Bands»: the stop on the previous bar's level, and catching the strong rises.

Design, results and the reading of them: `.claude/docs/atr-trend-capture.md`. One bar engine
(`percorso`) carries every rule measured here, so they differ only in the switches they turn on:

- the defensive stop **at the close** (the library's: a close under KAMA − k·ATR, sold at the next
  open) or **at the level** (a stop order resting at the last closed bar's KAMA − k·ATR, filled
  inside the bar, like the strategy's own «Previous bar's band» entries);
- a higher-timeframe trend flag that, while on, either **holds** the trade past the upper band
  (`ride`) or **buys the pullback to KAMA** instead of waiting for the lower band (`pullback`).

With every switch off and the stop at the close it reproduces `trade_book.costruisci(stop="atr")`
trade for trade, an assertion run before every report (`--selfcheck` runs it on a random walk).

    python -m scripts.atr_trend_lab --early        # stop at the close vs at the level, 6 and 9 ATR
    python -m scripts.atr_trend_lab --missed       # where the rises were lost, and why
    python -m scripts.atr_trend_lab --flags        # do the trend flags pick rises that continue?
    python -m scripts.atr_trend_lab --variants     # the flags wired as ride / pullback re-entry
    python -m scripts.atr_trend_lab --selfcheck
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import trade_book as tb
from cryptofarm.trading.exit_conditions import gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.pnl import FEE_PERCENT, TAKER_FEE_PERCENT

SUPPLEMENTO = (TAKER_FEE_PERCENT - FEE_PERCENT) / 100  # a market leg's extra over the maker fee
SLIPPAGGIO = tb.SLIPPAGGIO_PERCENT / 100  # a stop order fills at its level or worse
COLONNE = ["barra_entrata", "barra_uscita", "prezzo_entrata", "prezzo_uscita", "motivo_uscita"]
PERIODI = {"2018-2020": (2018, 2020), "2021-2023": (2021, 2023), "2024-2026": (2024, 2026)}


@dataclass(frozen=True)
class Regola:
    """The switches of one rule. Every default is the library's «ATR Bands» with its stop."""

    stop_k: float | None = 6.0  # None: no defensive stop
    stop_modo: str = "chiusura"  # "chiusura" (decided at the close) or "livello" (resting stop order)
    slip: float = 0.0  # extra fill cost of the level stop, as a fraction of the price
    flag: str | None = None  # a column of `bandiere`: the higher-timeframe trend flag
    ride: bool = False  # while the flag is on, the upper band does not sell
    pullback: bool = False  # while the flag is on, a touch of the last closed bar's KAMA buys
    oltre_g: bool = False  # while the flag is on, entries are admitted with G closed

    @property
    def nome(self) -> str:
        if self.stop_k is None:
            s = "no stop"
        else:
            s = f"{self.stop_k:g} ATR at the {'close' if self.stop_modo == 'chiusura' else 'level'}"
            s += f" +{self.slip * 100:.2f}% slip" if self.slip else ""
        if self.flag:
            usi = "+".join(
                u for u, on in (("ride", self.ride), ("pullback", self.pullback), ("G override", self.oltre_g)) if on
            )
            s += f" | {self.flag}: {usi}"
        return s


def percorso(
    f: pd.DataFrame, seg: tb.Segnali, regime: np.ndarray | None, r: Regola, flag=None, stato: list | None = None
) -> pd.DataFrame:
    """The trades of rule `r`, in the columns `batch_backtest.esegui(libro=...)` reads.

    Order inside bar k. (1) A stop decided at the previous close fills at the open. (2) A level stop
    whose level is above the open fills at the open, and disarms: no entry on a bar that opens in a
    crash. (3) Entry, flat and armed and admitted, never on the bar of an exit: the pullback limit at
    KAMA[k−1] when the flag is on (it is above the band, so a falling price reaches it first), else
    the band. (4) The level stop inside the bar, after the entry: a falling price meets the band or
    KAMA first and the stop after, so a trade can enter and be stopped on one bar. (5) The target on
    a bar after the entry, skipped while the flag is on in `ride`. (6) At the close, the stop decided
    at the close, then the re-arm on a high reaching KAMA[k−1].

    `stato`, when given, receives one label per bar, read at its close: why the book is where it is
    (`STATI`). It is what `--missed` attributes the lost return to.
    """
    o, h, lo, c = (f[x].to_numpy(dtype=float) for x in ("Open", "High", "Low", "Close"))
    kama, atr = f["KAMA"].to_numpy(dtype=float), f["ATR"].to_numpy(dtype=float)
    n = len(c)
    ammessa = seg.entrata if regime is None else seg.entrata & np.asarray(regime, dtype=bool)
    aperta_g = np.ones(n, dtype=bool) if regime is None else np.asarray(regime, dtype=bool)
    on = np.zeros(n, dtype=bool) if flag is None else np.asarray(flag, dtype=bool)
    m = r.stop_k
    if m is not None:
        chiusura_liv = np.where(atr > 0, kama - m * atr, np.nan)
        livello = np.r_[np.nan, chiusura_liv[:-1]]  # the last closed bar's level
    righe = []
    dentro, armato, pendente = False, True, False
    b, p_in = -1, 0.0

    ultimo = ""

    def esci(k: int, prezzo: float, motivo: str) -> None:
        nonlocal dentro, ultimo
        righe.append((b, k, p_in, prezzo, motivo))
        dentro, ultimo = False, motivo

    for k in range(n):
        uscito, crollo = False, False
        if pendente:
            esci(k, o[k], "stop")
            pendente, uscito = False, True
        if m is not None and r.stop_modo == "livello" and o[k] <= livello[k]:
            crollo, armato = True, False
            if dentro:
                esci(k, o[k] * (1 - r.slip), "stop")
                uscito = True
        if not dentro and not uscito and not crollo and armato:
            if r.pullback and on[k] and aperta_g[k] and k > 0 and lo[k] <= kama[k - 1]:
                b, p_in, dentro = k, min(o[k], kama[k - 1]), True
            elif ammessa[k]:
                b, p_in, dentro = k, float(seg.prezzo_entrata[k]), True
        if m is not None and r.stop_modo == "livello" and not crollo and lo[k] <= livello[k]:
            crollo, armato = True, False
            if dentro:
                esci(k, livello[k] * (1 - r.slip), "stop")
                uscito = True
        if dentro and k > b and seg.uscita[k] and not (r.ride and on[k]):
            esci(k, float(seg.prezzo_uscita[k]), "obiettivo")
            uscito = True
        if m is not None and r.stop_modo == "chiusura" and c[k] < chiusura_liv[k]:
            crollo, armato = True, False
            pendente = dentro
        if not armato and not crollo and k > 0 and h[k] >= kama[k - 1]:
            armato = True
        if stato is not None:
            stato.append(_stato(dentro, aperta_g[k], armato, ultimo))
    if dentro:
        righe.append((b, n - 1, p_in, c[n - 1], "aperta_alla_fine"))
    t = pd.DataFrame(
        righe, columns=["barra_entrata", "barra_uscita", "prezzo_entrata", "prezzo_uscita", "motivo_uscita"]
    )
    t["tempo_entrata"] = f.index[t["barra_entrata"].to_numpy(dtype=np.int64)]
    t["tempo_uscita"] = f.index[t["barra_uscita"].to_numpy(dtype=np.int64)]
    return t


STATI = ("in", "G closed", "disarmed", "after band sale", "waiting for the band")


def _stato(dentro: bool, g: bool, armato: bool, ultimo: str) -> str:
    if dentro:
        return "in"
    if not g:
        return "G closed"
    if not armato:
        return "disarmed"
    return "after band sale" if ultimo == "obiettivo" else "waiting for the band"


def selfcheck(f: pd.DataFrame, seg: tb.Segnali, regime: np.ndarray | None) -> None:
    """The engine with every switch off is the library's trade book, stop on and off."""
    for k in (6.0, None):
        mio = percorso(f, seg, regime, Regola(stop_k=k))
        kw = {} if k is None else {"stop": "atr", "stop_atr": k}
        lib = tb.costruisci(f, seg=seg, regime=regime, **kw).trades
        assert list(mio["barra_entrata"]) == list(lib["barra_entrata"]), k
        assert list(mio["barra_uscita"]) == list(lib["barra_uscita"]), k
        assert np.allclose(mio["prezzo_uscita"], lib["prezzo_uscita"]), k
        assert list(mio["motivo_uscita"]) == list(lib["motivo_uscita"]), k


# ---------------------------------------------------------------------------------------------
# Running a rule through the batch backtest
# ---------------------------------------------------------------------------------------------


def configurazione(simbolo: str = "BTCUSDT", **kw) -> bb.Configurazione:
    return bb.Configurazione(simbolo=simbolo, intervallo="15m", controlli=200, **kw)


def misura(cfg: bb.Configurazione, candele, giornaliere, r: Regola, bandiere: pd.DataFrame | None = None):
    """`batch_backtest.esegui` with rule `r` as the trade book of both variants."""

    def libro(frame, seg, regime):
        flag = None
        if r.flag is not None:
            flag = bandiere[r.flag].reindex(frame.index).fillna(False).to_numpy(dtype=bool)
            if r.oltre_g and regime is not None:
                regime = np.asarray(regime, dtype=bool) | flag
        return percorso(frame, seg, regime, r, flag)

    return bb.esegui(cfg, candele, giornaliere, libro=libro)


def riga(ris: bb.Risultato, variante: str = "atr_g", mesi: int = 3) -> dict:
    s = ris.sintesi[(ris.sintesi["durata_mesi"] == mesi) & (ris.sintesi["variante"] == variante)].iloc[0]
    t = ris.trade[ris.trade["variante"] == variante]
    out = {
        "total_%": s["strategia_composta_%"],
        "bh_%": s["buy_hold_composto_%"],
        "max_dd_%": s["dd_max_%"],
        "won_%": s["vinti_%"],
        "rising_won_%": s["vinti_in_rialzo_%"],
        "falling_won_%": s["vinti_in_ribasso_%"],
        "capture_up": s["cattura_rialzi"],
        "exposure_%": s["esposizione_%"],
        "trades": int(s["n_trade"]),
        "stops": int((t["motivo_uscita"] == "stop").sum()),
        "pctl": s["percentile_quando"],
    }
    b = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == variante)]
    for nome, (da, a) in PERIODI.items():
        parte = b[(b["anno"] >= da) & (b["anno"] <= a)]
        out[nome] = float((np.prod(1 + parte["strategia_%"] / 100) - 1) * 100)
    return out


# ---------------------------------------------------------------------------------------------
# --early: the stop at the close against the stop at the level
# ---------------------------------------------------------------------------------------------

REGOLE_EARLY = (
    Regola(stop_k=None),
    Regola(stop_k=6.0),
    Regola(stop_k=6.0, stop_modo="livello"),
    Regola(stop_k=6.0, stop_modo="livello", slip=SLIPPAGGIO),
    Regola(stop_k=9.0),
    Regola(stop_k=9.0, stop_modo="livello"),
    Regola(stop_k=9.0, stop_modo="livello", slip=SLIPPAGGIO),
)


def early(cfg: bb.Configurazione, candele, giornaliere) -> pd.DataFrame:
    righe = []
    for r in REGOLE_EARLY:
        ris = misura(cfg, candele, giornaliere, r)
        righe.append({"rule": r.nome, **riga(ris)})
        print(f"  {r.nome} done", flush=True)
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# --missed: where the rises were lost, and why
# ---------------------------------------------------------------------------------------------

ESEMPI = (("2017-12-14", "2017-12-19"), ("2020-04-20", "2020-05-11"))


def preparati(candele, giornaliere) -> tuple[pd.DataFrame, tb.Segnali, np.ndarray]:
    f = add_technical_indicator(candele, con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0)
    seg = tb.segnali(f, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0)
    return f, seg, gate_orso(f.index, giornaliere, media=100)


def attribuzione(f: pd.DataFrame, seg: tb.Segnali, regime: np.ndarray, r: Regola = Regola()) -> pd.DataFrame:
    """Every bar's log return, labelled with the book's state at the previous close.

    Gross and approximate by construction: a trade entered inside bar k is counted from bar k + 1.
    It answers where the return went, not what the strategy earned (the batch backtest does that).
    """
    stato: list[str] = []
    percorso(f, seg, regime, r, stato=stato)
    lr = np.log(f["Close"]).diff().fillna(0.0)
    return pd.DataFrame({"lr": lr.to_numpy(), "stato": [""] + stato[:-1]}, index=f.index)


def mesi_persi(a: pd.DataFrame, soglia: float = 0.10) -> pd.DataFrame:
    """Months in which buy & hold rose by `soglia` or more, with the missed log return split by state."""
    per_stato = a.pivot_table(index=a.index.to_period("M"), columns="stato", values="lr", aggfunc="sum").fillna(0.0)
    per_stato = per_stato.reindex(columns=[s for s in STATI if s in per_stato.columns], fill_value=0.0)
    totale = per_stato.sum(axis=1)
    m = pd.DataFrame({"bh_%": (np.exp(totale) - 1) * 100, "in_%": (np.exp(per_stato["in"]) - 1) * 100})
    m["captured"] = per_stato["in"] / totale
    for st in STATI[1:]:
        if st in per_stato.columns:
            m[st] = per_stato[st] / totale  # share of the month's log rise spent in this state
    return m[m["bh_%"] >= soglia * 100].sort_values("bh_%", ascending=False)


def finestra(f: pd.DataFrame, a: pd.DataFrame, t: pd.DataFrame, da: str, a_: str) -> None:
    """One window, day by day: the close, the hours in each state, and how far the low stayed from the band."""
    sel = slice(da, a_)
    g = f.loc[sel]
    banda = g["Lower_Band"].shift(1)
    distanza = (g["Low"] - banda) / g["ATR"].shift(1)  # in ATR: how far the low stayed above the band
    giorni = pd.DataFrame(
        {
            "close": g["Close"].resample("1D").last(),
            "day_%": (g["Close"].resample("1D").last() / g["Open"].resample("1D").first() - 1) * 100,
            "min_low_vs_band_atr": distanza.resample("1D").min(),
            "low_vs_kama_atr": ((g["Low"] - g["KAMA"].shift(1)) / g["ATR"].shift(1)).resample("1D").min(),
        }
    )
    ore = a.loc[sel].groupby([a.loc[sel].index.floor("1D"), "stato"]).size().unstack(fill_value=0) / 4
    print(giorni.join(ore).round(2).to_string())
    dentro = t[
        (t["tempo_uscita"] >= pd.Timestamp(da) - pd.Timedelta(days=3)) & (t["tempo_entrata"] <= pd.Timestamp(a_))
    ]
    print(dentro[["tempo_entrata", "prezzo_entrata", "tempo_uscita", "prezzo_uscita", "motivo_uscita"]].to_string())


def missed(candele, giornaliere) -> None:
    f, seg, regime = preparati(candele, giornaliere)
    a = attribuzione(f, seg, regime)
    m = mesi_persi(a)
    print(f"Months with buy & hold >= +10%: {len(m)}. Share of their log rise spent in each state:")
    print(m.round(2).to_string())
    pesi = m["bh_%"].pipe(lambda x: np.log1p(x / 100))
    print("\nRise-weighted share across those months:")
    print((m.drop(columns=["bh_%", "in_%"]).mul(pesi, axis=0).sum() / pesi.sum()).round(3).to_string())
    t = percorso(f, seg, regime, Regola())
    for da, a_ in ESEMPI:
        print(f"\n=== {da} .. {a_} ===")
        finestra(f, a, t, da, a_)


# ---------------------------------------------------------------------------------------------
# --flags: higher-timeframe trend flags, and whether a rise they mark goes on
# ---------------------------------------------------------------------------------------------


def bandiere_giornaliere(d: pd.DataFrame) -> pd.DataFrame:
    """Three trend flags on the daily bar, each decided at that bar's close.

    - `turtle`: on at a close at the 20-day high, off at a close at the 10-day low (Donchian 20/10);
    - `stack`: close > EMA20 > EMA50, EMA20 rising, ADX(14) > 25 (an established, strong trend);
    - `tsmom`: the close above the close 28 days earlier (time-series momentum).
    """
    from cryptofarm.trading.indicators_extra import ExtraCache

    c = d["Close"]
    alto, basso = c.rolling(20).max(), c.rolling(10).min()
    turtle = np.zeros(len(c), dtype=bool)
    stato = False
    for i, (x, hi, lo) in enumerate(zip(c.to_numpy(), alto.to_numpy(), basso.to_numpy())):
        if not stato and x >= hi:
            stato = True
        elif stato and x <= lo:
            stato = False
        turtle[i] = stato
    e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    adx = pd.Series(ExtraCache(d).adx(14), index=d.index)
    stack = (c > e20) & (e20 > e50) & (e20 > e20.shift(1)) & (adx > 25)
    tsmom = c > c.shift(28)
    return pd.DataFrame({"turtle": turtle, "stack": stack.to_numpy(), "tsmom": tsmom.to_numpy()}, index=d.index)


def allinea(giornaliere_flag: pd.DataFrame, indice: pd.DatetimeIndex) -> pd.DataFrame:
    """The flags read at each short bar's open, on the last closed daily bar (as the gate)."""
    from cryptofarm.trading.mtf import align_to_lower

    return pd.DataFrame(
        {
            k: np.nan_to_num(align_to_lower(v.astype(float), giornaliere_flag.index, "1d", indice), nan=0.0) > 0.5
            for k, v in giornaliere_flag.items()
        },
        index=indice,
    )


def flags(giornaliere) -> pd.DataFrame:
    """Forward returns from the daily close, flag on against flag off, and on days a rise has begun.

    "Begun" is the trailing 5-day return above +10%: the user's case, a rise already under way. The
    question is whether the flag separates the ones that go on from the ones that stop.
    """
    d = giornaliere
    fl = bandiere_giornaliere(d)
    c = d["Close"]
    fwd = {h: c.shift(-h) / c - 1 for h in (5, 20)}
    iniziata = c / c.shift(5) - 1 > 0.10
    sopra_g = c > c.rolling(100).mean()
    righe = []
    for nome, (da, a) in PERIODI.items():
        anni = (d.index.year >= da) & (d.index.year <= a)
        for flag in fl.columns:
            on = fl[flag].to_numpy()
            for cond, maschera in (("all days", anni), ("G open", anni & sopra_g), ("rise begun", anni & iniziata)):
                r = {"period": nome, "flag": flag, "days": cond, "share_on": on[maschera].mean()}
                for h, x in fwd.items():
                    r[f"fwd{h}_on_%"] = x[maschera & on].mean() * 100
                    r[f"fwd{h}_off_%"] = x[maschera & ~on].mean() * 100
                r["n_on"] = int((maschera & on).sum())
                righe.append(r)
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------------------------
# --variants: the flags wired as ride and pullback re-entry
# ---------------------------------------------------------------------------------------------


def variants(cfg: bb.Configurazione, candele, giornaliere) -> pd.DataFrame:
    bandiere = allinea(bandiere_giornaliere(giornaliere), pd.DatetimeIndex(candele.index))
    regole = [Regola()]
    for flag in bandiere.columns:
        regole += [
            Regola(flag=flag, ride=True),
            Regola(flag=flag, pullback=True),
            Regola(flag=flag, ride=True, pullback=True),
            Regola(flag=flag, pullback=True, oltre_g=True),
            Regola(flag=flag, ride=True, pullback=True, oltre_g=True),
        ]
    righe = []
    for r in regole:
        righe.append({"rule": r.nome, **riga(misura(cfg, candele, giornaliere, r, bandiere))})
        print(f"  {r.nome} done", flush=True)
    return pd.DataFrame(righe)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for s in ("early", "missed", "flags", "variants", "selfcheck"):
        p.add_argument(f"--{s}", action="store_true")
    p.add_argument("--simbolo", default="BTCUSDT", help="the asset; the flags and G always read BTC's daily bar")
    a = p.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    if a.selfcheck:
        from scripts.atr_exit_lab import cammino_senza_deriva

        f = add_technical_indicator(
            cammino_senza_deriva(20_000, 3), con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0
        )
        seg = tb.segnali(f, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0)
        selfcheck(f, seg, None)
        print("selfcheck ok")
        return 0
    cfg = configurazione(a.simbolo)
    candele, giornaliere = bb.carica_dati(cfg)
    if a.early or a.variants or a.missed:
        selfcheck(*preparati(candele, giornaliere))  # the engine is the library's, on the real store, with G
    if a.early:
        print(early(cfg, candele, giornaliere).round(1).to_string(index=False))
    if a.missed:
        missed(candele, giornaliere)
    if a.flags:
        print(flags(giornaliere).round(2).to_string(index=False))
    if a.variants:
        print(variants(cfg, candele, giornaliere).round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
