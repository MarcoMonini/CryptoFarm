"""«ATR Bands» parameter grid through the batch backtest: KAMA window × ATR window × G's mean.

The order-of-magnitude study the user asked for on 2026-12-04 (`.claude/docs/atr-param-grid.md`).
Every cell is one `batch_backtest.esegui` run, both variants, on every symbol in the store; the
multiplier and KAMA's constants stay at the baseline. Every cell of a symbol starts on the same bar
(`--since`, a fixed warm-up), so their buy & hold is the same and the cells can be ranked against
each other inside a symbol.

    python -m scripts.atr_param_grid                       # the grid, then the report
    python -m scripts.atr_param_grid --symbol BTCUSDT ETHUSDT
    python -m scripts.atr_param_grid --report reports/atr_param_grid/<run>   # re-read a saved run
    python -m scripts.atr_param_grid --selfcheck           # without the store
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cryptofarm import paths
from cryptofarm.trading import batch_backtest as bb

CELLA = ["kama_window", "atr_window", "gate_media"]
PERIODI = {"tutto": (None, None), "2018-2020": (None, 2020), "2021-2026": (2021, None)}


def argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--symbol", nargs="+", default=None, help="default: every symbol in the store")
    p.add_argument("--interval", default="15m")
    p.add_argument("--months", nargs="+", type=int, default=[1, 3])
    p.add_argument("--kama", nargs="+", type=int, default=[32, 96, 288])
    p.add_argument("--atr", nargs="+", type=int, default=[8, 32, 96])
    p.add_argument("--gate", nargs="+", type=int, default=[50, 100, 200])
    # 2018-04-01: the first quarter on which G's 200-day mean exists on BTC (2018-03-05), so no gate
    # cell is flat by construction while its mean cannot speak (`batch-backtest.md` §2 rule 5).
    p.add_argument("--since", default="2018-04-01")
    p.add_argument("--controls", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--output", default=None)
    p.add_argument("--report", default=None, help="only re-read a saved run and print its report")
    p.add_argument("--selfcheck", action="store_true")
    return p.parse_args(argv)


def _simbolo(simbolo: str, a: argparse.Namespace, store: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every cell on one symbol. The warm-up is the grid's longest, so every cell starts on one bar."""
    riscaldamento = 3 * max(a.kama + a.atr)
    base = bb.Configurazione(
        simbolo=simbolo,
        intervallo=a.interval,
        inizio=a.since,
        durate=tuple(a.months),
        controlli=a.controls,
        riscaldamento=riscaldamento,
        stop=None,  # the grid of 2026-12-04 ran before the defensive stop existed: keep it reproducible
        turtle=False,  # and before the Turtle hold
    )
    candele, giornaliere = bb.carica_dati(base, store)
    batch, sintesi = [], []
    for k, w, g in itertools.product(a.kama, a.atr, a.gate):
        ris = bb.esegui(bb.con(base, kama_window=k, atr_window=w, gate_media=g), candele, giornaliere)
        cella = dict(simbolo=simbolo, kama_window=k, atr_window=w, gate_media=g)
        batch.append(ris.batch.assign(**cella))
        sintesi.append(ris.sintesi.assign(**cella, run_da=ris.meta["run_da"]))
    return pd.concat(batch, ignore_index=True), pd.concat(sintesi, ignore_index=True)


def esegui_griglia(a: argparse.Namespace, store: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    simboli = a.symbol or bb.simboli_nello_store(store)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futuri = {s: pool.submit(_simbolo, s, a, store) for s in simboli}
        parti = []
        for s, f in futuri.items():
            parti.append(f.result())
            print(f"  {s} done", flush=True)
    return pd.concat([p[0] for p in parti], ignore_index=True), pd.concat([p[1] for p in parti], ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Reading it
# ---------------------------------------------------------------------------------------------


def _composto(r: pd.Series) -> float:
    return float((np.prod(1 + r / 100) - 1) * 100)


def metriche(batch: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, months, cell, period): both variants side by side, from the batches.

    `g_meno_atr_somma_pt` is the sum over batches of what the heatmap «ATR Bands + G minus ATR Bands»
    shows; `g_meno_atr_composto_pt` is the same difference on the chained batches.
    """
    righe = []
    chiavi = ["simbolo", "durata_mesi", *CELLA]
    for nome, (da, a) in PERIODI.items():
        parte = batch
        if da is not None:
            parte = parte[parte["anno"] >= da]
        if a is not None:
            parte = parte[parte["anno"] <= a]
        for chiave, b in parte.groupby(chiavi, sort=True):
            x = b[b["variante"] == "atr"].sort_values("numero")
            g = b[b["variante"] == "atr_g"].sort_values("numero")
            su = x["buy_hold_%"].to_numpy() > 0
            riga = dict(zip(chiavi, chiave), periodo=nome, batch=len(x), batch_rialzo=int(su.sum()))
            riga["buy_hold_%"] = _composto(x["buy_hold_%"])
            for v, d in (("atr", x), ("g", g)):
                riga[f"{v}_%"] = _composto(d["strategia_%"])
                riga[f"{v}_vinti_%"] = d["vinto"].mean() * 100
                riga[f"{v}_vinti_rialzo_%"] = d["vinto"].to_numpy()[su].mean() * 100 if su.any() else np.nan
                riga[f"{v}_vinti_ribasso_%"] = d["vinto"].to_numpy()[~su].mean() * 100 if (~su).any() else np.nan
                riga[f"{v}_cattura_rialzi"] = (
                    d["strategia_%"].to_numpy()[su].mean() / d["buy_hold_%"].to_numpy()[su].mean()
                    if su.any()
                    else np.nan
                )
                riga[f"{v}_esposizione_rialzo_%"] = d["esposizione_%"].to_numpy()[su].mean() if su.any() else np.nan
                riga[f"{v}_trade_per_batch_rialzo"] = d["n_trade"].to_numpy()[su].mean() if su.any() else np.nan
                riga[f"{v}_dd_peggiore_%"] = d["dd_strategia_%"].max()
                riga[f"{v}_trade"] = int(d["n_trade"].sum())
            diff = g["strategia_%"].to_numpy() - x["strategia_%"].to_numpy()
            riga["g_meno_atr_somma_pt"] = float(diff.sum())
            riga["g_meno_atr_composto_pt"] = riga["g_%"] - riga["atr_%"]
            riga["g_meglio_%"] = float((diff > 0).mean() * 100)
            righe.append(riga)
    m = pd.DataFrame(righe)
    # log growth against holding: the one number that ranks cells inside a symbol on equal dates
    for v in ("atr", "g"):
        m[f"{v}_log_vs_bh"] = np.log1p(m[f"{v}_%"] / 100) - np.log1p(m["buy_hold_%"] / 100)
    return m


def ranghi(m: pd.DataFrame, colonna: str) -> pd.DataFrame:
    """Percentile rank of every cell inside its own (symbol, months, period): 1 = best of the grid."""
    m = m.copy()
    m[f"rango_{colonna}"] = m.groupby(["simbolo", "durata_mesi", "periodo"])[colonna].rank(pct=True)
    return m


def stabilita(m: pd.DataFrame, colonna: str, mesi: int, minimo_batch: int) -> pd.DataFrame:
    """Per symbol: Spearman between the cells' rank on 2018-2020 and on 2021-2026."""
    righe = []
    parte = m[m["durata_mesi"] == mesi]
    for s, b in parte.groupby("simbolo"):
        prima = b[b["periodo"] == "2018-2020"].set_index(CELLA)
        dopo = b[b["periodo"] == "2021-2026"].set_index(CELLA)
        if prima.empty or prima["batch"].min() < minimo_batch:
            continue
        rho = prima[colonna].rank().corr(dopo[colonna].reindex(prima.index).rank())
        righe.append({"simbolo": s, "batch_2018_2020": int(prima["batch"].min()), "spearman": rho})
    return pd.DataFrame(righe)


def rapporto(batch: pd.DataFrame, sintesi: pd.DataFrame) -> str:
    m = metriche(batch)
    for v in ("atr", "g"):
        m = ranghi(m, f"{v}_log_vs_bh")
    out = []
    p = lambda t: out.append(t)  # noqa: E731
    fmt = lambda df: df.round(2).to_string(index=False)  # noqa: E731
    simboli = sorted(m["simbolo"].unique())
    p(f"# «ATR Bands» parameter grid — {len(simboli)} symbols, {m.groupby(CELLA).ngroups} cells\n")

    tutto = m[m["periodo"] == "tutto"]
    if "BTCUSDT" in simboli:
        for mesi in sorted(m["durata_mesi"].unique()):
            b = tutto[(tutto["simbolo"] == "BTCUSDT") & (tutto["durata_mesi"] == mesi)]
            col = [
                *CELLA,
                "atr_%",
                "g_%",
                "buy_hold_%",
                "g_meno_atr_somma_pt",
                "g_meno_atr_composto_pt",
                "atr_vinti_%",
                "g_vinti_%",
                "atr_vinti_rialzo_%",
                "g_vinti_rialzo_%",
                "g_vinti_ribasso_%",
                "atr_cattura_rialzi",
                "g_cattura_rialzi",
                "atr_esposizione_rialzo_%",
                "atr_trade_per_batch_rialzo",
                "g_dd_peggiore_%",
                "atr_trade",
                "g_trade",
            ]
            p(f"## BTCUSDT, {mesi}-month batches, whole run\n")
            p(fmt(b[col].sort_values("g_%", ascending=False)) + "\n")

    for v, nome in (("atr", "ATR Bands"), ("g", "ATR Bands + G")):
        r = f"rango_{v}_log_vs_bh"
        p(f"## {nome}: median percentile rank across symbols, whole run (1 = best cell in its symbol)\n")
        q = tutto[tutto["durata_mesi"] == tutto["durata_mesi"].min()]
        tab = (
            q.groupby(CELLA)[r]
            .agg(["median", "min"])
            .join(q.groupby(CELLA)[f"{v}_log_vs_bh"].median().rename("log_vs_bh_mediano"))
            .join(
                (q.groupby(CELLA)[f"{v}_log_vs_bh"].apply(lambda s: (s > 0).mean() * 100)).rename("simboli_sopra_bh_%")
            )
        )
        p(fmt(tab.sort_values("median", ascending=False).reset_index()) + "\n")
        p("One coordinate at a time (median rank over every other cell and every symbol):\n")
        for c in CELLA:
            if v == "atr" and c == "gate_media":
                continue
            p(fmt(q.groupby(c)[r].median().reset_index()) + "\n")

    p("## G minus ATR, whole run, by gate mean (median over symbols and the other cells)\n")
    q = tutto[tutto["durata_mesi"] == tutto["durata_mesi"].min()]
    p(
        fmt(
            q.groupby("gate_media")[["g_meno_atr_somma_pt", "g_meno_atr_composto_pt", "g_meglio_%"]]
            .median()
            .reset_index()
        )
        + "\n"
    )
    p(fmt(q.groupby(["simbolo", "gate_media"])["g_meno_atr_composto_pt"].median().unstack().reset_index()) + "\n")

    for v in ("atr", "g"):
        for mesi in sorted(m["durata_mesi"].unique()):
            s = stabilita(m, f"{v}_log_vs_bh", mesi, minimo_batch=24 // mesi)
            if len(s):
                p(f"## Stability, {v}, {mesi}-month batches: Spearman of cell ranks 2018-2020 vs 2021-2026\n")
                p(fmt(s) + f"\nmedian {s['spearman'].median():.3f}\n")
    return "\n".join(out)


def salva(batch: pd.DataFrame, sintesi: pd.DataFrame, a: argparse.Namespace) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cartella = (
        Path(a.output) if a.output else paths.PROJECT_ROOT / "reports" / "atr_param_grid" / f"{a.interval}_{stamp}"
    )
    cartella.mkdir(parents=True, exist_ok=True)
    batch.to_csv(cartella / "batches.csv", index=False)
    sintesi.to_csv(cartella / "summary.csv", index=False)
    (cartella / "meta.json").write_text(json.dumps({k: v for k, v in vars(a).items()}, indent=2, default=str))
    (cartella / "report.md").write_text(rapporto(batch, sintesi))
    return cartella


def selfcheck() -> None:
    """Two cells on synthetic candles: the grid runs, every cell starts on one bar, the report reads."""
    from cryptofarm.data.klines import resample_klines

    rng = np.random.default_rng(5)
    n = 900 * 96
    c = 10_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[10_000.0, c[:-1]]
    e = np.abs(rng.normal(0, 0.002, n)) * c
    candele = pd.DataFrame(
        {"Open": o, "High": np.maximum(o, c) + e, "Low": np.minimum(o, c) - e, "Close": c, "Volume": 1.0},
        index=pd.date_range("2017-08-17", periods=n, freq="15min", name="Open time"),
    )
    a = argomenti(["--kama", "32", "96", "--atr", "32", "--gate", "50", "200", "--controls", "5"])
    original = bb.carica_dati
    bb.carica_dati = lambda cfg, store=None: (candele, resample_klines(candele, "1d"))
    try:
        batch, sintesi = _simbolo("BTCUSDT", a, None)
    finally:
        bb.carica_dati = original
    assert sintesi["run_da"].nunique() == 1, "cells start on different bars"
    m = metriche(batch)
    bh = m[m["periodo"] == "tutto"].groupby("durata_mesi")["buy_hold_%"].agg(np.ptp)
    assert (bh < 1e-9).all(), "cells of one symbol see different buy & hold"
    assert len(m[m["periodo"] == "tutto"]) == 2 * 2 * 2 * 1
    print(rapporto(batch, sintesi)[:1500])
    print("\nselfcheck ok")


def main(argv: list[str] | None = None) -> int:
    a = argomenti(argv)
    if a.selfcheck:
        selfcheck()
        return 0
    if a.report:
        cartella = Path(a.report)
        print(rapporto(pd.read_csv(cartella / "batches.csv"), pd.read_csv(cartella / "summary.csv")))
        return 0
    inizio = time.time()
    batch, sintesi = esegui_griglia(a)
    cartella = salva(batch, sintesi, a)
    print((cartella / "report.md").read_text())
    print(f"\nsaved in {cartella} ({time.time() - inizio:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
