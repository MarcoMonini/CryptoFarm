"""«ATR Bands»: G as a moving-average crossover, long and short, and the short only in the Turtle.

`.claude/docs/atr-regimes.md` §3 declared the variants and the pass criteria before the run; this
script evaluates them on the batch backtest, from 2018-03-05 for every variant (the first day BTC's
200-day mean exists), on every symbol of the store:

- **short**: a variant passes if the four conditions of `atr-short.md` §3 hold on BTC, ETH confirms
  (positive, percentile ≥ 50), and at least 8 of 15 symbols are positive;
- **long**: a crossover replaces G if it beats G on BTC and ETH in the total, in each half and in the
  median batch excess over buy & hold at 3 and 6 months, and beats G's total on at least 10 of 15.

`--diagnosi` prints the daily tables of §2.3 instead: each regime's arithmetic and log drift, and
the passive long / short through it.

    python -m scripts.atr_regime_lab
    python -m scripts.atr_regime_lab --diagnosi
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from cryptofarm.data.klines import load_klines
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading.exit_conditions import turtle_giornaliero
from scripts.atr_short_lab import CONFERMA, PRIMARIO, criterio

INIZIO = "2018-03-05"
VARIANTI = {
    "G": {},
    **{
        f"{t.upper()} {a}/{b}": dict(gate_veloce=a, gate_media=b, gate_tipo=t)
        for t in ("sma", "ema")
        for a, b in ((50, 100), (50, 200), (100, 200))
    },
}
SOLO_SHORT = {"G + Turtle": dict(solo_in_turtle=True)}


def corsa(simbolo: str, verso: str, kw: dict, controlli: int) -> bb.Risultato:
    cfg = bb.Configurazione(simbolo=simbolo, verso=verso, inizio=INIZIO, controlli=controlli, **kw)
    return bb.esegui(cfg, *bb.carica_dati(cfg))


def riga(ris: bb.Risultato) -> dict:
    k = criterio(ris)
    b = ris.batch[ris.batch["variante"] == "atr_g"]
    return {
        "total %": k["totale_%"],
        "half 1 %": k["meta_%"]["2017-2020"],
        "half 2 %": k["meta_%"]["2021-2026"],
        "median batch 3m %": k["mediana_batch_con_trade_%"][3],
        "median batch 6m %": k["mediana_batch_con_trade_%"][6],
        "median excess 3m pt": float(b[b["durata_mesi"] == 3]["eccesso_pt"].median()),
        "median excess 6m pt": float(b[b["durata_mesi"] == 6]["eccesso_pt"].median()),
        "pctl": k["percentile"],
        "max DD %": k["dd_%"],
        "trades": k["trade"],
        "c1-4": "".join("x" if k[c] else "." for c in ("c1", "c2", "c3", "c4")),
    }


def giudica_short(r: pd.DataFrame) -> pd.DataFrame:
    righe = []
    for v, parte in r.groupby("variant", sort=False):
        p = parte.set_index("symbol")
        btc, eth = p.loc[PRIMARIO], p.loc[CONFERMA]
        positivi = int((p["total %"] > 0).sum())
        passa = btc["c1-4"] == "xxxx" and eth["total %"] > 0 and eth["pctl"] >= 50 and positivi >= 8
        righe.append(
            {
                "variant": v,
                "BTC c1-4": btc["c1-4"],
                "ETH %": eth["total %"],
                "ETH pctl": eth["pctl"],
                "symbols > 0": f"{positivi}/{len(p)}",
                "PASS": passa,
            }
        )
    return pd.DataFrame(righe)


def giudica_long(r: pd.DataFrame) -> pd.DataFrame:
    g = r[r["variant"] == "G"].set_index("symbol")
    colonne = ["total %", "half 1 %", "half 2 %", "median excess 3m pt", "median excess 6m pt"]
    righe = []
    for v, parte in r[r["variant"] != "G"].groupby("variant", sort=False):
        p = parte.set_index("symbol")
        meglio = (p["total %"] > g.loc[p.index, "total %"]).sum()
        su_due = all((p.loc[s, colonne] > g.loc[s, colonne]).all() for s in (PRIMARIO, CONFERMA))
        righe.append(
            {
                "variant": v,
                "beats G on BTC and ETH in all five": su_due,
                "beats G's total": f"{int(meglio)}/{len(p)}",
                "REPLACES G": su_due and meglio >= 10,
            }
        )
    return pd.DataFrame(righe)


def diagnosi() -> None:
    btc = load_klines(PRIMARIO, "1d")["Close"]
    pronti = btc.rolling(200).count() >= 200
    regimi = {"G open": (btc > btc.rolling(100).mean()) & btc.rolling(100).mean().notna()}
    regimi["G closed"] = ~regimi["G open"]
    for t in ("sma", "ema"):
        for a, b in ((50, 100), (50, 200), (100, 200)):
            m = (lambda w: btc.rolling(w).mean()) if t == "sma" else (lambda w: btc.ewm(span=w, adjust=False).mean())
            regimi[f"{t.upper()} {a}/{b} open"] = m(a) > m(b)
            regimi[f"{t.upper()} {a}/{b} closed"] = m(a) <= m(b)
    regimi["Turtle up"] = turtle_giornaliero(btc)
    regimi["Turtle down"] = turtle_giornaliero(2 * btc.max() - btc)
    for simbolo in [PRIMARIO, CONFERMA, *[s for s in bb.simboli_nello_store() if s not in (PRIMARIO, CONFERMA)]]:
        r = load_klines(simbolo, "1d")["Close"].pct_change().shift(-1).dropna()  # signal at d, held over d+1
        righe = []
        for nome, on in regimi.items():
            x = r[(on & pronti).reindex(r.index, fill_value=False)]
            righe.append(
                {
                    "regime": nome,
                    "days %": len(x) / pronti.reindex(r.index, fill_value=False).sum() * 100,
                    "arith bp": x.mean() * 1e4,
                    "t": x.mean() / x.std() * np.sqrt(len(x)),
                    "log bp": np.log1p(x).mean() * 1e4,
                    "var/2 bp": x.var() / 2 * 1e4,
                    "long through it %": (np.prod(1 + x) - 1) * 100,
                    "short through it, daily %": (np.prod(1 - x) - 1) * 100,
                }
            )
        print(f"\n=== {simbolo}, BTC's daily regimes, from {INIZIO[:7]}, no fees")
        print(pd.DataFrame(righe).round(1).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diagnosi", action="store_true")
    p.add_argument("--simboli", nargs="+", default=None)
    p.add_argument("--controlli", type=int, default=200, help="matched-exposure shifts on BTC and ETH")
    a = p.parse_args(argv)
    pd.set_option("display.width", 250)
    if a.diagnosi:
        diagnosi()
        return 0
    simboli = a.simboli or [PRIMARIO, CONFERMA, *[s for s in bb.simboli_nello_store() if s not in (PRIMARIO, CONFERMA)]]
    for verso in bb.VERSI:
        varianti = {**VARIANTI, **(SOLO_SHORT if verso == "short" else {})}
        righe = []
        for v, kw in varianti.items():
            for s in simboli:
                controlli = a.controlli if s in (PRIMARIO, CONFERMA) else 0
                righe.append({"side": verso, "variant": v, "symbol": s, **riga(corsa(s, verso, kw, controlli))})
            print(f"  {verso} {v} done", file=sys.stderr)
        r = pd.DataFrame(righe)
        print(f"\n=================== {verso.upper()}, from {INIZIO}")
        for s in (PRIMARIO, CONFERMA):
            print(f"\n{s}:")
            print(r[r["symbol"] == s].drop(columns=["side", "symbol"]).round(2).to_string(index=False))
        print("\ncompounded total % by symbol:")
        print(r.pivot(index="symbol", columns="variant", values="total %")[list(varianti)].round(1).to_string())
        print("\nverdict:")
        print((giudica_short(r) if verso == "short" else giudica_long(r)).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
