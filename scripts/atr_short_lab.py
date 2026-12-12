"""«ATR Bands» short: the declared pass criterion, an audit of every trade, and the readings behind it.

`.claude/docs/atr-short.md` §3 declared four conditions before the first run; this script evaluates
them on the batch backtest's short side (`batch_backtest.Configurazione(verso="short")`) and prints:

- the **audit**: every trade checked on the real candles — the entry fills inside its bar at or above
  the previous bar's upper band (or at the open on a gap up), a stop covers at the open of the bar after
  a close above `KAMA + k·ATR`, a target covers at or under the previous bar's lower band, no cover at
  the band while the down-trend Turtle is on, entries of «+ G closed» only while G is closed, trades
  never overlap. A violation is printed and makes the exit code 1;
- the **criterion** for BTC, the **confirmation** for ETH, and the other symbols reported, not judged;
- for the primary symbol: the year-by-year result, what each exit reason earned, the Turtle-held
  trades, and the worst trades.

    python -m scripts.atr_short_lab                     # BTC + ETH, then the rest of the store
    python -m scripts.atr_short_lab --simboli BTCUSDT   # one symbol
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from cryptofarm.trading import batch_backtest as bb

PRIMARIO, CONFERMA = "BTCUSDT", "ETHUSDT"
META = ("2017-01-01", "2021-01-01")  # the first half ends here; the second runs to the end of the store
TOL = 1e-6


def corsa(simbolo: str, controlli: int = 200, **kw) -> bb.Risultato:
    cfg = bb.Configurazione(simbolo=simbolo, verso="short", controlli=controlli, **kw)
    return bb.esegui(cfg, *bb.carica_dati(cfg))


def audit(ris: bb.Risultato) -> list[str]:
    """Every trade of both variants against the real candles. Returns the violations, empty when clean."""
    c, cfg = ris.curve, ris.configurazione
    o, h, lo, cl = (c[x].to_numpy() for x in ("open", "high", "low", "close"))
    su, giu, stop = c["banda_su"].to_numpy(), c["banda_giu"].to_numpy(), c["stop"].to_numpy()
    g_chiuso, tartaruga = ~c["gate"].to_numpy(dtype=bool), c["turtle"].to_numpy(dtype=bool)
    errori: list[str] = []
    for variante in bb.VARIANTI:
        t = ris.trade[ris.trade["variante"] == variante].reset_index(drop=True)
        for r in t.itertuples(index=False):
            b, x, e, u, m = r.barra_entrata, r.barra_uscita, r.prezzo_entrata, r.prezzo_uscita, r.motivo_uscita
            dove = f"{variante} {r.tempo_entrata}"
            if not (
                h[b] >= su[b - 1] - TOL and abs(e - max(o[b], su[b - 1])) < TOL * e and lo[b] - TOL <= e <= h[b] + TOL
            ):
                errori.append(f"{dove}: entry {e} not the upper band {su[b - 1]} / open {o[b]} inside the bar")
            if variante == "atr_g" and not g_chiuso[b]:
                errori.append(f"{dove}: short opened with G open")
            if m == "stop":
                if not (cl[x - 1] > stop[x - 1] and abs(u - o[x]) < TOL * u):
                    errori.append(
                        f"{dove}: stop at {u} without a close above KAMA + k·ATR at {x - 1}, or not at the open"
                    )
            elif m == "obiettivo":
                if not (lo[x] <= giu[x - 1] + TOL and abs(u - min(o[x], giu[x - 1])) < TOL * u):
                    errori.append(f"{dove}: cover {u} not the lower band {giu[x - 1]} / open {o[x]}")
                if cfg.turtle and tartaruga[x]:
                    errori.append(f"{dove}: covered at the band while the down-trend Turtle was on")
            elif m == "aperta_alla_fine" and x != len(c) - 1:
                errori.append(f"{dove}: open at the end but closed at bar {x}")
            if x <= b:
                errori.append(f"{dove}: exit bar {x} not after the entry {b}")
        if len(t) > 1 and (t["barra_entrata"].to_numpy()[1:] < t["barra_uscita"].to_numpy()[:-1]).any():
            errori.append(f"{variante}: overlapping trades")
        netti = bb._netti(t, cfg.commissioni, corto=True)
        if not np.allclose(netti, t["netto_%"]):
            errori.append(f"{variante}: net per trade does not match the short's formula")
    return errori


def composto(rendimenti_pct: pd.Series) -> float:
    return float((np.prod(1 + rendimenti_pct / 100) - 1) * 100) if len(rendimenti_pct) else 0.0


def criterio(ris: bb.Risultato, variante: str = "atr_g") -> dict:
    """The four conditions of `atr-short.md` §3, with the numbers they read."""
    s = ris.sintesi.set_index(["durata_mesi", "variante"])
    b = ris.batch[ris.batch["variante"] == variante]
    tre = b[b["durata_mesi"] == 3]
    meta = pd.Timestamp(META[1])
    metà = {
        "2017-2020": composto(tre[tre["fine"] <= meta]["strategia_%"]),
        "2021-2026": composto(tre[tre["inizio"] >= meta]["strategia_%"]),
    }
    a_cavallo = tre[(tre["inizio"] < meta) & (tre["fine"] > meta)]
    mediane = {m: float(b[(b["durata_mesi"] == m) & (b["n_trade"] > 0)]["strategia_%"].median()) for m in (3, 6)}
    r = s.loc[(3, variante)]
    return {
        "totale_%": float(r["strategia_composta_%"]),
        "meta_%": metà,
        "a_cavallo": len(a_cavallo),
        "mediana_batch_con_trade_%": mediane,
        "percentile": float(r["percentile_quando"]),
        "dd_%": float(r["dd_max_%"]),
        "trade": int(r["n_trade"]),
        "esposizione_%": float(r["esposizione_%"]),
        "c1": r["strategia_composta_%"] > 0,
        "c2": all(v > 0 for v in metà.values()),
        "c3": all(v > 0 for v in mediane.values()),
        "c4": r["percentile_quando"] >= 80,
    }


def per_anno(ris: bb.Risultato, variante: str = "atr_g") -> pd.DataFrame:
    """Calendar years of the 3-month batches: short + G closed against the passive short and holding."""
    b = ris.batch[(ris.batch["durata_mesi"] == 3) & (ris.batch["variante"] == variante)]
    righe = []
    for anno, parte in b.groupby("anno"):
        t = ris.trade[(ris.trade["variante"] == variante) & ris.trade["batch_3m"].isin(parte["etichetta"])]
        righe.append(
            {
                "year": anno,
                "short + G closed %": composto(parte["strategia_%"]),
                "passive short %": composto(parte["riferimento_%"]),
                "buy & hold %": composto(parte["buy_hold_%"]),
                "G closed %": float(parte["gate_aperto_%"].mean()),
                "trades": len(t),
                "win rate %": float((t["netto_%"] > 0).mean() * 100) if len(t) else np.nan,
                "worst batch DD %": float(parte["dd_strategia_%"].max()),
            }
        )
    return pd.DataFrame(righe)


def per_motivo(ris: bb.Risultato, variante: str = "atr_g") -> pd.DataFrame:
    t = ris.trade[ris.trade["variante"] == variante]
    tieni = ris.curve["turtle"].to_numpy(dtype=bool)
    # A trade the Turtle held: the flag was on at a bar where the price reached the lower band.
    giu, minimi = ris.curve["banda_giu"].to_numpy(), ris.curve["low"].to_numpy()
    tenuti = [
        bool((tieni[b + 1 : x + 1] & (minimi[b + 1 : x + 1] <= giu[b:x])).any())
        for b, x in zip(t["barra_entrata"], t["barra_uscita"])
    ]
    t = t.assign(tenuto=tenuti)
    righe = []
    for nome, parte in [*t.groupby("motivo_uscita"), ("held by the Turtle", t[t["tenuto"]]), ("all", t)]:
        righe.append(
            {
                "exit": nome,
                "trades": len(parte),
                "win rate %": float((parte["netto_%"] > 0).mean() * 100) if len(parte) else np.nan,
                "mean net %": float(parte["netto_%"].mean()) if len(parte) else np.nan,
                "median net %": float(parte["netto_%"].median()) if len(parte) else np.nan,
                "compounded %": composto(parte["netto_%"]),
                "median bars": float(parte["barre"].median()) if len(parte) else np.nan,
                "worst %": float(parte["netto_%"].min()) if len(parte) else np.nan,
                "best %": float(parte["netto_%"].max()) if len(parte) else np.nan,
            }
        )
    return pd.DataFrame(righe)


def stampa_criterio(simbolo: str, k: dict) -> None:
    si = {True: "PASS", False: "fail"}
    print(
        f"  1. whole run {k['totale_%']:+.1f}%  {si[k['c1']]}\n"
        f"  2. halves {', '.join(f'{p} {v:+.1f}%' for p, v in k['meta_%'].items())}"
        f" ({k['a_cavallo']} batch across the cut, left out)  {si[k['c2']]}\n"
        f"  3. median batch with a trade: 3 m {k['mediana_batch_con_trade_%'][3]:+.2f}%, "
        f"6 m {k['mediana_batch_con_trade_%'][6]:+.2f}%  {si[k['c3']]}\n"
        f"  4. when percentile {k['percentile']:.1f}  {si[k['c4']]}\n"
        f"     max drawdown {k['dd_%']:.1f}% · {k['trade']} trades · exposure {k['esposizione_%']:.1f}%"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simboli", nargs="+", default=None, help="default: BTC, ETH, then the rest of the store")
    p.add_argument("--controlli", type=int, default=200)
    a = p.parse_args(argv)
    simboli = a.simboli or [PRIMARIO, CONFERMA, *[s for s in bb.simboli_nello_store() if s not in (PRIMARIO, CONFERMA)]]
    pd.set_option("display.width", 250)
    codice, riassunto = 0, []
    for simbolo in simboli:
        ris = corsa(simbolo, a.controlli)
        errori = audit(ris)
        k = criterio(ris)
        senza = criterio(ris, "atr")
        print(f"\n=== {simbolo} 15m short · {ris.meta['run_da'][:10]} → {ris.meta['run_a'][:10]}")
        print(f"  audit: {len(ris.trade)} trades checked, {len(errori)} violations")
        for e in errori[:20]:
            print("   !", e)
        codice |= bool(errori)
        if simbolo in (PRIMARIO, CONFERMA):
            print(f"  criterion ({'primary' if simbolo == PRIMARIO else 'confirmation'}), «short + G closed»:")
            stampa_criterio(simbolo, k)
        if simbolo == PRIMARIO:
            print("\n  year by year (3-month batches chained inside each year):")
            print(per_anno(ris).round(2).to_string(index=False))
            print("\n  by exit reason:")
            print(per_motivo(ris).round(2).to_string(index=False))
            peggiori = ris.trade[ris.trade["variante"] == "atr_g"].nsmallest(8, "netto_%")
            print("\n  the eight worst trades:")
            print(
                peggiori[
                    [
                        "tempo_entrata",
                        "tempo_uscita",
                        "prezzo_entrata",
                        "prezzo_uscita",
                        "motivo_uscita",
                        "netto_%",
                        "mae_%",
                        "barre",
                    ]
                ]
                .round(2)
                .to_string(index=False)
            )
        riassunto.append(
            {
                "symbol": simbolo,
                "short+G %": k["totale_%"],
                "short alone %": senza["totale_%"],
                "buy & hold %": float(
                    ris.sintesi.set_index(["durata_mesi", "variante"]).loc[(3, "atr_g"), "buy_hold_composto_%"]
                ),
                "2017-2020 %": k["meta_%"]["2017-2020"],
                "2021-2026 %": k["meta_%"]["2021-2026"],
                "median batch 3m %": k["mediana_batch_con_trade_%"][3],
                "max DD %": k["dd_%"],
                "trades": k["trade"],
                "when pctl": k["percentile"],
                "audit": "ok" if not errori else f"{len(errori)} !",
            }
        )
    print("\n=== every symbol, «short + G closed» (BTC judged, ETH confirms, the rest reported)")
    print(pd.DataFrame(riassunto).round(1).to_string(index=False))
    return codice


if __name__ == "__main__":
    sys.exit(main())
