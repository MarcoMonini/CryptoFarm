"""«ATR Bands»: the ride exit — what the discovery period says before the rule is built.

Design and declaration: `.claude/docs/atr-ride-exit.md`. This script holds the one exploration the
design rests on, on **BTCUSDT 2021-2023 only** (discovery): what happens after a target exit at the
upper band, on the baseline trades of «ATR Bands + G». Validation, the forward window, 2018-2020 and
every other symbol are not read here, and must not be until the rule is built and the cell declared.

    python -m scripts.atr_ride_lab --explore    # the ride, approximated on the baseline trades
    python -m scripts.atr_ride_lab --reentry    # sell at the band, buy back on a later close above it
    python -m scripts.atr_ride_lab --outer      # outer bands KAMA ± M·ATR: breakout entry, crash exit
    python -m scripts.atr_ride_lab --stop       # the library's defensive stop: 6 ATR against 3-6% under the entry

`--explore` approximates the ride on the baseline's own trade list: it does not move the next entry,
so path effects (a later exit delaying or removing the next trade) are not in those numbers.
`--reentry` simulates the whole path instead.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import trade_book as tb
from cryptofarm.trading.exit_conditions import gate_orso
from cryptofarm.trading.indicators import add_technical_indicator

SCOPERTA = ("2021-01-01", "2023-12-31")
MAKER, TAKER = 0.02, 0.05  # % per leg


def _discovery():
    cfg = bb.Configurazione()
    candele, giornaliere = bb.carica_dati(cfg)
    f = add_technical_indicator(
        candele, con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0, kama_pow1=2, kama_pow2=30
    )
    f = f[(f.index >= pd.Timestamp(SCOPERTA[0]) - pd.Timedelta(days=12)) & (f.index <= SCOPERTA[1] + " 23:59")]
    g = gate_orso(f.index, giornaliere, media=100)
    t = tb.costruisci(f, regime=g, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0).trades
    return f, g, t[t["tempo_entrata"] >= SCOPERTA[0]].reset_index(drop=True)


def _ride(f: pd.DataFrame, x: int, prezzo: float, m: float | str) -> float:
    """Exit price of a trailing stop started at bar `x` from `prezzo`: highest high since then minus
    m·ATR of the last closed bar, or the last closed bar's KAMA; filled at min(open, level)."""
    o, h, lo, atr, kama = (f[c].to_numpy() for c in ("Open", "High", "Low", "ATR", "KAMA"))
    cima = max(prezzo, h[x])
    for k in range(x + 1, len(f)):
        livello = kama[k - 1] if m == "kama" else cima - float(m) * atr[k - 1]
        if lo[k] <= livello:
            return float(min(o[k], livello))
        cima = max(cima, h[k])
    return float(f["Close"].iloc[-1])


def explore() -> None:
    f, g, t = _discovery()
    chiusura, superiore = f["Close"].to_numpy(), f["Upper_Band"].to_numpy()
    uscite = t["barra_uscita"].to_numpy()[:-1].astype(int)
    prezzi = t["prezzo_uscita"].to_numpy()[:-1]
    piatto = (t["prezzo_entrata"].to_numpy()[1:] / prezzi - 1) * 100
    sopra = chiusura[uscite] > superiore[uscite - 1]
    print(f"{len(uscite)} target exits, BTCUSDT {SCOPERTA[0]} → {SCOPERTA[1]}, «ATR Bands + G» baseline")
    print(
        f"next entry vs exit price: mean {piatto.mean():+.3f}%, median {np.median(piatto):+.3f}%, "
        f"higher in {np.mean(piatto > 0):.0%} of cases"
    )
    print(f"exit bar closes above the band it sold at: {sopra.mean():.0%}")

    print("\nA. breakout re-entry: rebuy at the close of an exit bar that closed above the band (taker both legs)")
    for m in (1.0, 2.0, 3.0, "kama"):
        r = np.array([(_ride(f, x, chiusura[x], m) / chiusura[x] - 1) * 100 - 2 * TAKER for x in uscite[sopra]])
        print(
            f"   m={m}: mean {r.mean():+.3f}% median {np.median(r):+.3f}% >0 {np.mean(r > 0):.0%} sum {r.sum():+.1f}%"
        )

    trimestri = f["Close"].resample("QS").agg(["first", "last"])
    su = (trimestri["last"] / trimestri["first"] - 1) > 0
    print("\nB. ride: no sell at the band, a trailing stop from there (taker instead of maker on the exit)")
    for m in (1.0, 2.0, 3.0, "kama"):
        r = np.array([(_ride(f, x, p, m) / p - 1) * 100 - (TAKER - MAKER) for x, p in zip(uscite, prezzi)])
        q = f.index[uscite].to_period("Q").start_time
        rialzo = su.reindex(q).to_numpy()
        anni = pd.Series(r).groupby(f.index[uscite].year).sum().round(1).to_dict()
        print(
            f"   m={m}: mean {r.mean():+.3f}% median {np.median(r):+.3f}% >0 {np.mean(r > 0):.0%} sum {r.sum():+.1f}%"
            f"  | rising quarters {r[rialzo].sum():+.1f}%, falling {r[~rialzo].sum():+.1f}%  | by year {anni}"
        )


# --- C. the user's re-entry: sell at the band as today, buy back if a later close is above the band ---

FINESTRE = (3, 6, 12, 24)  # bars after the target exit in which a close above the band re-enters
USCITE_RIENTRO = ("banda", 2.0, 3.0, "kama")  # how the re-entry trade ends


def _uscita_rientro(a: dict, k: int, regola) -> tuple[int, float]:
    """Exit of a re-entry bought at close[k]. "banda": the first later close back under the upper
    band, sold at that close. m: trailing stop at highest-since-entry − m·ATR[j−1]. "kama": a touch
    of KAMA[j−1]. Stops fill at min(open, level); still open at the end, marked to the last close."""
    o, h, lo, c, sup, atr, kama = (a[x] for x in ("o", "h", "lo", "c", "sup", "atr", "kama"))
    cima = c[k]
    for j in range(k + 1, len(c)):
        if regola == "banda":
            if c[j] < sup[j]:
                return j, c[j]
            continue
        livello = kama[j - 1] if regola == "kama" else cima - float(regola) * atr[j - 1]
        if lo[j] <= livello:
            return j, min(o[j], livello)
        cima = max(cima, h[j])
    return len(c) - 1, c[-1]


def percorso(f: pd.DataFrame, seg, g: np.ndarray, finestra: int, regola) -> list[tuple]:
    """The whole path, baseline and re-entries together, so a re-entry moves the next baseline trade.

    After a **target** exit at bar x, bars x+1 … x+finestra are watched: a baseline entry there wins
    (it fills inside the bar, before the close); otherwise the first close above that bar's upper band,
    with G open, buys at that close (taker: it is decided at the close). One re-entry per target exit;
    a re-entry's own exit opens no window. Rows: (entry bar, price, exit bar, price, fee in, fee out, kind).
    """
    a = {
        "o": f["Open"].to_numpy(),
        "h": f["High"].to_numpy(),
        "lo": f["Low"].to_numpy(),
        "c": f["Close"].to_numpy(),
        "sup": f["Upper_Band"].to_numpy(),
        "atr": f["ATR"].to_numpy(),
        "kama": f["KAMA"].to_numpy(),
    }
    n, c, sup = len(f), a["c"], a["sup"]
    ammessa = seg.entrata & g
    righe: list[tuple] = []
    i = 0
    while i < n:
        cand = np.flatnonzero(ammessa[i:])
        if not len(cand):
            break
        b = i + int(cand[0])
        x = int(seg.prossima_uscita[b + 1])
        if x >= n:
            righe.append((b, seg.prezzo_entrata[b], n - 1, c[-1], MAKER, TAKER, "base"))
            break
        righe.append((b, seg.prezzo_entrata[b], x, seg.prezzo_uscita[x], MAKER, MAKER, "base"))
        i = x + 1
        k = None
        for j in range(x + 1, min(x + finestra, n - 1) + 1):
            if ammessa[j]:
                break
            if g[j] and c[j] > sup[j]:
                k = j
                break
        if k is None:
            continue
        y, p = _uscita_rientro(a, k, regola)
        righe.append((k, c[k], y, p, TAKER, TAKER, "rientro"))
        i = y + 1
    return righe


def _equity(c: np.ndarray, righe: list[tuple]) -> np.ndarray:
    """Bar-level log equity of a path: flat between trades, fees on the legs."""
    r = np.zeros(len(c))
    for b, pin, y, pout, fin, fout, _ in righe:
        r[b] += np.log(c[b] / pin) + np.log(1 - fin / 100)
        if y > b:
            r[b + 1 : y] += np.diff(np.log(c[b:y]))
            r[y] += np.log(pout / c[y - 1]) + np.log(1 - fout / 100)
    return np.cumsum(r)


def _netto(riga: tuple) -> float:
    _, pin, _, pout, fin, fout, _ = riga
    return ((pout / pin) * (1 - fin / 100) * (1 - fout / 100) - 1) * 100


def _controllo(c, g, righe, rientri, rng, prove=1000) -> float:
    """Percentile of the re-entries' sum against the same number of holds, same durations, placed at
    random flat bars with G open (matched exposure): is the *when* of the trigger worth anything?"""
    occupato = np.zeros(len(c), dtype=bool)
    for b, _, y, *_ in righe:
        occupato[b : y + 1] = True
    libere = np.flatnonzero(~occupato & g)
    durate = np.array([y - k for k, _, y, *_ in rientri])
    reale = sum(_netto(r) for r in rientri)
    somme = np.empty(prove)
    for t in range(prove):
        s = rng.choice(libere[libere < len(c) - durate.max() - 1], size=len(durate))
        somme[t] = (((c[s + durate] / c[s]) * (1 - TAKER / 100) ** 2 - 1) * 100).sum()
    return float((somme < reale).mean() * 100)


def _riassunto(f: pd.DataFrame, righe: list[tuple]) -> tuple[float, float, float, float, float]:
    """Total %, bar-level max drawdown %, exposure %, and the share of rising / falling calendar months
    in which the path beat buy & hold (a fixed-window reading, not the extended batch backtest)."""
    c = f["Close"].to_numpy()
    mesi = f["Close"].resample("MS").agg(["first", "last"])
    bh = (mesi["last"] / mesi["first"] - 1).to_numpy()
    eq = _equity(c, righe)
    dd = float((1 - np.exp(eq - np.maximum.accumulate(eq))).max() * 100)
    esp = sum(y - b for b, _, y, *_ in righe) / len(c) * 100
    m = pd.Series(eq, index=f.index).resample("MS").agg(["first", "last"])
    strat = np.exp(m["last"] - m["first"].shift(1, fill_value=0.0)).to_numpy() - 1
    su = bh > 0
    return (np.exp(eq[-1]) - 1) * 100, dd, esp, np.mean(strat[su] > bh[su]) * 100, np.mean(strat[~su] > bh[~su]) * 100


def _discovery_frame():
    f, g, _ = _discovery()
    dentro = f.index >= pd.Timestamp(SCOPERTA[0])
    f, g = f[dentro], np.asarray(g, dtype=bool)[dentro]
    return f, g, tb.segnali(f, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0)


def reentry() -> None:
    f, g, seg = _discovery_frame()
    c, sup = f["Close"].to_numpy(), f["Upper_Band"].to_numpy()
    rng = np.random.default_rng(7)
    base = percorso(f, seg, g, 0, "banda")
    uscite = [y for _, _, y, _, _, fo, k in base if k == "base" and fo == MAKER]
    print(f"BTCUSDT {SCOPERTA[0]} → {SCOPERTA[1]}, «ATR Bands + G», {len(uscite)} target exits")
    print("share of target exits followed, within N bars, by a close above that bar's upper band (G open):")
    primo = []
    for x in uscite:
        hit = [j - x for j in range(x + 1, min(x + 48, len(c) - 1) + 1) if g[j] and c[j] > sup[j]]
        primo.append(hit[0] if hit else 99)
    primo = np.array(primo)
    print("   " + "  ".join(f"N={n}: {np.mean(primo <= n):.0%}" for n in (1, 2, 3, 6, 12, 24, 48)))

    t0, dd0, e0, su0, giu0 = _riassunto(f, base)
    print(
        f"\nbaseline: total {t0:+.1f}%  max DD {dd0:.1f}%  exposure {e0:.1f}%  "
        f"rising months won {su0:.0f}%  falling months won {giu0:.0f}%   (B&H {(c[-1] / c[0] - 1) * 100:+.1f}%)"
    )
    trimestre_su = (f["Close"].resample("QS").agg(["first", "last"]).pipe(lambda q: q["last"] / q["first"] - 1)) > 0
    print(
        "\n N  exit  | re-entries  false alarms  mean    median  >+2%  sum     | rising Q  falling Q | "
        "2021/2022/2023          | total    max DD  exposure  rising/falling months won | control pct"
    )
    for n in FINESTRE:
        for regola in USCITE_RIENTRO:
            righe = percorso(f, seg, g, n, regola)
            rientri = [r for r in righe if r[-1] == "rientro"]
            r = np.array([_netto(x) for x in rientri])
            quando = f.index[[x[0] for x in rientri]]
            su = trimestre_su.reindex(quando.to_period("Q").start_time).to_numpy()
            anni = pd.Series(r).groupby(quando.year).sum()
            tot, dd, esp, msu, mgiu = _riassunto(f, righe)
            pct = _controllo(c, g, righe, rientri, rng)
            print(
                f"{n:2d}  {str(regola):5s} | {len(r):5d}       {np.mean(r < 0):5.0%}       {r.mean():+.2f}%  "
                f"{np.median(r):+.2f}%  {np.mean(r > 2):3.0%}  {r.sum():+6.1f}% | {r[su].sum():+6.1f}%  "
                f"{r[~su].sum():+6.1f}%   | {'/'.join(f'{anni.get(y, 0):+.1f}' for y in (2021, 2022, 2023)):22s}"
                f" | {tot:+6.1f}%  {dd:5.1f}%  {esp:5.1f}%     {msu:3.0f}% / {mgiu:3.0f}%"
                f"                | {pct:5.1f}"
            )


# --- D. the outer bands: KAMA ± M·ATR, a breakout entry above, a crash exit and a disarm below ---

MOLTIPLICATORI_ESTERNI = (4.0, 5.0, 6.0, 8.0)
TRAILING_ROTTURA = 2.0  # ATR, the breakout trade's exit (the user's choice)


def percorso_esterno(f, seg, g, m: float, rottura: bool, crollo: bool, disarmo: bool = True) -> list[tuple]:
    """«ATR Bands + G» with the outer bands KAMA ± m·ATR of the same bar, bar by bar.

    - **breakout** (`rottura`): flat, armed, G open, and the bar closes above KAMA + m·ATR → buy at that
      close (taker). That trade ends on a trailing stop at highest-since-entry − 2·ATR[k−1], filled at
      min(open, level), taker. The band target does not apply to it, and no base entry while it runs.
    - **crash** (`crollo`): a close below KAMA − m·ATR sells any open trade at that close (taker) and
      **disarms**: no entry of either kind until a bar's high reaches KAMA[k−1]. A touch arms the
      breakout at that bar's close and base entries from the next bar.
    - the base trades are unchanged otherwise: limit entry at the previous bar's lower band (maker, G),
      target exit at the previous bar's upper band (maker), never entering on the bar of an exit.

    With both off it is the baseline trade for trade (`selfcheck_esterno`). Rows as in `percorso`, the
    kind being "base" or "rottura", with "_crollo" appended when the crash exit closed it. `disarmo`
    False keeps the crash exit and drops the wait for KAMA, to tell the two halves apart.
    """
    o, h, lo, c = (f[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    kama, atr = f["KAMA"].to_numpy(), f["ATR"].to_numpy()
    su, giu = kama + m * atr, kama - m * atr
    n = len(f)
    righe: list[tuple] = []
    pos, b, pin, fin, cima, armato = None, 0, 0.0, 0.0, 0.0, True
    for k in range(1, n):
        venduto = False
        if pos == "base" and seg.uscita[k]:
            righe.append((b, pin, k, seg.prezzo_uscita[k], fin, MAKER, "base"))
            pos, venduto = None, True
        elif pos == "rottura":
            livello = cima - TRAILING_ROTTURA * atr[k - 1]
            if lo[k] <= livello:
                righe.append((b, pin, k, min(o[k], livello), fin, TAKER, "rottura"))
                pos, venduto = None, True
            else:
                cima = max(cima, h[k])
        if pos is None and not venduto and armato and seg.entrata[k] and g[k]:
            pos, b, pin, fin = "base", k, seg.prezzo_entrata[k], MAKER
        if not armato and h[k] >= kama[k - 1]:
            armato = True
        if crollo and c[k] < giu[k]:
            if pos is not None:
                righe.append((b, pin, k, c[k], fin, TAKER, pos + "_crollo"))
                pos = None
            armato = not disarmo
        elif rottura and pos is None and armato and g[k] and c[k] > su[k]:
            pos, b, pin, fin, cima = "rottura", k, c[k], TAKER, c[k]
    if pos is not None:
        righe.append((b, pin, n - 1, c[-1], fin, TAKER, pos))
    return righe


def selfcheck_esterno(f, seg, g) -> None:
    """With both rules off the bar loop must give exactly the baseline trades of `trade_book.traccia`."""
    a = [(r[0], r[2]) for r in percorso_esterno(f, seg, g, 6.0, False, False)]
    b = [(e, x if x >= 0 else len(f) - 1) for e, x in tb.traccia(seg, g)]
    assert a == b, "the outer-band loop does not reproduce the baseline"


def outer() -> None:
    f, g, seg = _discovery_frame()
    selfcheck_esterno(f, seg, g)
    c, kama, atr = f["Close"].to_numpy(), f["KAMA"].to_numpy(), f["ATR"].to_numpy()
    rng = np.random.default_rng(7)
    t0, dd0, e0, su0, giu0 = _riassunto(f, percorso_esterno(f, seg, g, 6.0, False, False))
    print(f"BTCUSDT {SCOPERTA[0]} → {SCOPERTA[1]}, «ATR Bands + G» with the outer bands KAMA ± M·ATR")
    print(
        f"baseline: total {t0:+.1f}%  max DD {dd0:.1f}%  exposure {e0:.1f}%  rising months won {su0:.0f}%  "
        f"falling months won {giu0:.0f}%   (B&H {(c[-1] / c[0] - 1) * 100:+.1f}%)"
    )
    print("\nhow often a close lies beyond the outer band (share of bars, and of bars with G open):")
    for m in MOLTIPLICATORI_ESTERNI:
        sopra, sotto = c > kama + m * atr, c < kama - m * atr
        print(f"   M={m:.0f}: above {sopra.mean():.2%} (G open {sopra[g].mean():.2%})   below {sotto.mean():.2%}")

    print(
        "\n M  rules       | breakouts  false alarms  mean    median  >+5%  sum     2021/2022/2023        "
        "| crash exits  their net  bars disarmed | total    max DD  exposure  rising/falling months won | control"
    )
    for m in MOLTIPLICATORI_ESTERNI:
        for rottura, crollo, nome in ((True, False, "breakout"), (False, True, "crash"), (True, True, "both")):
            righe = percorso_esterno(f, seg, g, m, rottura, crollo)
            rt = [x for x in righe if x[-1].startswith("rottura")]
            cr = [x for x in righe if x[-1].endswith("_crollo")]
            tot, dd, esp, msu, mgiu = _riassunto(f, righe)
            if rt:
                r = np.array([_netto(x) for x in rt])
                anni = pd.Series(r).groupby(f.index[[x[0] for x in rt]].year).sum()
                pct = f"{_controllo(c, g, righe, rt, rng):5.1f}"
                parte = (
                    f"{len(r):5d}      {np.mean(r < 0):5.0%}        {r.mean():+.2f}%  {np.median(r):+.2f}%  "
                    f"{np.mean(r > 5):3.0%}  {r.sum():+6.1f}%  "
                    f"{'/'.join(f'{anni.get(y, 0):+.1f}' for y in (2021, 2022, 2023)):20s}"
                )
            else:
                pct, parte = "    -", f"{'-':>5s}{'':>80s}"
            disarmo = _barre_disarmate(f, m) if crollo else 0.0
            netti_cr = sum(_netto(x) for x in cr)
            print(
                f"{m:2.0f}  {nome:9s}   | {parte} | {len(cr):5d}       {netti_cr:+6.1f}%   {disarmo:5.1%}        "
                f"| {tot:+6.1f}%  {dd:5.1f}%  {esp:5.1f}%     {msu:3.0f}% / {mgiu:3.0f}%                | {pct}"
            )


def _barre_disarmate(f: pd.DataFrame, m: float) -> float:
    """Share of bars spent disarmed: from a close below KAMA − m·ATR until a high reaches KAMA[k−1]."""
    h, c = f["High"].to_numpy(), f["Close"].to_numpy()
    kama, atr = f["KAMA"].to_numpy(), f["ATR"].to_numpy()
    armato, fuori = True, 0
    for k in range(1, len(f)):
        if not armato and h[k] >= kama[k - 1]:
            armato = True
        if c[k] < kama[k] - m * atr[k]:
            armato = False
        fuori += not armato
    return fuori / len(f)


# --- E. the defensive stop as built in the library: KAMA − k·ATR against a fixed % under the entry ---

STOP_CELLE = (("atr", 6.0), ("percentuale", 3.0), ("percentuale", 4.0), ("percentuale", 5.0), ("percentuale", 6.0))


def _righe_libro(t: pd.DataFrame) -> list[tuple]:
    """A trade book's rows in `percorso`'s format, with the fee each exit pays."""
    return [
        (
            int(r.barra_entrata),
            r.prezzo_entrata,
            int(r.barra_uscita),
            r.prezzo_uscita,
            MAKER,
            MAKER if r.motivo_uscita == "obiettivo" else TAKER,
            r.motivo_uscita,
        )
        for r in t.itertuples(index=False)
    ]


def stop_lab() -> None:
    """`trade_book.costruisci(..., stop=...)`, the code the page runs, on discovery with G."""
    f, g, seg = _discovery_frame()
    c = f["Close"].to_numpy()

    def anni(righe):
        y = pd.Series(_equity(c, righe), index=f.index).resample("YS").last()
        return "/".join(f"{v:+.1f}" for v in (np.exp(y.diff().fillna(y.iloc[0])) - 1) * 100)

    print(f"BTCUSDT {SCOPERTA[0]} → {SCOPERTA[1]}, «ATR Bands + G», stop filled at the next open (taker)")
    print(" stop           | stops  their net  | total    max DD  exposure  rising/falling months won | 2021/2022/2023")
    for modo, valore in ((None, 0.0),) + STOP_CELLE:
        kw = {} if modo is None else {"stop": modo, ("stop_atr" if modo == "atr" else "stop_percent"): valore}
        t = tb.costruisci(f, seg=seg, regime=g, esecuzione="precedente", **kw).trades
        righe = _righe_libro(t)
        st = [r for r in righe if r[-1] == "stop"]
        tot, dd, esp, msu, mgiu = _riassunto(f, righe)
        nome = "none" if modo is None else (f"KAMA − {valore:g} ATR" if modo == "atr" else f"entry − {valore:g}%")
        print(
            f" {nome:14s} | {len(st):5d}  {sum(_netto(r) for r in st):+7.1f}%  | {tot:+6.1f}%  {dd:5.1f}%  {esp:5.1f}%"
            f"     {msu:3.0f}% / {mgiu:3.0f}%                | {anni(righe)}"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--explore", action="store_true", help="the discovery exploration the design rests on")
    p.add_argument("--reentry", action="store_true", help="sell at the band, re-enter on a later close above it")
    p.add_argument("--outer", action="store_true", help="the outer bands: breakout entry, crash exit, disarm")
    p.add_argument("--stop", action="store_true", help="the library's defensive stop: KAMA − k·ATR against entry − p%")
    a = p.parse_args(argv)
    if a.stop:
        stop_lab()
        return 0
    if a.outer:
        outer()
        return 0
    if a.reentry:
        reentry()
        return 0
    if a.explore:
        explore()
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
