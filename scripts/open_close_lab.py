"""Banco di «Open/Close EMA»: la media del corpo della candela, a una o piu' lunghezze.

La strategia (`strategies.open_close_ema_simulation`) e' il segnale che la vecchia «Trend Zones»
misurava per difetto: su BTC 15m 2017-2026 faceva +10.672% senza commissioni e perdeva tutto allo
0,1% per gamba, circa 0,07% lordo a operazione. La domanda qui e' una: **con il costo maker e con
un'esecuzione maker onesta, resta qualcosa?** E se si', a quale lunghezza e a quale intervallo.

Cosa e' fissato **prima** di guardare i numeri, perche' fissarlo dopo sarebbe un'altra selezione:

- **la griglia** (`GRIGLIA`): sei lunghezze singole, due coppie e tre terne, con al piu' tre regole
  di voto ciascuna. 21 configurazioni per intervallo, quattro intervalli, quindici simboli;
- **i periodi**: scelta 2018-2022, conferma 2023 -> `FINE_CONFERMA`, e **in avanti** dopo
  `FINE_CONFERMA` (2026-08-19, la fine dello store su cui sono state fatte le misure precedenti).
  Attenzione: la lunghezza 10 su BTC 15m e' gia' stata vista su tutta la storia
  (`backtest-strategie.md` §6), quindi per quella cella solo la finestra in avanti e' pulita;
- **quattro esecuzioni**, sempre tutte:
  - `lordo`: commissione zero, al close del segnale. Misura se il segnale c'e';
  - `taker`: 0,05% per gamba al close. Un ordine a mercato, che viene sempre eseguito;
  - `maker`: 0,02% per gamba, ordine limite al prezzo del segnale, eseguito solo se la barra
    dopo lo attraversa (`pnl.maker_fills`); l'ingresso mancato cade, l'uscita mancata va a mercato;
  - `maker_ripiego`: come `maker`, ma l'ingresso mancato si prende a mercato;
- **la lettura**: per configurazione, la mediana fra i simboli delle metriche a finestre contro il
  buy & hold (mese e semestre: eccesso mediano, finestre vinte, cattura di rialzi e ribassi), il
  Calmar, le operazioni l'anno e il lordo per operazione. Il buy & hold sull'intero periodo non
  c'e', di proposito: e' deciso dalla data d'inizio;
- **il controllo sul quando**: sullo scenario `lordo`, la stessa sequenza di posizioni spostata in
  blocco di un offset casuale (`CONTROLLI` estrazioni), che conserva esposizione, numero e durata
  delle operazioni. Il percentile dice se il *quando* vale piu' del caso;
- **il trasferimento**: Spearman fra il rango in scelta e quello in conferma, per intervallo. Sotto
  zero, scegliere la configurazione migliore e' peggio che prenderne una a caso, come gia' misurato
  sulla rotazione (-0,69).

    python -m scripts.open_close_lab --selfcheck                 # senza store, dati finti
    python -m scripts.open_close_lab --interval 1h               # quindici simboli, un intervallo
    python -m scripts.open_close_lab --all-intervals             # 15m, 1h, 4h, 1d
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cryptofarm.data.klines import DEFAULT_SYMBOLS, load_klines
from cryptofarm.paths import PROJECT_ROOT
from cryptofarm.trading import strategies
from cryptofarm.trading.pnl import (
    FEE_PERCENT,
    TAKER_FEE_PERCENT,
    calmar,
    drawdown,
    finestre_contro_buy_hold,
    maker_fills,
    simulate_trading_with_commisions,
    sintesi_contro_buy_hold,
)
from scripts.strategy_sweep import _bar_equity

WALLET = 100.0
INTERVALLI = ("15m", "1h", "4h", "1d")
INIZIO = "2018-01-01"
INIZIO_CONFERMA = "2023-01-01"
FINE_CONFERMA = "2026-08-19"
PERIODI = {
    "scelta": (INIZIO, INIZIO_CONFERMA),
    "conferma": (INIZIO_CONFERMA, FINE_CONFERMA),
    "avanti": (FINE_CONFERMA, None),
}
CONTROLLI = 200
OUTPUT_DIR = PROJECT_ROOT / "reports"


def _voti(k: int) -> list[tuple[int, int]]:
    """Le regole di voto di un insieme di `k` lunghezze: tutte d'accordo con uscita al primo
    dissenso, tutte d'accordo con uscita quando nessuna e' piu' al rialzo, maggioranza con uscita
    quando nessuna lo e'. Con una lunghezza sola sono la stessa regola, e resta una."""
    if k == 1:
        return [(1, 0)]
    return list(dict.fromkeys([(k, k - 1), (k, 0), ((k + 1) // 2, 0)]))


INSIEMI: tuple[tuple[int, ...], ...] = (
    (5,),
    (10,),
    (20,),
    (50,),
    (100,),
    (200,),
    (10, 50),
    (20, 100),
    (5, 20, 80),
    (10, 40, 160),
    (20, 80, 320),
)
GRIGLIA: tuple[tuple[tuple[int, ...], int, int], ...] = tuple(
    (insieme, dentro, fuori) for insieme in INSIEMI for dentro, fuori in _voti(len(insieme))
)
ESECUZIONI = ("lordo", "taker", "maker", "maker_ripiego")


def nome_configurazione(insieme: tuple[int, ...], dentro: int, fuori: int) -> str:
    return f"{'-'.join(map(str, insieme))} v{dentro}/{fuori}"


# ---------------------------------------------------------------------------------------------
# Una configurazione su un simbolo
# ---------------------------------------------------------------------------------------------


def _esegui(candele: pd.DataFrame, acquisti: list, vendite: list, esecuzione: str) -> tuple[list, dict]:
    """Le operazioni di uno scenario di esecuzione, e i conteggi del riempimento maker."""
    if esecuzione == "lordo":
        return simulate_trading_with_commisions(acquisti, vendite, WALLET, fee_percent=0.0), {}
    if esecuzione == "taker":
        return simulate_trading_with_commisions(acquisti, vendite, WALLET, fee_percent=TAKER_FEE_PERCENT), {}
    ripiego = "taker" if esecuzione == "maker_ripiego" else "skip"
    a, v, conteggi = maker_fills(candele, acquisti, vendite, entry_fallback=ripiego)
    return simulate_trading_with_commisions(a, v, WALLET, fee_percent=FEE_PERCENT), conteggi


def _posizione(indice: pd.DatetimeIndex, operazioni: list[dict]) -> np.ndarray:
    """1 sulle barre in cui si e' dentro (dall'acquisto escluso alla vendita inclusa), 0 altrove."""
    pos = np.zeros(len(indice), dtype=float)
    for op in operazioni:
        a = int(indice.searchsorted(op["Buy_Time"]))
        v = int(indice.searchsorted(op["Sell_Time"]))
        pos[a + 1 : v + 1] = 1.0
    return pos


def percentile_del_quando(closes: np.ndarray, pos: np.ndarray, controlli: int, seme: int) -> float:
    """Percentile del rendimento lordo contro la stessa posizione spostata in blocco a caso.

    Lo spostamento circolare conserva esposizione, numero e durata delle operazioni: cambia solo il
    *quando*. Rendimenti logaritmici, commissione zero: il costo sarebbe identico per costruzione.
    """
    r = np.r_[0.0, np.diff(np.log(closes))]
    vero = float((pos * r).sum())
    n = len(pos)
    if n < 10 or pos.sum() == 0:
        return float("nan")
    rng = np.random.default_rng(seme)
    spostati = np.array([(np.roll(pos, int(k)) * r).sum() for k in rng.integers(n // 10, n - n // 10, controlli)])
    return float((spostati < vero).mean() * 100)


def misura_periodo(candele: pd.DataFrame, equity: np.ndarray, operazioni: list[dict], da: str, a: str | None) -> dict:
    """Le metriche di un periodo, sulla curva calcolata sull'intera storia e ritagliata."""
    maschera = (candele.index >= da) & ((candele.index < a) if a else True)
    if maschera.sum() < 50:
        return {}
    indice = candele.index[maschera]
    curva = equity[maschera]
    closes = candele["Close"].to_numpy()[maschera]
    anni = (indice[-1] - indice[0]).total_seconds() / (365.25 * 86400)
    dentro = [op for op in operazioni if indice[0] <= op["Buy_Time"] <= indice[-1]]
    lordi = [op["Sell_Price"] / op["Buy_Price"] - 1 for op in dentro]
    riga = {
        "rendimento_%": float((curva[-1] / curva[0] - 1) * 100),
        "drawdown_%": drawdown(curva),
        "calmar": calmar(curva, indice) if anni >= 0.5 else float("nan"),
        "operazioni_anno": len(dentro) / anni if anni > 0 else float("nan"),
        "medio_per_operazione_%": float(np.mean(lordi) * 100) if lordi else float("nan"),
    }
    for etichetta, frequenza in (("mese", "MS"), ("semestre", "6MS")):
        sintesi = sintesi_contro_buy_hold(finestre_contro_buy_hold(curva, closes, indice, frequenza))
        riga.update({f"{etichetta}_{k}": v for k, v in sintesi.items()})
    return riga


def valuta_simbolo(candele: pd.DataFrame, simbolo: str, intervallo: str, controlli: int = CONTROLLI) -> list[dict]:
    """Tutta la griglia, tutte le esecuzioni e tutti i periodi su un simbolo e un intervallo."""
    righe = []
    for numero, (insieme, dentro, fuori) in enumerate(GRIGLIA):
        acquisti, vendite = strategies.open_close_ema_simulation(candele, insieme, dentro, fuori)
        for esecuzione in ESECUZIONI:
            operazioni, conteggi = _esegui(candele, acquisti, vendite, esecuzione)
            equity = _bar_equity(candele, operazioni, WALLET)
            pos = _posizione(candele.index, operazioni) if esecuzione == "lordo" else None
            for periodo, (da, a) in PERIODI.items():
                metriche = misura_periodo(candele, equity, operazioni, da, a)
                if not metriche:
                    continue
                if pos is not None:
                    maschera = (candele.index >= da) & ((candele.index < a) if a else True)
                    metriche["percentile_quando"] = percentile_del_quando(
                        candele["Close"].to_numpy()[maschera], pos[maschera], controlli, seme=numero
                    )
                    metriche["esposizione_%"] = float(pos[maschera].mean() * 100)
                righe.append(
                    {
                        "simbolo": simbolo,
                        "intervallo": intervallo,
                        "configurazione": nome_configurazione(insieme, dentro, fuori),
                        "lunghezze": len(insieme),
                        "esecuzione": esecuzione,
                        "periodo": periodo,
                        **metriche,
                        **{f"riempimento_{k}": v for k, v in conteggi.items()},
                    }
                )
    return righe


def _lavoro(argomenti: tuple[str, str, int]) -> list[dict]:
    simbolo, intervallo, controlli = argomenti
    candele = load_klines(simbolo, intervallo)
    candele = candele[candele.index >= INIZIO]
    if candele.empty:
        return []
    return valuta_simbolo(candele, simbolo, intervallo, controlli)


# ---------------------------------------------------------------------------------------------
# La lettura
# ---------------------------------------------------------------------------------------------

COLONNE_SINTESI = (
    "operazioni_anno",
    "medio_per_operazione_%",
    "calmar",
    "mese_eccesso_mediano_%",
    "mese_finestre_vinte_%",
    "semestre_finestre_vinte_%",
    "semestre_cattura_rialzi",
    "semestre_cattura_ribassi",
)


def sintesi(risultati: pd.DataFrame) -> pd.DataFrame:
    """Per intervallo, configurazione, esecuzione e periodo: la mediana fra i simboli, e quanti
    simboli chiudono il periodo in utile."""
    chiavi = ["intervallo", "configurazione", "esecuzione", "periodo"]
    colonne = [c for c in (*COLONNE_SINTESI, "percentile_quando") if c in risultati]
    tabella = risultati.groupby(chiavi)[colonne].median()
    tabella["simboli_in_utile"] = risultati.groupby(chiavi)["rendimento_%"].apply(lambda s: int((s > 0).sum()))
    tabella["simboli"] = risultati.groupby(chiavi)["simbolo"].nunique()
    return tabella.reset_index()


def trasferimento(tabella: pd.DataFrame, esecuzione: str = "maker", metrica: str = "calmar") -> pd.DataFrame:
    """Spearman fra il rango in scelta e quello in conferma, per intervallo."""
    righe = []
    for intervallo, gruppo in tabella[tabella["esecuzione"] == esecuzione].groupby("intervallo"):
        larga = gruppo.pivot(index="configurazione", columns="periodo", values=metrica)
        if {"scelta", "conferma"} <= set(larga.columns):
            coppia = larga[["scelta", "conferma"]].dropna()
            rho = coppia["scelta"].rank().corr(coppia["conferma"].rank()) if len(coppia) > 2 else float("nan")
            righe.append({"intervallo": intervallo, "esecuzione": esecuzione, "metrica": metrica, "spearman": rho})
    return pd.DataFrame(righe)


def scegli(risultati: pd.DataFrame, intervallo: str, esecuzione: str = "maker") -> str | None:
    """La configurazione scelta sul periodo di scelta, per **rango mediano fra i simboli**.

    Ogni configurazione prende il suo rango di Calmar dentro ogni simbolo (l'unico modo di sommare
    asset diversi), poi si prende la mediana dei ranghi. Mai il massimo di una griglia: e' la cella
    piu' fortunata, e su questo progetto trasferisce peggio della mediana.
    """
    parte = risultati[
        (risultati["intervallo"] == intervallo)
        & (risultati["esecuzione"] == esecuzione)
        & (risultati["periodo"] == "scelta")
    ]
    if parte.empty:
        return None
    ranghi = parte.assign(rango=parte.groupby("simbolo")["calmar"].rank(pct=True))
    mediana = ranghi.groupby("configurazione")["rango"].median()
    return str(mediana.idxmax()) if mediana.notna().any() else None


def verdetto(tabella: pd.DataFrame, intervallo: str, configurazione: str) -> dict:
    """Il criterio di `.claude/docs/open-close-ema.md` §4, letto sulla conferma con esecuzione maker."""
    riga = tabella[
        (tabella["intervallo"] == intervallo)
        & (tabella["configurazione"] == configurazione)
        & (tabella["esecuzione"] == "maker")
        & (tabella["periodo"] == "conferma")
    ]
    lordo = tabella[
        (tabella["intervallo"] == intervallo)
        & (tabella["configurazione"] == configurazione)
        & (tabella["esecuzione"] == "lordo")
        & (tabella["periodo"] == "conferma")
    ]
    if riga.empty or lordo.empty:
        return {"passa": False, "motivo": "manca la conferma"}
    r, g = riga.iloc[0], lordo.iloc[0]
    utile = r["simboli_in_utile"] >= 10
    finestre = r["semestre_finestre_vinte_%"] >= 50 or (
        r["semestre_cattura_ribassi"] <= 0.5 and r["semestre_cattura_rialzi"] >= 0.5
    )
    quando = g.get("percentile_quando", float("nan")) >= 95
    return {
        "simboli_in_utile": int(r["simboli_in_utile"]),
        "semestri_vinti_%": float(r["semestre_finestre_vinte_%"]),
        "cattura_rialzi": float(r["semestre_cattura_rialzi"]),
        "cattura_ribassi": float(r["semestre_cattura_ribassi"]),
        "percentile_quando": float(g.get("percentile_quando", float("nan"))),
        "passa": bool(utile and finestre and quando),
    }


def stampa(tabella: pd.DataFrame, risultati: pd.DataFrame | None = None) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for (intervallo, periodo), gruppo in tabella.groupby(["intervallo", "periodo"]):
        print(f"\n=== {intervallo} · {periodo} ===")
        larga = gruppo.pivot(index="configurazione", columns="esecuzione", values="calmar")
        larga["op/anno"] = gruppo[gruppo["esecuzione"] == "lordo"].set_index("configurazione")["operazioni_anno"]
        larga["quando_pct"] = (
            gruppo[gruppo["esecuzione"] == "lordo"].set_index("configurazione").get("percentile_quando")
        )
        print(larga.round(2).sort_values("maker", ascending=False).to_string())
    print("\n=== trasferimento scelta -> conferma (Calmar, esecuzione maker) ===")
    print(trasferimento(tabella).round(3).to_string(index=False))
    if risultati is not None:
        print("\n=== scelta per rango mediano sul periodo di scelta, e il criterio sulla conferma ===")
        for intervallo in sorted(tabella["intervallo"].unique()):
            scelta = scegli(risultati, intervallo)
            if scelta:
                print(f"{intervallo}: {scelta} -> {verdetto(tabella, intervallo, scelta)}")


# ---------------------------------------------------------------------------------------------
# Controllo senza store
# ---------------------------------------------------------------------------------------------


def _candele_finte(n: int, seme: int, deriva: float, inizio: str = "2018-01-01", freq: str = "4h") -> pd.DataFrame:
    rng = np.random.default_rng(seme)
    close = 100 * np.exp(np.cumsum(deriva + rng.normal(0, 0.015, n)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.006, n)) * close
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + spread,
            "Low": np.minimum(open_, close) - spread,
            "Close": close,
            "Volume": np.ones(n),
        },
        index=pd.date_range(inizio, periods=n, freq=freq, name="Open time"),
    )


def _selfcheck() -> None:
    """Quattro verifiche che girano ovunque, su un cammino casuale di nove anni di barre giornaliere."""
    candele = _candele_finte(9 * 365, seme=1, deriva=0.0003, freq="1D")
    righe = valuta_simbolo(candele, "FINTO", "1d", controlli=40)
    tabella = pd.DataFrame(righe)
    assert set(tabella["esecuzione"]) == set(ESECUZIONI)
    assert set(tabella["periodo"]) == set(PERIODI)
    assert tabella["configurazione"].nunique() == len(GRIGLIA)

    # 1. Il costo toglie: a parita' di segnali il lordo sta sopra il taker.
    lordo = tabella[(tabella["esecuzione"] == "lordo") & (tabella["periodo"] == "scelta")].set_index("configurazione")
    taker = tabella[(tabella["esecuzione"] == "taker") & (tabella["periodo"] == "scelta")].set_index("configurazione")
    assert (lordo["rendimento_%"] >= taker["rendimento_%"] - 1e-9).all()

    # 2. Su queste candele ogni limite si esegue al suo prezzo (l'open e' il close di prima e lo
    #    spread allarga sempre il minimo e il massimo oltre): il maker deve essere il lordo meno le
    #    commissioni, quindi mai sopra. Batterlo voleva dire leggere il futuro, ed e' successo.
    maker = tabella[(tabella["esecuzione"] == "maker") & (tabella["periodo"] == "scelta")].set_index("configurazione")
    assert (maker["rendimento_%"] <= lordo["rendimento_%"] + 1e-9).all()
    # Gli unici ingressi che possono cadere sono quelli sull'ultima barra: non c'e' una barra dopo.
    assert maker["riempimento_ingressi_caduti"].sum() <= len(GRIGLIA)

    # 2bis. Su candele dove il limite a volte non viene toccato, qualche ingresso cade davvero.
    stretto = candele.copy()
    stretto["Low"] = np.minimum(stretto["Open"], stretto["Close"])
    stretto["High"] = np.maximum(stretto["Open"], stretto["Close"])
    caduti = pd.DataFrame(valuta_simbolo(stretto.iloc[:1500], "STRETTO", "1d", controlli=5))
    assert caduti["riempimento_ingressi_caduti"].sum() > 0

    # 3. Su un cammino casuale il quando non vale niente: il percentile mediano sta lontano dagli estremi.
    mediano = float(lordo["percentile_quando"].median())
    assert 10 < mediano < 90, mediano

    # 4. La sintesi, il trasferimento, la scelta e il verdetto si costruiscono. Con un simbolo solo
    #    il criterio dei dieci simboli in utile non puo' passare: e' la prova che lo legge davvero.
    sint = sintesi(tabella)
    assert {"simboli_in_utile", "calmar"} <= set(sint.columns)
    trasferimento(sint)
    scelta = scegli(tabella, "1d")
    assert scelta in set(tabella["configurazione"])
    assert verdetto(sint, "1d", scelta)["passa"] is False
    print(f"selfcheck ok: {len(GRIGLIA)} configurazioni, percentile mediano del quando {mediano:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--interval", default="1h", choices=INTERVALLI)
    parser.add_argument("--all-intervals", action="store_true")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--controls", type=int, default=CONTROLLI)
    parser.add_argument("--workers", type=int, default=4)
    argomenti = parser.parse_args()
    if argomenti.selfcheck:
        _selfcheck()
        return
    intervalli = INTERVALLI if argomenti.all_intervals else (argomenti.interval,)
    lavori = [(s, i, argomenti.controls) for i in intervalli for s in argomenti.symbols]
    inizio = time.time()
    with ProcessPoolExecutor(max_workers=argomenti.workers) as pool:
        righe = [r for blocco in pool.map(_lavoro, lavori) for r in blocco]
    if not righe:
        raise SystemExit("nessuna candela: lo store e' vuoto (python -m cryptofarm.data.klines --update)")
    risultati = pd.DataFrame(righe)
    tabella = sintesi(risultati)
    suffisso = "all" if argomenti.all_intervals else argomenti.interval
    OUTPUT_DIR.mkdir(exist_ok=True)
    risultati.to_csv(OUTPUT_DIR / f"open_close_{suffisso}.csv", index=False)
    tabella.to_csv(OUTPUT_DIR / f"open_close_{suffisso}_sintesi.csv", index=False)
    stampa(tabella, risultati)
    print(f"\n{len(lavori)} lavori in {time.time() - inizio:.0f} s -> reports/open_close_{suffisso}*.csv")


if __name__ == "__main__":
    main()
