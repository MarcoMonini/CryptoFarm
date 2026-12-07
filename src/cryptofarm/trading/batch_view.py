"""The page view «Batch backtest» of «ATR Bands»: the strategy against buy & hold, batch by batch.

Opened from the single-asset view: pick «ATR Bands» in the strategy box and switch on «Batch backtest
vs buy & hold». It reads the **local candle store** (`data/klines.py`) — never the exchange — and
shows `trading/batch_backtest.py`'s result: the summary as large numbers (trade win rate, gross per
trade, the worst and best batch), heatmaps of every batch at 3 and 6 months, each batch on the asset's
candles with its levels, trades, G and the Turtle hold, what G blocked, and every table. «ATR Bands +
G» is shown alone unless the switch at the top adds the variant without the gate. It can also open a
run saved by `scripts/atr_batch_backtest.py`.

The run starts only with the «RUN BATCH BACKTEST» button and is kept in the session: changing the
heatmap's metric or the batch on display does not recompute anything. The computation is cached
(`max_entries`, `ttl`) because its arguments come from widgets, and kept to two entries: one 15m
run over the whole store carries about 29 MB of per-bar curves and candles.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cryptofarm import paths
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import panels
from cryptofarm.trading.strategies import ATR_BANDS_EXECUTIONS

CHIAVE = "bt_"  # this view's widgets must not collide with the single-asset ones
FONTI = ("Run on the local store", "Saved run")
INTERVALLI = ("5m", "15m", "30m", "1h", "2h", "4h", "1d")
DURATE = (1, 2, 3, 4, 6, 12)
ETICHETTE_ESECUZIONE = {
    "chiusura": "Close of the signal bar",
    "banda": "Live band, recomputed inside the bar",
    "precedente": "Previous bar's band, resting limit",
}
COLORI = {"buy_hold": panels.BLU_CHIARO, "riferimento": panels.ACQUA, "atr": panels.BLU, "atr_g": panels.ARANCIO}
NOMI = {"buy_hold": "Buy & hold", "riferimento": "Buy & hold", **bb.VARIANTI}
LATI = {"long": "Long — the main strategy", "short": "Short — every rule mirrored"}
METRICHE = {
    "Excess vs the benchmark (pt)": "eccesso_pt",
    "Strategy return (%)": "strategia_%",
    "Benchmark return (%)": "riferimento_%",
    "Buy & hold return (%)": "buy_hold_%",
    "G minus ATR (pt)": "g_meno_atr",
    "Strategy max drawdown (%)": "dd_strategia_%",
}
# Orange for below zero, blue for above, dark at zero: the page's two hues (`panels`), which keep
# their distance for the common colour-vision deficiencies. Green and red stay reserved for state.
SCALA_DIVERGENTE = [
    [0.0, panels.ARANCIO_CHIARO],
    [0.25, panels.ARANCIO],
    [0.5, "#2a2e35"],
    [0.75, panels.BLU],
    [1.0, panels.BLU_CHIARO],
]
PUNTI_GRAFICO = 2500  # per curve: a 6-month batch at 15m is 17,500 bars


# --- data ---------------------------------------------------------------------------------------


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def _esegui(configurazione: dict, store_dir: str) -> bb.Risultato:
    cfg = bb.Configurazione.da_dict(configurazione)
    candele, giornaliere = bb.carica_dati(cfg, store_dir)
    return bb.esegui(cfg, candele, giornaliere)


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def _carica_run(percorso: str, modificato: float) -> bb.Risultato:
    del modificato  # in the key only: a run saved again under the same name is read again
    return bb.carica(percorso)


def _campiona(tabella: pd.DataFrame, punti: int = PUNTI_GRAFICO) -> pd.DataFrame:
    """Every k-th row and the last: enough for a line chart, light enough for the browser."""
    if len(tabella) <= punti:
        return tabella
    passo = math.ceil(len(tabella) / punti)
    return pd.concat([tabella.iloc[::passo], tabella.iloc[[-1]]])


def _tratti_chiusi(gate: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The stretches where G is closed, as (start, end) pairs."""
    chiuso = ~gate.astype(bool).to_numpy()
    if not chiuso.any():
        return []
    bordi = np.flatnonzero(np.diff(np.r_[0, chiuso.astype(int), 0]))
    indice = gate.index
    return [(indice[a], indice[min(b, len(indice) - 1)]) for a, b in zip(bordi[::2], bordi[1::2])]


def _nomi(verso: str = "long") -> dict[str, str]:
    """Curve and variant names of one side: the benchmark is buy & hold for the long, the passive
    short for the short."""
    return {"buy_hold": "Buy & hold", "riferimento": bb.RIFERIMENTO[verso].capitalize(), **bb.nomi_varianti(verso)}


def _filtro(verso: str = "long") -> str:
    """What admits the side's entries."""
    return "G closed" if verso == "short" else "G open"


def _con_differenza(batch: pd.DataFrame) -> pd.DataFrame:
    """The batch table plus `g_meno_atr`, the difference between the two variants, on the G rows."""
    b = batch.copy()
    base = b[b["variante"] == "atr"].set_index(["durata_mesi", "numero"])["strategia_%"]
    chiave = list(zip(b["durata_mesi"], b["numero"]))
    b["g_meno_atr"] = np.where(
        b["variante"] == "atr_g", b["strategia_%"].to_numpy() - base.reindex(chiave).to_numpy(), np.nan
    )
    return b


# --- figures ------------------------------------------------------------------------------------


def _nomi_periodi(mesi: int) -> list[str]:
    per_anno = 12 // mesi
    if mesi == 3:
        return [f"Q{i}" for i in range(1, 5)]
    if mesi == 6:
        return ["H1", "H2"]
    if mesi == 12:
        return ["Year"]
    return [f"{(i - 1) * mesi + 1:02d}" for i in range(1, per_anno + 1)]


def figura_heatmap(
    batch: pd.DataFrame,
    mesi: int,
    metrica: str,
    varianti_mostrate: tuple[str, ...] = ("atr_g",),
    verso: str = "long",
) -> go.Figure:
    """Every batch of one length as a year × period grid, one panel per variant shown.

    A cell marked `»` is an extended batch: it ran past its nominal end until its trade closed.
    """
    b = _con_differenza(batch)
    b = b[b["durata_mesi"] == mesi]
    nomi = _nomi(verso)
    if metrica in ("buy_hold_%", "riferimento_%"):
        varianti = ["atr"]
        titoli = [nomi["buy_hold" if metrica == "buy_hold_%" else "riferimento"]]
    elif metrica == "g_meno_atr":
        varianti = ["atr_g"]
        titoli = [f"{nomi['atr_g']} minus {nomi['atr']}"]
    else:
        varianti = list(varianti_mostrate)
        titoli = [nomi[v] for v in varianti]
    colonne = _nomi_periodi(mesi)
    anni = sorted(b["anno"].unique()) if len(b) else []
    valori = b[b["variante"].isin(varianti)][metrica].to_numpy(dtype=float)
    finiti = valori[np.isfinite(valori)]
    tetto = float(np.quantile(np.abs(finiti), 0.95)) if len(finiti) else 1.0
    tetto = tetto or 1.0
    fig = make_subplots(rows=1, cols=len(varianti), subplot_titles=titoli, horizontal_spacing=0.04, shared_yaxes=True)
    for c, variante in enumerate(varianti, start=1):
        parte = b[b["variante"] == variante]
        z = np.full((len(anni), len(colonne)), np.nan)
        testo = np.full(z.shape, "", dtype=object)
        sopra = np.full(z.shape, "", dtype=object)
        for r in parte.to_dict("records"):
            i, j = anni.index(r["anno"]), int(r["periodo"]) - 1
            v = float(r[metrica])
            z[i, j] = v
            testo[i, j] = ("" if not np.isfinite(v) else f"{v:+.1f}") + (" »" if r["esteso"] else "")
            sopra[i, j] = (
                f"<b>{r['etichetta']}</b>{' (extended)' if r['esteso'] else ''}<br>"
                f"{pd.Timestamp(r['inizio']):%Y-%m-%d %H:%M} → {pd.Timestamp(r['fine']):%Y-%m-%d %H:%M}<br>"
                f"strategy {r['strategia_%']:+.2f}% · {nomi['riferimento'].lower()} "
                f"{r.get('riferimento_%', r['buy_hold_%']):+.2f}% · buy & hold {r['buy_hold_%']:+.2f}%<br>"
                f"trades {r['n_trade']} · {_filtro(verso)} {r['gate_aperto_%']:.0f}%"
            )
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=colonne,
                y=[str(a) for a in anni],
                text=testo,
                texttemplate="%{text}",
                customdata=sopra,
                hovertemplate="%{customdata}<extra></extra>",
                colorscale=SCALA_DIVERGENTE,
                zmid=0,
                zmin=-tetto,
                zmax=tetto,
                showscale=c == len(varianti),
                xgap=2,
                ygap=2,
            ),
            row=1,
            col=c,
        )
        fig.update_yaxes(autorange="reversed", type="category", row=1, col=c)
        fig.update_xaxes(type="category", row=1, col=c)
    fig.update_layout(
        title=f"{mesi}-month batches",
        template="plotly_dark",
        height=max(260, 34 * len(anni) + 130),
        margin={"t": 80, "b": 10},
    )
    return fig


def figura_eccessi(
    batch: pd.DataFrame, mesi: int, varianti: tuple[str, ...] = ("atr_g",), verso: str = "long"
) -> go.Figure:
    """Excess over the benchmark, batch after batch, for the variants shown, against the benchmark's own
    return: buy & hold for the long, the passive short for the short."""
    b = batch[batch["durata_mesi"] == mesi]
    nomi = _nomi(verso)
    fig = go.Figure()
    base = b[b["variante"] == "atr"]
    fig.add_trace(
        go.Scatter(
            x=base["etichetta"],
            y=base["riferimento_%"],
            name=f"{nomi['riferimento']} return %",
            mode="lines+markers",
            line={"color": COLORI["buy_hold"], "dash": "dot", "width": 1.4},
        )
    )
    for variante in varianti:
        parte = b[b["variante"] == variante]
        fig.add_trace(
            go.Bar(
                x=parte["etichetta"],
                y=parte["eccesso_pt"],
                name=f"{nomi[variante]} excess pt",
                marker_color=COLORI[variante],
            )
        )
    fig.add_hline(y=0, line_color="#888", line_width=1)
    fig.update_layout(
        title=f"Excess over the {nomi['riferimento'].lower()}, {mesi}-month batches (above zero = batch won)",
        showlegend=True,
        template="plotly_dark",
        barmode="group",
        height=360,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 70, "b": 20},
    )
    return fig


def _curve_batch(ris: bb.Risultato, inizio: pd.Timestamp, fine: pd.Timestamp) -> pd.DataFrame:
    """The batch's curves rebased to 100 at its first bar: buy & hold is the close rebased."""
    tratto = ris.curve.loc[inizio:fine]
    primo = tratto.iloc[0]
    corto = ris.configurazione.verso == "short"
    return pd.DataFrame(
        {
            "buy_hold": tratto["close"] / primo["close"] * 100,
            "riferimento": bb._riferimento(tratto["close"].to_numpy(dtype=float), corto) * 100,
            "atr": tratto["equity_atr"] / primo["equity_atr"] * 100,
            "atr_g": tratto["equity_atr_g"] / primo["equity_atr_g"] * 100,
            "gate": tratto["gate"].astype(bool),
            "pos_atr": tratto["pos_atr"],
            "pos_atr_g": tratto["pos_atr_g"],
        },
        index=tratto.index,
    )


def _ricampiona(tratto: pd.DataFrame, punti: int = PUNTI_GRAFICO) -> pd.DataFrame:
    """Groups of k bars as one candle (first open, highest high, lowest low, last of the rest):
    a 6-month batch at 15m is 17,500 candles, too many for the browser."""
    if len(tratto) <= punti:
        return tratto
    k = math.ceil(len(tratto) / punti)
    regole = {c: {"open": "first", "high": "max", "low": "min"}.get(c, "last") for c in tratto.columns}
    unite = tratto.groupby(np.arange(len(tratto)) // k).agg(regole)
    unite.index = tratto.index[::k]
    return unite


USCITE = {  # exit reason → how its marker looks
    "obiettivo": ("Exit at the band", "triangle-down"),
    "stop": ("Defensive stop", "x"),
    "aperta_alla_fine": ("Still open at the end", "circle-open"),
}
# The short sells to open and buys to cover: its entry is a down triangle, its target an up one.
USCITE_SHORT = {
    "obiettivo": ("Cover at the lower band", "triangle-up"),
    "stop": ("Defensive stop", "x"),
    "aperta_alla_fine": ("Still open at the end", "circle-open"),
}


def _uscite(verso: str = "long") -> dict:
    return USCITE_SHORT if verso == "short" else USCITE


def trade_del_batch(ris: bb.Risultato, mesi: int, numero: int, variante: str) -> pd.DataFrame:
    """The trades of one variant that entered inside one batch."""
    riga = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["numero"] == numero)].iloc[0]
    t = ris.trade
    colonna = f"batch_{mesi}m"
    if not len(t) or colonna not in t:
        return t.iloc[0:0]
    return t[(t["variante"] == variante) & (t[colonna] == riga["etichetta"])]


def figura_batch(
    ris: bb.Risultato, mesi: int, numero: int, varianti: tuple[str, ...] = ("atr_g",), con_trade: bool = True
) -> go.Figure:
    """One batch: the asset's candles with KAMA, the bands and the stop level, every trade marked by
    why it closed; the capital against the benchmark; and the strips of the side's filter, the Turtle
    hold and the position. For the short the stop sits above KAMA, the Turtle is the down-trend flag,
    the filter is G closed and the benchmark is the batch's passive short (buy & hold stays drawn)."""
    verso = ris.configurazione.verso
    corto = verso == "short"
    nomi, uscite = _nomi(verso), _uscite(verso)
    righe = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["numero"] == numero)]
    base = righe[righe["variante"] == "atr"].iloc[0]
    inizio, fine = pd.Timestamp(base["inizio"]), pd.Timestamp(base["fine"])
    tratto = ris.curve.loc[inizio:fine]
    curve = _curve_batch(ris, inizio, fine)
    capitali = ("buy_hold", "riferimento", "atr", "atr_g")
    disegno = _ricampiona(tratto.assign(**{f"cap_{c}": curve[c] for c in capitali}))
    principale = varianti[-1]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.56, 0.28, 0.16], vertical_spacing=0.03)
    if "open" in disegno:  # a run saved before the candles were kept has the close only
        fig.add_trace(
            go.Candlestick(
                x=disegno.index,
                open=disegno["open"],
                high=disegno["high"],
                low=disegno["low"],
                close=disegno["close"],
                name=ris.configurazione.simbolo,
                increasing_line_color=panels.RIALZO,
                decreasing_line_color=panels.RIBASSO,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        for colonna, nome, colore, tratteggio, spessore in (
            ("kama", "KAMA", panels.ARANCIO_SCURO, None, 2.0),
            ("banda_su", "Upper band", panels.ARANCIO_CHIARO, "dash", 1.2),
            ("banda_giu", "Lower band", panels.ARANCIO_CHIARO, "dash", 1.2),
            ("stop", f"Defensive stop (KAMA {'+' if corto else '−'} k·ATR)", panels.ARANCIO_SCURO, "dot", 1.2),
        ):
            if disegno[colonna].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=disegno.index,
                        y=disegno[colonna],
                        name=nome,
                        mode="lines",
                        line={"color": colore, "dash": tratteggio, "width": spessore},
                    ),
                    row=1,
                    col=1,
                )
    else:
        fig.add_trace(
            go.Scatter(x=disegno.index, y=disegno["close"], name="Close", line={"color": panels.BLU_CHIARO}),
            row=1,
            col=1,
        )
    if con_trade:
        for variante in varianti:
            t = trade_del_batch(ris, mesi, numero, variante)
            nascosto = None if variante == principale else "legendonly"
            # A sale is red and a purchase green, whichever side opens: the short enters red, covers green.
            colore_in, colore_out = (panels.RIBASSO, panels.RIALZO) if corto else (panels.RIALZO, panels.RIBASSO)
            fig.add_trace(
                go.Scatter(
                    x=t["tempo_entrata"],
                    y=t["prezzo_entrata"],
                    name=f"{'Short entry' if corto else 'Entry'} · {nomi[variante]}",
                    mode="markers",
                    marker={
                        "symbol": "triangle-down" if corto else "triangle-up",
                        "size": 11,
                        "color": colore_in,
                        "line": {"width": 1},
                    },
                    visible=nascosto,
                ),
                row=1,
                col=1,
            )
            for motivo, (nome, simbolo) in uscite.items():
                u = t[t["motivo_uscita"] == motivo]
                if len(u):
                    fig.add_trace(
                        go.Scatter(
                            x=u["tempo_uscita"],
                            y=u["prezzo_uscita"],
                            name=f"{nome} · {nomi[variante]}",
                            mode="markers",
                            marker={"symbol": simbolo, "size": 11, "color": colore_out, "line": {"width": 1}},
                            customdata=u["netto_%"],
                            hovertemplate=f"{nome}: %{{y:,.2f}}, net %{{customdata:+.2f}}%<extra></extra>",
                            visible=nascosto,
                        ),
                        row=1,
                        col=1,
                    )
    riferimenti = ("buy_hold", "riferimento") if corto else ("buy_hold",)
    for chiave in (*riferimenti, *varianti):
        fig.add_trace(
            go.Scatter(
                x=disegno.index,
                y=disegno[f"cap_{chiave}"],
                name=f"Capital · {nomi[chiave]}",
                mode="lines",
                line={"color": COLORI[chiave], "dash": "dot" if chiave in riferimenti else None, "width": 2},
            ),
            row=2,
            col=1,
        )
    strisce = [
        ("gate", f"{_filtro(verso)}"),
        ("turtle", "Down-trend Turtle on" if corto else "Turtle on"),
        (f"pos_{principale}", "Short" if corto else "In position"),
    ]
    for k, (colonna, nome) in enumerate(strisce):
        if colonna not in disegno:
            continue
        livello = len(strisce) - 1 - k
        valori = disegno[colonna].astype(bool)
        if colonna == "gate" and corto:
            valori = ~valori  # the short's filter is G closed
        fig.add_trace(
            go.Scatter(
                x=disegno.index,
                y=valori.astype(float) * 0.7 + livello,
                name=nome,
                mode="lines",
                line={"color": (panels.BLU, panels.ACQUA, COLORI[principale])[k], "width": 1.2, "shape": "hv"},
                fill=None,
                showlegend=False,
            ),
            row=3,
            col=1,
        )
    # Shaded: where the side's filter blocks entries (G closed for the long, G open for the short).
    for a, b in _tratti_chiusi(~curve["gate"] if corto else curve["gate"]):
        fig.add_vrect(x0=a, x1=b, fillcolor=panels.RIBASSO, opacity=0.07, line_width=0, row="all", col=1)
    estesa = " — extended until its trade closed" if bool(base["esteso"]) else ""
    fig.update_layout(
        title=f"{base['etichetta']} ({mesi} months){estesa} · shaded: {'G open' if corto else 'G closed'}, "
        "no new entry",
        template="plotly_dark",
        height=820,
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 90, "b": 20},
    )
    fig.update_yaxes(title="Price", row=1, col=1)
    fig.update_yaxes(title="Capital (start = 100)", row=2, col=1)
    fig.update_yaxes(tickvals=[2.35, 1.35, 0.35], ticktext=[n for _, n in strisce], range=[-0.15, 2.9], row=3, col=1)
    return fig


def figura_tutti(ris: bb.Risultato, mesi: int, varianti: tuple[str, ...] = ("atr_g",), colonne: int = 6) -> go.Figure:
    """Small multiples: every batch of one length, the three curves rebased to 100."""
    base = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == "atr")].reset_index(drop=True)
    principale = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == varianti[-1])]
    nomi = _nomi(ris.configurazione.verso)
    eccessi = principale["eccesso_pt"].to_numpy()
    n = len(base)
    righe = max(1, math.ceil(n / colonne))
    fig = make_subplots(
        rows=righe,
        cols=colonne,
        subplot_titles=[
            f"{r['etichetta']}{' »' if r['esteso'] else ''}  {e:+.0f}pt"
            for r, e in zip(base.to_dict("records"), eccessi)
        ],
        vertical_spacing=min(0.08, 0.6 / righe),
        horizontal_spacing=0.03,
    )
    for k, r in enumerate(base.to_dict("records")):
        curve = _campiona(_curve_batch(ris, pd.Timestamp(r["inizio"]), pd.Timestamp(r["fine"])), 250)
        for chiave, tratto in (("riferimento", "dot"), *((v, None) for v in varianti)):
            fig.add_trace(
                go.Scatter(
                    x=curve.index,
                    y=curve[chiave],
                    name=nomi[chiave],
                    legendgroup=chiave,
                    showlegend=k == 0,
                    mode="lines",
                    line={
                        "color": COLORI["buy_hold" if chiave == "riferimento" else chiave],
                        "dash": tratto,
                        "width": 1.3,
                    },
                    hovertemplate=f"{nomi[chiave]} %{{y:.1f}}<extra>{r['etichetta']}</extra>",
                ),
                row=k // colonne + 1,
                col=k % colonne + 1,
            )
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font_size=10)
    fig.update_layout(
        title=f"Every {mesi}-month batch: capital rebased to 100 "
        f"(title: {nomi[varianti[-1]]} excess over the {nomi['riferimento'].lower()}, » = extended)",
        template="plotly_dark",
        height=max(300, 170 * righe + 80),
        legend={"orientation": "h", "yanchor": "top", "y": -0.02},
        margin={"t": 70, "b": 40},
    )
    return fig


def figura_intera(ris: bb.Risultato) -> go.Figure:
    """The whole run on a log scale: the chained batches are exactly these curves."""
    c = ris.curve
    disegno = _campiona(c, 4000)
    nomi = _nomi(ris.configurazione.verso)
    fig = go.Figure()
    for chiave, serie, tratto in (
        ("buy_hold", disegno["close"] / c["close"].iloc[0] * 100, "dot"),
        ("atr", disegno["equity_atr"] / c["equity_atr"].iloc[0] * 100, None),
        ("atr_g", disegno["equity_atr_g"] / c["equity_atr_g"].iloc[0] * 100, None),
    ):
        fig.add_trace(
            go.Scatter(
                x=serie.index, y=serie, name=nomi[chiave], mode="lines", line={"color": COLORI[chiave], "dash": tratto}
            )
        )
    giornaliero = c["gate"].astype(bool).resample("1D").last().dropna()
    for a, b in _tratti_chiusi(giornaliero):
        fig.add_vrect(x0=a, x1=b, fillcolor=panels.RIBASSO, opacity=0.07, line_width=0)
    fig.update_layout(
        title="Whole run, capital from 100 (log scale) · shaded: G closed"
        + (" — where the short may enter" if ris.configurazione.verso == "short" else ""),
        template="plotly_dark",
        height=420,
        yaxis={"type": "log", "tickformat": ",.0f", "title": "Capital (start = 100)"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 70, "b": 20},
    )
    return fig


def figura_g(batch: pd.DataFrame, mesi: int, verso: str = "long") -> go.Figure:
    """What the side's filter blocked, batch by batch: the compounded net of the trades the variant
    without it took while it was shut (G closed for the long, G open for the short)."""
    corto = verso == "short"
    b = batch[(batch["durata_mesi"] == mesi) & (batch["variante"] == "atr")]
    colori = np.where(b["bloccati_netto_%"] > 0, panels.BLU, panels.ARANCIO)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=b["etichetta"],
            y=b["bloccati_netto_%"].where(b["bloccati_da_g"] > 0),
            name="Net of the blocked trades % (above zero: G blocked profit)",
            marker_color=colori,
            customdata=np.c_[b["bloccati_da_g"], b["bloccati_vincenti"]],
            hovertemplate="%{x}: %{y:+.2f}%<br>%{customdata[0]} trades blocked, "
            "%{customdata[1]} winners<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=b["etichetta"],
            y=b["gate_aperto_%"],
            name=f"{_filtro(verso)}, % of the batch",
            mode="lines+markers",
            line={"color": panels.ACQUA, "width": 1.4},
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_color="#888", line_width=1)
    fig.update_layout(
        title=f"What the filter blocks ({'shorts taken while G was open' if corto else 'G'}), {mesi}-month batches",
        template="plotly_dark",
        height=340,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 70, "b": 20},
    )
    fig.update_yaxes(title="Blocked net %", secondary_y=False)
    fig.update_yaxes(title=f"{_filtro(verso)} %", range=[0, 105], secondary_y=True)
    return fig


# --- sidebar ------------------------------------------------------------------------------------


def _numero(etichetta: str, valore, minimo, massimo, passo, chiave: str, contenitore=st):
    return contenitore.number_input(
        etichetta, min_value=minimo, max_value=massimo, value=valore, step=passo, key=CHIAVE + chiave
    )


PARAMETRI_ATR = ("kama", "pow1", "pow2", "atr", "molt", "stop", "stop_k", "stop_p", "turtle")
STOP = {None: "Off", "atr": "Close under KAMA − k·ATR", "percentuale": "Close p% under the entry"}


def durata_in_calendario(barre: int, intervallo: str) -> str:
    """How much calendar `barre` bars of `intervallo` cover, for reading a window's order of magnitude."""
    minuti = barre * pd.Timedelta(intervallo.replace("m", "min")).total_seconds() / 60
    if minuti < 60:
        return f"{minuti:.0f} min"
    if minuti < 48 * 60:
        return f"{minuti / 60:.1f} h".replace(".0 h", " h")
    return f"{minuti / 1440:.1f} days".replace(".0 days", " days")


def _ripristina() -> None:
    """Back to the frozen baseline: dropping the keys makes the widgets read their default again."""
    for chiave in PARAMETRI_ATR:
        st.session_state.pop(CHIAVE + chiave, None)


def barra_laterale(simbolo_predefinito: str, intervallo_predefinito: str) -> dict:
    """The view's controls. Returns the source, and either the run's configuration or the saved run."""
    st.sidebar.header("Batch backtest")
    fonte = st.sidebar.radio("Source", FONTI, key=CHIAVE + "fonte", horizontal=True)
    if fonte == FONTI[1]:
        runs = bb.elenca_run()
        if not runs:
            st.sidebar.info(f"No saved run in `{bb.cartella_risultati()}`. Run `python -m scripts.atr_batch_backtest`.")
            return {"fonte": fonte, "run": None}
        scelta = st.sidebar.selectbox("Run", [p.name for p in runs], key=CHIAVE + "run")
        return {"fonte": fonte, "run": next(p for p in runs if p.name == scelta)}

    simboli = bb.simboli_nello_store()
    if not simboli:
        return {"fonte": fonte, "simboli": []}
    predefinito = (
        simbolo_predefinito if simbolo_predefinito in simboli else ("BTCUSDT" if "BTCUSDT" in simboli else simboli[0])
    )
    simbolo = st.sidebar.selectbox(
        "Symbol (local store)", simboli, index=simboli.index(predefinito), key=CHIAVE + "simbolo"
    )
    intervallo = st.sidebar.selectbox(
        "Interval",
        INTERVALLI,
        index=INTERVALLI.index(intervallo_predefinito) if intervallo_predefinito in INTERVALLI else 1,
        key=CHIAVE + "intervallo",
    )
    copertura = bb.copertura_store(simbolo)
    primo, ultimo = (copertura[0].date(), copertura[1].date()) if copertura else (None, None)
    col1, col2 = st.sidebar.columns(2)
    da = col1.date_input("From", value=primo, min_value=primo, max_value=ultimo, key=f"{CHIAVE}da_{simbolo}")
    a = col2.date_input("To", value=ultimo, min_value=primo, max_value=ultimo, key=f"{CHIAVE}a_{simbolo}")
    st.sidebar.caption(
        f"Store: {primo} → {ultimo}. Indicators are built on all of it, so a later start uses the candles "
        "before it as warm-up; the run starts once KAMA, ATR and G's daily mean all exist."
    )
    durate = st.sidebar.multiselect(
        "Batch lengths (months)", DURATE, default=list(bb.DURATE_PREDEFINITE), key=CHIAVE + "durate"
    )
    esecuzioni = list(ATR_BANDS_EXECUTIONS)
    esecuzione = st.sidebar.selectbox(
        "Execution",
        esecuzioni,
        index=esecuzioni.index("precedente"),
        format_func=ETICHETTE_ESECUZIONE.get,
        key=CHIAVE + "esecuzione",
    )
    verso = st.sidebar.radio(
        "Side",
        bb.VERSI,
        format_func=LATI.get,
        key=CHIAVE + "verso",
        help="Short: every rule of «ATR Bands» mirrored — short at the upper band, cover at the lower, a stop "
        "on a close above KAMA + k·ATR, the down-trend Turtle — and entries only while G is closed. Measured "
        "alone, same fees, no funding (.claude/docs/atr-short.md).",
    )
    corto = verso == "short"
    base = bb.Configurazione()
    with st.sidebar.expander("ATR Bands parameters", expanded=True):
        st.button("Reset to the baseline", key=CHIAVE + "reset", on_click=_ripristina, use_container_width=True)
        kama = _numero("KAMA window (bars)", base.kama_window, 2, 5000, 1, "kama")
        pow1 = _numero("KAMA fast constant", base.kama_pow1, 1, 50, 1, "pow1")
        pow2 = _numero("KAMA slow constant", base.kama_pow2, 2, 200, 1, "pow2")
        atr = _numero("ATR window (bars)", base.atr_window, 2, 5000, 1, "atr")
        molt = _numero("ATR multiplier", float(base.atr_multiplier), 0.1, 20.0, 0.1, "molt")
        st.caption(
            f"At {intervallo}: KAMA {int(kama)} bars = {durata_in_calendario(int(kama), intervallo)}, "
            f"ATR {int(atr)} bars = {durata_in_calendario(int(atr), intervallo)}; warm-up "
            f"{durata_in_calendario(3 * max(int(kama), int(atr)), intervallo)}. The baseline (KAMA 96, ATR 32 × 3) "
            "was frozen at 15m and is **not tuned**: the same bars cover four times the calendar at 1h."
        )
        # The short is the long rule on the reflected price: only the ATR stop is its mirror.
        scelte_stop = [s for s in STOP if not (corto and s == "percentuale")]
        stop = st.selectbox(
            "Defensive stop",
            scelte_stop,
            index=scelte_stop.index(base.stop),
            format_func=(lambda s: "Close above KAMA + k·ATR" if corto and s == "atr" else STOP[s]),
            key=f"{CHIAVE}stop_{verso}",
        )
        stop_k = (
            _numero(f"Stop: ATR {'above' if corto else 'under'} KAMA", float(base.stop_atr), 1.0, 50.0, 0.5, "stop_k")
            if stop == "atr"
            else base.stop_atr
        )
        stop_p = (
            _numero("Stop: % under the entry", float(base.stop_percent), 0.5, 50.0, 0.5, "stop_p")
            if stop == "percentuale"
            else base.stop_percent
        )
        st.caption(
            "A close above the level covers at the next open (taker); no new short until a low reaches KAMA."
            if corto
            else "A close under the level sells at the next open (taker); no entry until a high reaches KAMA."
        )
        turtle = st.checkbox(
            "Down-trend Turtle hold" if corto else "Turtle trend hold",
            value=base.turtle,
            key=CHIAVE + "turtle",
            help=(
                "While the reference's daily close is in a down-trend (on at the 20-day lowest close, off at the "
                "10-day highest) the lower band does not cover: the short rides until the stop or the first band "
                "touch after."
                if corto
                else "While the reference's daily close is in a Turtle trend (on at the 20-day high, off at the "
                "10-day low) the upper band does not sell: the trade rides until the stop or the first band "
                "touch after."
            ),
        )
    with st.sidebar.expander("Gate G, fees and control", expanded=False):
        media = _numero("G: daily mean (days)", base.gate_media, 5, 400, 5, "media")
        riferimento = st.selectbox(
            "G: reference",
            simboli,
            index=simboli.index(base.gate_riferimento) if base.gate_riferimento in simboli else 0,
            key=CHIAVE + "riferimento",
        )
        propria = st.checkbox("Custom fee", value=False, key=CHIAVE + "fee_propria")
        fee = _numero("Fee per leg %", 0.02, 0.0, 1.0, 0.01, "fee") if propria else None
        controlli = _numero("Random shifts per batch (matched exposure)", base.controlli, 0, 2000, 50, "controlli")
        st.caption(
            "Fee: maker on the band executions, taker on «Close»; a defensive stop and a trade still open at the "
            "end pay the taker fee on their exit."
        )
    try:
        cfg = bb.Configurazione(
            simbolo=simbolo,
            intervallo=intervallo,
            inizio=str(da) if da and da != primo else None,
            fine=str(a) if a and a != ultimo else None,
            durate=tuple(sorted(durate)) or bb.DURATE_PREDEFINITE,
            esecuzione=esecuzione,
            kama_window=int(kama),
            kama_pow1=int(pow1),
            kama_pow2=int(pow2),
            atr_window=int(atr),
            atr_multiplier=float(molt),
            stop=stop,
            stop_atr=float(stop_k),
            stop_percent=float(stop_p),
            turtle=bool(turtle),
            gate_media=int(media),
            gate_riferimento=riferimento,
            commissione=fee,
            controlli=int(controlli),
            verso=verso,
        )
    except ValueError as errore:
        st.sidebar.error(str(errore))
        cfg = None
    return {"fonte": fonte, "simboli": simboli, "configurazione": cfg}


# --- page ---------------------------------------------------------------------------------------


def _pct(valore, segno: bool = True, decimali: int = 1) -> str:
    if valore is None or (isinstance(valore, float) and math.isnan(valore)):
        return "—"
    return f"{valore:+,.{decimali}f}%" if segno else f"{valore:,.{decimali}f}%"


def _metriche_variante(s: pd.DataFrame, variante: str, durate: list[int], verso: str = "long") -> None:
    """The big numbers of one variant: the whole run, its trades, then each batch length. Against the
    side's benchmark: buy & hold for the long, the passive short (reopened every batch) for the short."""
    presenti = [m for m in durate if (m, variante) in s.index]
    if not presenti:
        return
    r = s.loc[(presenti[0], variante)]  # run and trades do not depend on the batch length
    rif = bb.RIFERIMENTO[verso]
    st.markdown(f"#### {_nomi(verso)[variante]}")
    c = st.columns(5)
    if verso == "short":  # the passive short is reopened every batch, so its total depends on the length
        sotto = " · ".join(
            f"{m} m {_pct(s.loc[(m, variante)].get('riferimento_composto_%'), decimali=0)}" for m in presenti
        )
        sotto = f"{rif} {sotto} · buy & hold {_pct(r['buy_hold_composto_%'], decimali=0)}"
    else:
        sotto = f"{rif} {_pct(r['buy_hold_composto_%'], decimali=0)}"
    c[0].metric("Strategy, whole run", _pct(r["strategia_composta_%"], decimali=0), sotto, delta_color="off")
    c[1].metric(
        "Max drawdown",
        _pct(r["dd_max_%"], segno=False),
        f"{rif} {_pct(r.get('dd_riferimento_%', r.get('dd_buy_hold_%')), segno=False)}",
        delta_color="off",
    )
    c[2].metric(
        "Exposure", _pct(r["esposizione_%"], segno=False, decimali=0), "of the bars in a trade", delta_color="off"
    )
    c[3].metric(
        "When pctl",
        "—" if math.isnan(r["percentile_quando"]) else f"{r['percentile_quando']:.0f}",
        "50 = chance",
        delta_color="off",
    )
    c[4].metric(
        "Trades", f"{int(r['n_trade']):,}", f"{_pct(r.get('netto_medio_%'), decimali=2)} net each", delta_color="off"
    )
    c = st.columns(5)
    c[0].metric("Trade win rate", _pct(r["win_rate_%"], segno=False), "all trades, net > 0", delta_color="off")
    c[1].metric("Mean gross per trade", _pct(r.get("lordo_medio_%"), decimali=2), "before fees", delta_color="off")
    c[2].metric("Median gross per trade", _pct(r.get("lordo_mediano_%"), decimali=2), "before fees", delta_color="off")
    for k, mesi in enumerate(presenti[:2]):
        m = s.loc[(mesi, variante)]
        c[3 + k].metric(
            f"Batch win rate · {mesi} months",
            f"{_pct(m.get('win_rate_batch_min_%'), segno=False, decimali=0)} – "
            f"{_pct(m.get('win_rate_batch_max_%'), segno=False, decimali=0)}",
            "worst – best batch",
            delta_color="off",
        )
    for mesi in presenti:
        m = s.loc[(mesi, variante)]
        c = st.columns(5)
        c[0].metric(
            f"{mesi}-month batches won",
            _pct(m["vinti_%"], segno=False, decimali=0),
            f"{int(m['batch'])} batches, median excess {m['eccesso_mediano_pt']:+.1f} pt over the {rif}",
            delta_color="off",
        )
        c[1].metric(
            "Won in falling batches",
            _pct(m["vinti_in_ribasso_%"], segno=False, decimali=0),
            f"{int(m['batch_ribasso'])} batches",
            delta_color="off",
        )
        c[2].metric(
            "Won in rising batches",
            _pct(m["vinti_in_rialzo_%"], segno=False, decimali=0),
            f"{int(m['batch_rialzo'])} batches",
            delta_color="off",
        )
        c[3].metric(
            "Up / down capture",
            f"{m['cattura_rialzi']:.2f} / {m['cattura_ribassi']:.2f}",
            f"mean return over the {rif}'s",
            delta_color="off",
        )
        c[4].metric(
            f"Lower drawdown than the {rif}",
            _pct(m["dd_inferiore_%"], segno=False, decimali=0),
            f"of the {mesi}-month batches",
            delta_color="off",
        )


def riepilogo(ris: bb.Risultato, varianti: tuple[str, ...] = ("atr_g",)) -> None:
    cfg, meta = ris.configurazione, ris.meta
    corto = cfg.verso == "short"
    rif = bb.RIFERIMENTO[cfg.verso]
    st.subheader(f"Batch backtest — {cfg.simbolo} {cfg.intervallo}" + (" — short" if corto else ""))
    if corto:
        st.info(
            "**«ATR Bands» short, every rule mirrored** (`.claude/docs/atr-short.md`): a sell limit at the upper "
            "band, the cover at the lower band, a stop on a close above KAMA + k·ATR (no new short until a low "
            "reaches KAMA), the down-trend Turtle (on at the 20-day lowest close, off at the 10-day highest: no "
            "cover at the band while on), and entries only while G is **closed**. Same fees, no funding. "
            "Measured alone: no long trade is in it."
        )
    st.caption(
        f"{meta['run_da'][:16]} → {meta['run_a'][:16]} · {meta['barre']:,} bars · «ATR Bands» "
        f"{ETICHETTE_ESECUZIONE[cfg.esecuzione].lower()}, KAMA {cfg.kama_window} ({cfg.kama_pow1}/{cfg.kama_pow2}), "
        f"ATR {cfg.atr_window} × {cfg.atr_multiplier} · stop {bb.descrivi_stop(cfg)} · G: {cfg.gate_riferimento} "
        f"daily close above its {cfg.gate_media}-day mean{' (the short enters while it is not)' if corto else ''} · "
        f"Turtle hold {bb.descrivi_turtle(cfg) if corto else ('on' if cfg.turtle else 'off')} · "
        f"{_commissioni(meta)}" + (f" · saved in `{ris.cartella}`" if ris.cartella else "")
    )
    if not meta.get("gate_disponibile", True):
        st.warning(
            f"No {cfg.gate_riferimento} daily candles in the store: G cannot decide, so «{_nomi(cfg.verso)['atr_g']}» "
            "never trades."
        )
    s = ris.sintesi.set_index(["durata_mesi", "variante"])
    for variante in reversed(varianti):  # the main variant first
        _metriche_variante(s, variante, list(cfg.durate), cfg.verso)
    st.caption(
        "**Gains are always reinvested**: every trade goes all in with the whole account, so a trade that "
        "takes 100 to 120 leaves the next one 120 to trade with. A batch's return is that compounding inside "
        "the batch, starting from 100, and the whole run is the batches chained — the same number at 3 and "
        f"6 months. A batch is **won** when strategy − {rif} > 0, so a flat batch while the {rif} loses is "
        + (
            "won (the passive short: short at the batch's first close, covered at its last, no fee). "
            if corto
            else "won. "
        )
        + "*Batch win rate*: the trade win rate of each batch, worst and best among the batches with a "
        "trade. *Gross per trade*: exit over entry price, before fees. *When pctl*: the holds against the same "
        "holds shifted at random over the run — exposure, trade count and durations kept — so 50 is chance."
    )
    with st.expander("Full summary table", expanded=False):
        tabella = ris.sintesi[ris.sintesi["variante"].isin(varianti)]
        st.dataframe(bb.tabella_sintesi(tabella, cfg.verso).round(2), hide_index=True, use_container_width=True)


def pagina(
    text_placeholder=None,
    fig_placeholder=None,
    simbolo_predefinito: str = "BTCUSDT",
    intervallo_predefinito: str = "15m",
) -> None:
    """The whole view. The two placeholders are the single-asset view's, cleared here."""
    for segnaposto in (text_placeholder, fig_placeholder):
        if segnaposto is not None:
            segnaposto.empty()
    scelte = barra_laterale(simbolo_predefinito, intervallo_predefinito)
    ris: bb.Risultato | None = None

    if scelte["fonte"] == FONTI[1]:
        if scelte["run"] is None:
            st.info("No saved run yet: run one here with «Run on the local store», or from the command line.")
            return
        ris = _carica_run(str(scelte["run"]), scelte["run"].stat().st_mtime)
    else:
        if not scelte["simboli"]:
            st.warning(
                f"The local candle store is empty (`{paths.MARKET_DATA_DIR}`). Download it once, from August 2017: "
                "`python -m cryptofarm.data.klines --update` (all 15 default symbols) or "
                "`python -m scripts.atr_batch_backtest --update` (the symbol and BTC, then the run)."
            )
            return
        cfg = scelte["configurazione"]
        if st.sidebar.button("RUN BATCH BACKTEST", type="primary", use_container_width=True, disabled=cfg is None):
            with st.spinner("Running every batch…"):
                try:
                    st.session_state[CHIAVE + "risultato"] = _esegui(cfg.come_dict(), str(paths.MARKET_DATA_DIR))
                except ValueError as errore:
                    st.error(str(errore))
                    st.session_state.pop(CHIAVE + "risultato", None)
        ris = st.session_state.get(CHIAVE + "risultato")
        if ris is None:
            st.info("Choose the period and press «RUN BATCH BACKTEST». The run reads the local store only.")
            return
        if cfg is not None and ris.configurazione != cfg:
            st.caption("The sidebar has changed since this run: press «RUN BATCH BACKTEST» to recompute.")
        if ris.cartella is None and st.sidebar.button("Save this run", use_container_width=True):
            ris.cartella = bb.salva(ris)
            st.sidebar.success(f"Saved in {ris.cartella}")

    mostra(ris)


def mostra(ris: bb.Risultato) -> None:
    """Everything a run has: summary, heatmaps, the batch charts, G, the tables."""
    verso = ris.configurazione.verso
    corto = verso == "short"
    nomi = _nomi(verso)
    senza_g = st.toggle(
        f"Show «{nomi['atr']}» without G too",
        value=False,
        key=CHIAVE + "senza_g",
        help=f"Off: only «{nomi['atr_g']}». On: the variant without the gate beside it, in the summary, the "
        "heatmaps, the excess charts and the batch.",
    )
    varianti = ("atr", "atr_g") if senza_g else ("atr_g",)
    riepilogo(ris, varianti)
    durate = list(ris.configurazione.durate)

    st.subheader("Every batch")
    etichetta = st.radio("Heatmap metric", list(METRICHE), horizontal=True, key=CHIAVE + "metrica")
    colonne = st.columns(len(durate)) if len(durate) <= 2 and not senza_g else [st.container() for _ in durate]
    for contenitore, mesi in zip(colonne, durate):
        contenitore.plotly_chart(
            figura_heatmap(ris.batch, mesi, METRICHE[etichetta], varianti, verso), use_container_width=True
        )
    st.caption(
        "» marks a batch extended past its nominal end until its open trade closed; hover a cell for the exact dates."
    )
    for mesi in durate:
        st.plotly_chart(figura_eccessi(ris.batch, mesi, varianti, verso), use_container_width=True)
    st.plotly_chart(figura_intera(ris), use_container_width=True)

    st.subheader("One batch")
    col1, col2, col3 = st.columns([1, 2, 1])
    mesi = col1.selectbox("Batch length", durate, format_func=lambda m: f"{m} months", key=CHIAVE + "mesi_dettaglio")
    elenco = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == "atr")]
    numero = int(
        col2.selectbox(
            "Batch",
            list(elenco["numero"]),
            index=len(elenco) - 1,
            format_func=lambda k: _descrivi(elenco, k, verso),
            key=f"{CHIAVE}batch_{mesi}",
        )
    )
    con_trade = col3.checkbox("Show trades", value=True, key=CHIAVE + "trade")
    dettaglio = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["numero"] == numero)]
    for variante in reversed(varianti):
        _metriche_batch(ris, dettaglio[dettaglio["variante"] == variante].iloc[0], mesi, numero, variante)
    st.plotly_chart(figura_batch(ris, mesi, numero, varianti, con_trade), use_container_width=True)
    st.caption(
        (
            "Candles, KAMA, the bands and the defensive stop level (KAMA + k·ATR) are the run's own. Short entries "
            "▼ (a sale), covers ▲ at the lower band, ✕ at the defensive stop, ○ still open at the end — hover one "
            "for its net. Below: G closed (shorts admitted), the down-trend Turtle on (no cover at the lower band) "
            "and the short. The capital panel draws the batch's passive short and buy & hold."
        )
        if corto
        else (
            "Candles, KAMA, the bands and the defensive stop level (KAMA − k·ATR) are the run's own. Entries ▲, "
            "exits ▼ at the band, ✕ at the defensive stop, ○ still open at the end — hover one for its net. "
            "Below: G open (entries admitted), the Turtle on (no sale at the upper band) and the position."
        )
    )
    with st.expander(f"Trades of this batch · {nomi[varianti[-1]]}", expanded=False):
        st.dataframe(
            _tabella_trade(trade_del_batch(ris, mesi, numero, varianti[-1]), verso),
            hide_index=True,
            use_container_width=True,
        )
    if senza_g:
        st.dataframe(_tabella_dettaglio(dettaglio, verso), hide_index=True, use_container_width=True)
    if st.checkbox(f"Show every {mesi}-month batch side by side", value=False, key=CHIAVE + "tutti"):
        st.plotly_chart(figura_tutti(ris, mesi, varianti), use_container_width=True)

    st.subheader("What the filter blocks" if corto else "What G blocks")
    for mesi in durate:
        st.plotly_chart(figura_g(ris.batch, mesi, verso), use_container_width=True)
    base = ris.sintesi[ris.sintesi["variante"] == "atr"]
    if len(base) and corto:
        r = base.iloc[0]
        st.caption(
            f"«{nomi['atr']}» took **{int(r['bloccati_da_g'])}** shorts while G was open — the ones the filter "
            f"keeps out — {int(r['bloccati_vincenti'])} of them winners, worth **{r['bloccati_netto_%']:+.2f}%** "
            "compounded. Below zero, the filter kept out losses."
        )
    elif len(base):
        r = base.iloc[0]
        st.caption(
            f"Over the run G kept the strategy out of **{int(r['bloccati_da_g'])}** of its trades, "
            f"{int(r['bloccati_vincenti'])} of them winners, worth **{r['bloccati_netto_%']:+.2f}%** compounded. "
            "Above zero, G blocked profit; below, it blocked losses. With G the trade sequence changes — an entry "
            "can fall where the strategy alone was still in a blocked trade — so «ATR + G» is re-simulated, not "
            "the strategy minus these trades."
        )

    st.subheader("Tables")
    for mesi in durate:
        with st.expander(f"{mesi}-month batches", expanded=False):
            st.dataframe(
                bb.tabella_batch(ris.batch[ris.batch["durata_mesi"] == mesi], verso).round(2),
                hide_index=True,
                use_container_width=True,
            )
    with st.expander("Trades", expanded=False):
        variante = st.radio(
            "Variant", list(bb.VARIANTI), format_func=nomi.get, horizontal=True, key=CHIAVE + "variante_trade"
        )
        st.dataframe(ris.trade[ris.trade["variante"] == variante], hide_index=True, use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.download_button("batches.csv", ris.batch.to_csv(index=False), "batches.csv", use_container_width=True)
    col2.download_button("summary.csv", ris.sintesi.to_csv(index=False), "summary.csv", use_container_width=True)
    col3.download_button("trades.csv", ris.trade.to_csv(index=False), "trades.csv", use_container_width=True)


def _metriche_batch(ris: bb.Risultato, r: pd.Series, mesi: int, numero: int, variante: str) -> None:
    """One batch of one variant as big numbers: return, trades, win rate, drawdown, per trade."""
    t = trade_del_batch(ris, mesi, numero, variante)
    lordi = t["lordo_%"] if "lordo_%" in t else pd.Series(dtype=float)
    stop = int((t["motivo_uscita"] == "stop").sum()) if len(t) else 0
    verso = ris.configurazione.verso
    rif = bb.RIFERIMENTO[verso]
    st.markdown(f"**{_nomi(verso)[variante]}** · {r['etichetta']}")
    c = st.columns(6)
    sotto = f"{rif} {_pct(r.get('riferimento_%', r['buy_hold_%']))}"
    if verso == "short":
        sotto += f" · buy & hold {_pct(r['buy_hold_%'])}"
    c[0].metric("Strategy", _pct(r["strategia_%"]), sotto, delta_color="off")
    c[1].metric(
        "Excess",
        f"{r['eccesso_pt']:+.1f} pt",
        "won" if r["vinto"] else "lost",
        delta_color="normal" if r["vinto"] else "inverse",
    )
    c[2].metric("Trades", f"{int(r['n_trade'])}", f"{stop} closed by the stop", delta_color="off")
    c[3].metric(
        "Win rate",
        _pct(r["win_rate_%"], segno=False, decimali=0),
        _fattore(r["profit_factor"]),
        delta_color="off",
    )
    c[4].metric(
        "Max drawdown",
        _pct(r["dd_strategia_%"], segno=False),
        f"{rif} {_pct(r.get('dd_riferimento_%', r['dd_buy_hold_%']), segno=False)}",
        delta_color="off",
    )
    c[5].metric(
        "Gross / net per trade",
        f"{_pct(lordi.mean() if len(lordi) else None, decimali=2)}",
        f"net {_pct(r['netto_medio_%'], decimali=2)} · exposure {r['esposizione_%']:.0f}%",
        delta_color="off",
    )


def _fattore(pf: float) -> str:
    if math.isnan(pf):
        return "no closed trade"
    return "no losing trade" if math.isinf(pf) else f"profit factor {pf:.2f}"


def _tabella_trade(t: pd.DataFrame, verso: str = "long") -> pd.DataFrame:
    corto = verso == "short"
    return pd.DataFrame(
        {
            "side": "short" if corto else "long",
            ("short at" if corto else "entry"): t["tempo_entrata"],
            "entry price": t["prezzo_entrata"],
            ("covered at" if corto else "exit"): t["tempo_uscita"],
            "exit price": t["prezzo_uscita"],
            "why it closed": t["motivo_uscita"].map({k: v[0] for k, v in _uscite(verso).items()}),
            "gross %": t["lordo_%"],
            "net %": t["netto_%"],
            "worst against %": t["mae_%"] if "mae_%" in t else np.nan,
            "best for %": t["mfe_%"] if "mfe_%" in t else np.nan,
            "bars": t["barre"] if "barre" in t else np.nan,
        }
    ).round(2)


def _commissioni(meta: dict) -> str:
    c = meta["commissioni_percento"]
    testo = f"fee {c['entrata']:.3g}% entry, {c['uscita']:.3g}% exit"
    return testo + f", {c['aperta_alla_fine']:.3g}% on a trade still open at the end"


def _descrivi(elenco: pd.DataFrame, numero: int, verso: str = "long") -> str:
    r = elenco[elenco["numero"] == numero].iloc[0]
    testo = (
        f"{r['etichetta']}  ·  {pd.Timestamp(r['inizio']):%Y-%m-%d} → {pd.Timestamp(r['fine']):%Y-%m-%d}"
        f"{'  (extended)' if r['esteso'] else ''}  ·  buy & hold {r['buy_hold_%']:+.1f}%"
    )
    return testo + (f"  ·  passive short {r['riferimento_%']:+.1f}%" if verso == "short" else "")


def _tabella_dettaglio(righe: pd.DataFrame, verso: str = "long") -> pd.DataFrame:
    rif = bb.RIFERIMENTO[verso]
    return pd.DataFrame(
        {
            "variant": righe["variante"].map(bb.nomi_varianti(verso)),
            "strategy %": righe["strategia_%"],
            f"{rif} %": righe["riferimento_%"],
            "buy & hold %": righe["buy_hold_%"],
            "excess pt": righe["eccesso_pt"],
            "won": righe["vinto"].map({True: "yes", False: "no"}),
            "max DD %": righe["dd_strategia_%"],
            f"{rif} DD %": righe["dd_riferimento_%"],
            "trades": righe["n_trade"],
            "win rate %": righe["win_rate_%"],
            "exposure %": righe["esposizione_%"],
            f"{_filtro(verso)} %": righe["gate_aperto_%"],
            "when pctl": righe["percentile_quando"],
        }
    ).round(2)
