"""The page view «Batch backtest» of «ATR Bands»: the strategy against buy & hold, batch by batch.

Opened from the single-asset view: pick «ATR Bands» in the strategy box and switch on «Batch backtest
vs buy & hold». It reads the **local candle store** (`data/klines.py`) — never the exchange — and
shows `trading/batch_backtest.py`'s result: heatmaps of every batch scanned at 3 and 6 months, the
equity of each batch against holding the asset, with and without the bear-market gate G, what G
blocked, and every table. It can also open a run saved by `scripts/atr_batch_backtest.py`.

The run starts only with the «RUN BATCH BACKTEST» button and is kept in the session: changing the
heatmap's metric or the batch on display does not recompute anything. The computation is cached
(`max_entries`, `ttl`) because its arguments come from widgets, and kept to two entries: one 15m
run over the whole store carries about 16 MB of per-bar curves.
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
COLORI = {"buy_hold": panels.BLU_CHIARO, "atr": panels.BLU, "atr_g": panels.ARANCIO}
NOMI = {"buy_hold": "Buy & hold", **bb.VARIANTI}
METRICHE = {
    "Excess vs buy & hold (pt)": "eccesso_pt",
    "Strategy return (%)": "strategia_%",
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


def figura_heatmap(batch: pd.DataFrame, mesi: int, metrica: str) -> go.Figure:
    """Every batch of one length as a year × period grid, one panel per variant.

    A cell marked `»` is an extended batch: it ran past its nominal end until its trade closed.
    """
    b = _con_differenza(batch)
    b = b[b["durata_mesi"] == mesi]
    if metrica == "buy_hold_%":
        varianti = ["atr"]
        titoli = ["Buy & hold"]
    elif metrica == "g_meno_atr":
        varianti = ["atr_g"]
        titoli = ["ATR Bands + G minus ATR Bands"]
    else:
        varianti = list(bb.VARIANTI)
        titoli = [bb.VARIANTI[v] for v in varianti]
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
                f"strategy {r['strategia_%']:+.2f}% · buy & hold {r['buy_hold_%']:+.2f}%<br>"
                f"trades {r['n_trade']} · G open {r['gate_aperto_%']:.0f}%"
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


def figura_eccessi(batch: pd.DataFrame, mesi: int) -> go.Figure:
    """Excess over buy & hold, batch after batch, both variants, against buy & hold's own return."""
    b = batch[batch["durata_mesi"] == mesi]
    fig = go.Figure()
    base = b[b["variante"] == "atr"]
    fig.add_trace(
        go.Scatter(
            x=base["etichetta"],
            y=base["buy_hold_%"],
            name="Buy & hold return %",
            mode="lines+markers",
            line={"color": COLORI["buy_hold"], "dash": "dot", "width": 1.4},
        )
    )
    for variante in bb.VARIANTI:
        parte = b[b["variante"] == variante]
        fig.add_trace(
            go.Bar(
                x=parte["etichetta"],
                y=parte["eccesso_pt"],
                name=f"{bb.VARIANTI[variante]} excess pt",
                marker_color=COLORI[variante],
            )
        )
    fig.add_hline(y=0, line_color="#888", line_width=1)
    fig.update_layout(
        title=f"Excess over buy & hold, {mesi}-month batches (above zero = batch won)",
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
    return pd.DataFrame(
        {
            "buy_hold": tratto["close"] / primo["close"] * 100,
            "atr": tratto["equity_atr"] / primo["equity_atr"] * 100,
            "atr_g": tratto["equity_atr_g"] / primo["equity_atr_g"] * 100,
            "gate": tratto["gate"].astype(bool),
            "pos_atr": tratto["pos_atr"],
            "pos_atr_g": tratto["pos_atr_g"],
        },
        index=tratto.index,
    )


def figura_batch(ris: bb.Risultato, mesi: int, numero: int, con_trade: bool = True) -> go.Figure:
    """One batch: capital of both variants against buy & hold, rebased to 100, G closed shaded."""
    righe = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["numero"] == numero)]
    base = righe[righe["variante"] == "atr"].iloc[0]
    curve = _curve_batch(ris, pd.Timestamp(base["inizio"]), pd.Timestamp(base["fine"]))
    disegno = _campiona(curve)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.04)
    for chiave, tratto, spessore in (("buy_hold", "dot", 1.8), ("atr", None, 2.4), ("atr_g", None, 2.4)):
        fig.add_trace(
            go.Scatter(
                x=disegno.index,
                y=disegno[chiave],
                name=NOMI[chiave],
                mode="lines",
                line={"color": COLORI[chiave], "dash": tratto, "width": spessore},
            ),
            row=1,
            col=1,
        )
    if con_trade and len(ris.trade):
        for variante, simbolo_in, simbolo_out in (
            ("atr", "triangle-up", "triangle-down"),
            ("atr_g", "triangle-up-open", "triangle-down-open"),
        ):
            t = ris.trade[ris.trade["variante"] == variante]
            t = t[(t["tempo_entrata"] > curve.index[0]) & (t["tempo_entrata"] <= curve.index[-1])]
            for colonna, simbolo, nome in (
                ("tempo_entrata", simbolo_in, "entries"),
                ("tempo_uscita", simbolo_out, "exits"),
            ):
                quando = pd.DatetimeIndex(t[colonna])
                quando = quando[quando.isin(curve.index)]
                fig.add_trace(
                    go.Scatter(
                        x=quando,
                        y=curve.loc[quando, variante],
                        name=f"{bb.VARIANTI[variante]} {nome}",
                        mode="markers",
                        marker={"symbol": simbolo, "size": 7, "color": COLORI[variante]},
                        visible="legendonly" if variante == "atr_g" else True,
                    ),
                    row=1,
                    col=1,
                )
    for variante, scarto in (("atr", 1.0), ("atr_g", 0.0)):
        fig.add_trace(
            go.Scatter(
                x=disegno.index,
                y=disegno[f"pos_{variante}"] * 0.8 + scarto,
                name=f"In position · {bb.VARIANTI[variante]}",
                mode="lines",
                line={"color": COLORI[variante], "width": 1, "shape": "hv"},
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    for a, b in _tratti_chiusi(curve["gate"]):
        fig.add_vrect(x0=a, x1=b, fillcolor=panels.RIBASSO, opacity=0.08, line_width=0, row="all", col=1)
    estesa = " — extended until its trade closed" if bool(base["esteso"]) else ""
    fig.update_layout(
        title=f"{base['etichetta']} ({mesi} months){estesa} · capital rebased to 100 · shaded: G closed",
        template="plotly_dark",
        height=520,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 80, "b": 20},
    )
    fig.update_yaxes(title="Capital (start = 100)", row=1, col=1)
    fig.update_yaxes(tickvals=[0.4, 1.4], ticktext=["ATR+G", "ATR"], range=[-0.1, 1.9], row=2, col=1)
    return fig


def figura_tutti(ris: bb.Risultato, mesi: int, colonne: int = 6) -> go.Figure:
    """Small multiples: every batch of one length, the three curves rebased to 100."""
    base = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == "atr")].reset_index(drop=True)
    n = len(base)
    righe = max(1, math.ceil(n / colonne))
    fig = make_subplots(
        rows=righe,
        cols=colonne,
        subplot_titles=[
            f"{r['etichetta']}{' »' if r['esteso'] else ''}  {r['eccesso_pt']:+.0f}pt" for r in base.to_dict("records")
        ],
        vertical_spacing=min(0.08, 0.6 / righe),
        horizontal_spacing=0.03,
    )
    for k, r in enumerate(base.to_dict("records")):
        curve = _campiona(_curve_batch(ris, pd.Timestamp(r["inizio"]), pd.Timestamp(r["fine"])), 250)
        for chiave, tratto in (("buy_hold", "dot"), ("atr", None), ("atr_g", None)):
            fig.add_trace(
                go.Scatter(
                    x=curve.index,
                    y=curve[chiave],
                    name=NOMI[chiave],
                    legendgroup=chiave,
                    showlegend=k == 0,
                    mode="lines",
                    line={"color": COLORI[chiave], "dash": tratto, "width": 1.3},
                    hovertemplate=f"{NOMI[chiave]} %{{y:.1f}}<extra>{r['etichetta']}</extra>",
                ),
                row=k // colonne + 1,
                col=k % colonne + 1,
            )
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font_size=10)
    fig.update_layout(
        title=f"Every {mesi}-month batch: capital rebased to 100 (title: ATR excess over buy & hold, » = extended)",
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
    fig = go.Figure()
    for chiave, serie, tratto in (
        ("buy_hold", disegno["close"] / c["close"].iloc[0] * 100, "dot"),
        ("atr", disegno["equity_atr"] / c["equity_atr"].iloc[0] * 100, None),
        ("atr_g", disegno["equity_atr_g"] / c["equity_atr_g"].iloc[0] * 100, None),
    ):
        fig.add_trace(
            go.Scatter(
                x=serie.index, y=serie, name=NOMI[chiave], mode="lines", line={"color": COLORI[chiave], "dash": tratto}
            )
        )
    giornaliero = c["gate"].astype(bool).resample("1D").last().dropna()
    for a, b in _tratti_chiusi(giornaliero):
        fig.add_vrect(x0=a, x1=b, fillcolor=panels.RIBASSO, opacity=0.07, line_width=0)
    fig.update_layout(
        title="Whole run, capital from 100 (log scale) · shaded: G closed",
        template="plotly_dark",
        height=420,
        yaxis={"type": "log", "tickformat": ",.0f", "title": "Capital (start = 100)"},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 70, "b": 20},
    )
    return fig


def figura_g(batch: pd.DataFrame, mesi: int) -> go.Figure:
    """What G blocked, batch by batch: the compounded net of the strategy's trades it kept out of."""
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
            name="G open, % of the batch",
            mode="lines+markers",
            line={"color": panels.ACQUA, "width": 1.4},
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_color="#888", line_width=1)
    fig.update_layout(
        title=f"What G blocks, {mesi}-month batches",
        template="plotly_dark",
        height=340,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 70, "b": 20},
    )
    fig.update_yaxes(title="Blocked net %", secondary_y=False)
    fig.update_yaxes(title="G open %", range=[0, 105], secondary_y=True)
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
        stop = st.selectbox(
            "Defensive stop", list(STOP), index=list(STOP).index(base.stop), format_func=STOP.get, key=CHIAVE + "stop"
        )
        stop_k = (
            _numero("Stop: ATR under KAMA", float(base.stop_atr), 1.0, 50.0, 0.5, "stop_k")
            if stop == "atr"
            else base.stop_atr
        )
        stop_p = (
            _numero("Stop: % under the entry", float(base.stop_percent), 0.5, 50.0, 0.5, "stop_p")
            if stop == "percentuale"
            else base.stop_percent
        )
        st.caption("A close under the level sells at the next open (taker); no entry until a high reaches KAMA.")
        turtle = st.checkbox(
            "Turtle trend hold",
            value=base.turtle,
            key=CHIAVE + "turtle",
            help="While the reference's daily close is in a Turtle trend (on at the 20-day high, off at the 10-day "
            "low) the upper band does not sell: the trade rides until the stop or the first band touch after.",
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
        )
    except ValueError as errore:
        st.sidebar.error(str(errore))
        cfg = None
    return {"fonte": fonte, "simboli": simboli, "configurazione": cfg}


# --- page ---------------------------------------------------------------------------------------


def riepilogo(ris: bb.Risultato) -> None:
    cfg, meta = ris.configurazione, ris.meta
    st.subheader(f"Batch backtest — {cfg.simbolo} {cfg.intervallo}")
    st.caption(
        f"{meta['run_da'][:16]} → {meta['run_a'][:16]} · {meta['barre']:,} bars · «ATR Bands» "
        f"{ETICHETTE_ESECUZIONE[cfg.esecuzione].lower()}, KAMA {cfg.kama_window} ({cfg.kama_pow1}/{cfg.kama_pow2}), "
        f"ATR {cfg.atr_window} × {cfg.atr_multiplier} · G: {cfg.gate_riferimento} daily close above its "
        f"{cfg.gate_media}-day mean · Turtle hold {'on' if cfg.turtle else 'off'} · "
        f"{_commissioni(meta)}" + (f" · saved in `{ris.cartella}`" if ris.cartella else "")
    )
    if not meta.get("gate_disponibile", True):
        st.warning(
            f"No {cfg.gate_riferimento} daily candles in the store: G never opens, so «ATR Bands + G» never trades."
        )
    s = ris.sintesi.set_index(["durata_mesi", "variante"])
    for mesi in cfg.durate:
        if (mesi, "atr") not in s.index:
            continue
        colonne = st.columns(5)
        atr, gate = s.loc[(mesi, "atr")], s.loc[(mesi, "atr_g")]
        colonne[0].metric(
            f"{mesi}-month batches", f"{int(atr['batch'])}", f"{int(atr['batch_estesi'])} extended", delta_color="off"
        )
        colonne[1].metric(
            "Won · ATR",
            f"{atr['vinti_%']:.0f}%",
            f"median excess {atr['eccesso_mediano_pt']:+.1f} pt",
            delta_color="off",
        )
        colonne[2].metric(
            "Won · ATR + G",
            f"{gate['vinti_%']:.0f}%",
            f"median excess {gate['eccesso_mediano_pt']:+.1f} pt",
            delta_color="off",
        )
        colonne[3].metric(
            "Won in falling batches",
            f"{atr['vinti_in_ribasso_%']:.0f}% / {gate['vinti_in_ribasso_%']:.0f}%",
            f"{int(atr['batch_ribasso'])} batches · ATR / ATR+G",
            delta_color="off",
        )
        colonne[4].metric(
            "Won in rising batches",
            f"{atr['vinti_in_rialzo_%']:.0f}% / {gate['vinti_in_rialzo_%']:.0f}%",
            f"{int(atr['batch_rialzo'])} batches · ATR / ATR+G",
            delta_color="off",
        )
    st.dataframe(bb.tabella_sintesi(ris.sintesi).round(2), hide_index=True, use_container_width=True)
    st.caption(
        "A batch is **won** when strategy − buy & hold > 0, so a flat batch (0%) while holding loses is won. "
        "Up/down capture: the strategy's mean return in rising (falling) batches over buy & hold's. "
        "*when pctl*: the percentile of the holds against the same holds shifted at random over the whole "
        "run — exposure, trade count and durations kept — so 50 is chance. "
        "Compounded strategy and buy & hold are the same for every batch length: the batches chain."
    )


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
    riepilogo(ris)
    durate = list(ris.configurazione.durate)

    st.subheader("Every batch")
    etichetta = st.radio("Heatmap metric", list(METRICHE), horizontal=True, key=CHIAVE + "metrica")
    colonne = st.columns(len(durate)) if len(durate) <= 2 else [st.container() for _ in durate]
    for contenitore, mesi in zip(colonne, durate):
        contenitore.plotly_chart(figura_heatmap(ris.batch, mesi, METRICHE[etichetta]), use_container_width=True)
    st.caption(
        "» marks a batch extended past its nominal end until its open trade closed; hover a cell for the exact dates."
    )
    for mesi in durate:
        st.plotly_chart(figura_eccessi(ris.batch, mesi), use_container_width=True)
    st.plotly_chart(figura_intera(ris), use_container_width=True)

    st.subheader("One batch")
    col1, col2, col3 = st.columns([1, 2, 1])
    mesi = col1.selectbox("Batch length", durate, format_func=lambda m: f"{m} months", key=CHIAVE + "mesi_dettaglio")
    elenco = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == "atr")]
    numero = col2.selectbox(
        "Batch",
        list(elenco["numero"]),
        index=len(elenco) - 1,
        format_func=lambda k: _descrivi(elenco, k),
        key=f"{CHIAVE}batch_{mesi}",
    )
    con_trade = col3.checkbox("Show trades", value=True, key=CHIAVE + "trade")
    st.plotly_chart(figura_batch(ris, mesi, int(numero), con_trade), use_container_width=True)
    dettaglio = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["numero"] == numero)]
    st.dataframe(_tabella_dettaglio(dettaglio), hide_index=True, use_container_width=True)
    if st.checkbox(f"Show every {mesi}-month batch side by side", value=False, key=CHIAVE + "tutti"):
        st.plotly_chart(figura_tutti(ris, mesi), use_container_width=True)

    st.subheader("What G blocks")
    for mesi in durate:
        st.plotly_chart(figura_g(ris.batch, mesi), use_container_width=True)
    base = ris.sintesi[ris.sintesi["variante"] == "atr"]
    if len(base):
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
                bb.tabella_batch(ris.batch[ris.batch["durata_mesi"] == mesi]).round(2),
                hide_index=True,
                use_container_width=True,
            )
    with st.expander("Trades", expanded=False):
        variante = st.radio(
            "Variant", list(bb.VARIANTI), format_func=bb.VARIANTI.get, horizontal=True, key=CHIAVE + "variante_trade"
        )
        st.dataframe(ris.trade[ris.trade["variante"] == variante], hide_index=True, use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.download_button("batches.csv", ris.batch.to_csv(index=False), "batches.csv", use_container_width=True)
    col2.download_button("summary.csv", ris.sintesi.to_csv(index=False), "summary.csv", use_container_width=True)
    col3.download_button("trades.csv", ris.trade.to_csv(index=False), "trades.csv", use_container_width=True)


def _commissioni(meta: dict) -> str:
    c = meta["commissioni_percento"]
    testo = f"fee {c['entrata']:.3g}% entry, {c['uscita']:.3g}% exit"
    return testo + f", {c['aperta_alla_fine']:.3g}% on a trade still open at the end"


def _descrivi(elenco: pd.DataFrame, numero: int) -> str:
    r = elenco[elenco["numero"] == numero].iloc[0]
    return (
        f"{r['etichetta']}  ·  {pd.Timestamp(r['inizio']):%Y-%m-%d} → {pd.Timestamp(r['fine']):%Y-%m-%d}"
        f"{'  (extended)' if r['esteso'] else ''}  ·  buy & hold {r['buy_hold_%']:+.1f}%"
    )


def _tabella_dettaglio(righe: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variant": righe["variante"].map(bb.VARIANTI),
            "strategy %": righe["strategia_%"],
            "buy & hold %": righe["buy_hold_%"],
            "excess pt": righe["eccesso_pt"],
            "won": righe["vinto"].map({True: "yes", False: "no"}),
            "max DD %": righe["dd_strategia_%"],
            "buy & hold DD %": righe["dd_buy_hold_%"],
            "trades": righe["n_trade"],
            "win rate %": righe["win_rate_%"],
            "exposure %": righe["esposizione_%"],
            "G open %": righe["gate_aperto_%"],
            "when pctl": righe["percentile_quando"],
        }
    ).round(2)
