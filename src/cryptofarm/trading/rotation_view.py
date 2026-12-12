"""La vista «Hourly rotation» della pagina: barra laterale, riepilogo, grafici, operazioni.

Sostituisce la vecchia vista di rotazione (settimanale, solo store locale, una curva e una lista).
Specifica in `.claude/docs/hourly-rotation.md` §3. La strategia sta in `hourly_rotation`, che e'
puro; qui ci sono solo i widget, il caricamento delle candele e il disegno.

Due fonti di dati:

- **Exchange** (default): il REST pubblico di Binance, ultime ore chiuse. Funziona anche in
  produzione, dove `market_data/` e' vuota;
- **Store locale**: `data/klines.py`, per storie lunghe. In produzione non c'e' e la vista lo dice.

**Le candele si scaricano solo con il bottone «FETCH CANDLES»**, come nella vista a un asset, e
restano nella sessione: cambiare un parametro della strategia o un indicatore non chiede niente
all'exchange. La prima versione scaricava a ogni ridisegno con una chiave di cache che conteneva il
riscaldamento -- che dipende dalle finestre degli indicatori -- e Binance ha bloccato l'IP per peso
delle richieste (codice -1003). Per la stessa ragione il riscaldamento caricato e' fisso
(`ORE_RISCALDAMENTO`, `GIORNI_REGIME`) e non segue i parametri, e BTC si carica sempre: serve al
regime e a C2 anche quando non e' fra gli asset negoziati.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cryptofarm.trading import hourly_rotation as hr
from cryptofarm.trading import market_data, panels
from cryptofarm.trading.indicators_extra import ExtraCache
from cryptofarm.trading.pnl import finestre_contro_buy_hold, sintesi_contro_buy_hold

FONTI = ("Exchange (recent hours)", "Local store")
VALUTE = ("USDT", "USDC")
ORE_PREDEFINITE = 720
ORE_MASSIME = 8760
ORE_GRAFICI = 4392  # sei mesi: sopra, le candele mostrano gli ultimi sei; i conti restano su tutto
PERIODI = ("Last hours", "Date range")
GIORNI_PREDEFINITI = 180  # la finestra per date di partenza
GIORNI_MASSIMI_EXCHANGE = 1095  # oltre, troppe richieste al REST: si usa lo store locale
# Il riscaldamento caricato prima della finestra e' fisso, non `riscaldamento(p)`: se seguisse i
# parametri, ogni ritocco di una finestra cambierebbe la richiesta e richiederebbe tutte le candele.
ORE_RISCALDAMENTO = 720  # 30 giorni; con i default ne servono 222
GIORNI_REGIME = 310  # la media del regime arriva al massimo a 300 giorni nel suo campo
INDICATORI = ("Fast/slow EMA", "Eligibility EMA", "Donchian 72h")
CHIAVE = "hr_"  # i widget di questa vista non devono scontrarsi con quelli della vista a un asset

# Etichetta, minimo, massimo, passo dei campi numerici. I valori iniziali vengono da `Parametri`,
# che e' l'unico posto in cui sono scritti.
CAMPI: dict[str, tuple[str, float, float, float]] = {
    "k": ("Assets held (k)", 1, 5, 1),
    "m": ("Exit beyond rank (m)", 1, 10, 1),
    "tenuta_minima": ("Minimum hold (hours)", 1, 48, 1),
    "stop_atr": ("Trailing stop (ATR, 0 = off)", 0.0, 10.0, 0.5),
    "regime_sma": ("BTC daily SMA (days)", 20, 300, 10),
    "ampiezza_soglia": ("Breadth: share above EMA", 0.1, 1.0, 0.05),
    "ampiezza_ema": ("Breadth: daily EMA (days)", 10, 200, 5),
    "idoneita_ema": ("Eligibility: close above EMA (hours)", 10, 400, 5),
    "trend_volatilita": ("Volatility window (h)", 12, 500, 6),
    "forza_btc_finestra": ("Window (h)", 2, 500, 1),
    "struttura_ema_corta": ("Fast EMA (h)", 2, 400, 1),
    "struttura_ema_lunga": ("Slow EMA (h)", 5, 800, 1),
    "struttura_atr": ("ATR window (h)", 2, 200, 1),
    "struttura_tetto": ("Cap (ATRs)", 1.0, 10.0, 0.5),
    "volume_finestra": ("Window (h)", 1, 72, 1),
    "volume_base": ("Baseline (h)", 24, 1000, 12),
    "rsi_finestra": ("RSI window (h)", 2, 100, 1),
    "rsi_soglia": ("RSI threshold", 50.0, 95.0, 1.0),
}
ETICHETTE_MOTIVI = {"rank": "rank", "ineligible": "ineligible", "regime": "regime", "stop": "stop", "open": "open"}


# --- widget -------------------------------------------------------------------------------------


def _numero(nome: str, contenitore=st.sidebar, minimo=None):
    """Un campo numerico con valore iniziale da `Parametri` e tipo (int/float) del default."""
    etichetta, basso, alto, passo = CAMPI[nome]
    predefinito = getattr(hr.Parametri(), nome)
    intero = isinstance(predefinito, int) and not isinstance(predefinito, bool)
    converti = int if intero else float
    basso = converti(minimo if minimo is not None else basso)
    return contenitore.number_input(
        etichetta,
        min_value=basso,
        max_value=converti(alto),
        value=max(converti(predefinito), basso),
        step=converti(passo),
        key=f"{CHIAVE}{nome}",
    )


def _orizzonti(testo: str) -> tuple[int, ...]:
    """ "6, 24, 72" -> (6, 24, 72). Valori non validi tornano al default invece di rompere la pagina."""
    try:
        valori = tuple(sorted({int(x) for x in testo.replace(";", ",").split(",") if x.strip()}))
    except ValueError:
        return hr.Parametri().trend_orizzonti
    valori = tuple(v for v in valori if 1 <= v <= 1000)
    return valori or hr.Parametri().trend_orizzonti


@dataclass(frozen=True)
class Finestra:
    """Il periodo mostrato: le ultime `ore`, oppure da `inizio` a `fine` (date incluse, UTC).

    Le date servono a guardare un periodo passato: in un mercato ribassista lungo il regime tiene la
    strategia in contanti, e le ultime settimane da sole non mostrano nessuna operazione.
    """

    ore: int | None = ORE_PREDEFINITE
    inizio: pd.Timestamp | None = None
    fine: pd.Timestamp | None = None

    @property
    def per_date(self) -> bool:
        return self.inizio is not None

    def limiti(self, adesso: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Inizio e fine della parte mostrata; la fine e' la mezzanotte dopo l'ultimo giorno, al piu' adesso."""
        adesso = adesso if adesso is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
        if not self.per_date:
            return adesso - pd.Timedelta(hours=int(self.ore)), adesso
        return self.inizio, min(self.fine + pd.Timedelta(days=1), adesso)


def _finestra() -> Finestra:
    """«Last hours» con il numero di ore, o «Date range» con due date."""
    periodo = st.sidebar.radio("Period", options=PERIODI, index=0, horizontal=True, key=f"{CHIAVE}periodo")
    if periodo == PERIODI[0]:
        ore = st.sidebar.number_input(
            "Hours shown", min_value=48, max_value=ORE_MASSIME, value=ORE_PREDEFINITE, step=24, key=f"{CHIAVE}ore"
        )
        return Finestra(ore=int(ore))
    oggi = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    # Una sotto l'altra: affiancate nella barra laterale le date si leggevano troncate ("2026/06/0.").
    inizio = st.sidebar.date_input(
        "From",
        value=(oggi - pd.Timedelta(days=GIORNI_PREDEFINITI)).date(),
        max_value=oggi.date(),
        key=f"{CHIAVE}inizio",
    )
    fine = st.sidebar.date_input("To", value=oggi.date(), max_value=oggi.date(), key=f"{CHIAVE}fine")
    return Finestra(ore=None, inizio=pd.Timestamp(inizio), fine=pd.Timestamp(fine))


def barra_laterale() -> dict:
    """Tutti i controlli della vista; restituisce universo, dati, parametri e opzioni di disegno."""
    st.sidebar.header("Universe")
    asset = st.sidebar.multiselect(
        "Assets",
        options=list(hr.CANDIDATI),
        default=list(hr.UNIVERSO_PREDEFINITO),
        max_selections=hr.MASSIMO_ASSET,
        key=f"{CHIAVE}asset",
        help="The most liquid and watched assets only; meme coins are not offered. At most 10.",
    )
    # A tutta larghezza: affiancati nella barra laterale i nomi venivano troncati ("US…", "Ex…").
    valuta = st.sidebar.selectbox("Quote", options=VALUTE, index=0, key=f"{CHIAVE}valuta")
    fonte = st.sidebar.selectbox("Data", options=FONTI, index=0, key=f"{CHIAVE}fonte")
    finestra = _finestra()
    scarica = st.sidebar.button(
        "FETCH CANDLES",
        use_container_width=True,
        type="primary",
        key=f"{CHIAVE}scarica",
        help="Downloads the assets above for the chosen period. Changing the strategy's parameters "
        "afterwards does not download anything again.",
    )
    capitale = st.sidebar.number_input(
        f"Wallet ({valuta})", min_value=1.0, value=100.0, step=10.0, key=f"{CHIAVE}capitale"
    )

    st.sidebar.header("Execution")
    esecuzione = st.sidebar.selectbox("Orders", options=("maker", "taker"), index=0, key=f"{CHIAVE}esecuzione")
    fee = st.sidebar.number_input(
        "Fee per leg %",
        min_value=0.0,
        max_value=1.0,
        value=float(hr.Parametri().fee),
        step=0.01,
        key=f"{CHIAVE}fee",
        help="Maker 0.02% (Binance USD-M futures, VIP 0). A maker order fills only if the next bar trades "
        "through it; an unfilled exit goes to market at the taker fee.",
    )

    st.sidebar.header("Portfolio")
    k = _numero("k")
    m = _numero("m", minimo=k)
    tenuta_attiva = st.sidebar.checkbox("Minimum hold", value=False, key=f"{CHIAVE}tenuta_attiva")
    tenuta = _numero("tenuta_minima") if tenuta_attiva else hr.Parametri().tenuta_minima
    stop_atr = _numero("stop_atr")

    st.sidebar.header("Regime")
    regime_attivo = st.sidebar.checkbox(
        "Stay out in bear markets", value=True, key=f"{CHIAVE}regime", help="BTC's daily close below its SMA: all cash."
    )
    regime_sma = _numero("regime_sma") if regime_attivo else hr.Parametri().regime_sma
    ampiezza_attiva = st.sidebar.checkbox("Breadth filter", value=False, key=f"{CHIAVE}ampiezza")
    ampiezza_soglia = _numero("ampiezza_soglia") if ampiezza_attiva else hr.Parametri().ampiezza_soglia
    ampiezza_ema = _numero("ampiezza_ema") if ampiezza_attiva else hr.Parametri().ampiezza_ema
    idoneita_ema = _numero("idoneita_ema")

    st.sidebar.header("Score")
    valori: dict = {}
    for componente in hr.COMPONENTI.values():
        with st.sidebar.expander(componente.etichetta, expanded=False):
            st.caption(componente.descrizione)
            acceso = st.checkbox("Enabled", value=True, key=f"{CHIAVE}on_{componente.nome}")
            peso = st.number_input(
                "Weight",
                min_value=0.0,
                max_value=5.0,
                value=1.0,
                step=0.25,
                key=f"{CHIAVE}{componente.campo_peso}",
                disabled=not acceso,
            )
            valori[componente.campo_peso] = float(peso) if acceso else 0.0
            for nome in componente.parametri:
                if nome == "trend_orizzonti":
                    testo = st.text_input(
                        "Horizons (h, comma-separated)",
                        value=", ".join(map(str, hr.Parametri().trend_orizzonti)),
                        key=f"{CHIAVE}{nome}",
                    )
                    valori[nome] = _orizzonti(testo)
                else:
                    valori[nome] = _numero(nome, contenitore=st)

    st.sidebar.header("Charts")
    indicatori = st.sidebar.multiselect(
        "Indicators on the candles", options=list(INDICATORI), default=["Fast/slow EMA"], key=f"{CHIAVE}indicatori"
    )

    parametri = hr.Parametri(
        k=int(k),
        m=int(m),
        tenuta_minima_attiva=bool(tenuta_attiva),
        tenuta_minima=int(tenuta),
        stop_atr=float(stop_atr),
        regime_attivo=bool(regime_attivo),
        regime_sma=int(regime_sma),
        ampiezza_attiva=bool(ampiezza_attiva),
        ampiezza_soglia=float(ampiezza_soglia),
        ampiezza_ema=int(ampiezza_ema),
        idoneita_ema=int(idoneita_ema),
        esecuzione=esecuzione,
        fee=float(fee),
        capitale=float(capitale),
        **valori,
    )
    return {
        "asset": tuple(asset),
        "valuta": valuta,
        "fonte": fonte,
        "finestra": finestra,
        "scarica": bool(scarica),
        "parametri": parametri,
        "indicatori": tuple(indicatori),
    }


# --- dati ---------------------------------------------------------------------------------------


@st.cache_data(ttl=3600, max_entries=4)
def _dallo_store(
    simboli: tuple[str, ...], interval: str, ore: int, inizio: str | None = None, fine: str | None = None
) -> tuple[dict, dict]:
    """Le candele chiuse di ogni simbolo dallo store locale: fra `inizio` e `fine` se date, altrimenti le
    ultime `ore`."""
    from cryptofarm.data.klines import load_klines

    candele, errori = {}, {}
    for simbolo in simboli:
        try:
            frame = load_klines(simbolo, interval)
        except Exception as errore:  # noqa: BLE001
            errori[simbolo] = f"{type(errore).__name__}: {errore}"
            continue
        if frame.empty:
            errori[simbolo] = "not in the local store"
            continue
        frame = frame[["Open", "High", "Low", "Close", "Volume"]]
        if inizio is not None:
            frame = frame[(frame.index >= pd.Timestamp(inizio)) & (frame.index < pd.Timestamp(fine))]
            if frame.empty:
                errori[simbolo] = "no candles in that period in the local store"
                continue
            candele[simbolo] = frame
        else:
            passo = 24 if interval == "1d" else 1
            candele[simbolo] = frame.iloc[-max(ore // passo, 1) :]
    return candele, errori


@dataclass(frozen=True)
class Richiesta:
    """Cosa si scarica: e' anche la chiave per capire se le candele in sessione sono quelle chieste."""

    asset: tuple[str, ...]
    valuta: str
    fonte: str
    finestra: Finestra


def richiesta_di(scelte: dict) -> Richiesta:
    """La richiesta corrispondente alla barra laterale: gli asset in ordine fisso, BTC sempre dentro."""
    asset = tuple(sorted(set(scelte["asset"]) | {hr.RIFERIMENTO}))
    return Richiesta(asset, scelte["valuta"], scelte["fonte"], scelte["finestra"])


def carica(asset: tuple[str, ...], valuta: str, fonte: str, finestra: Finestra) -> dict:
    """Candele orarie e giornaliere, per asset base (`"BTC"`), piu' gli avvisi da mostrare.

    Prima dell'inizio si caricano `ORE_RISCALDAMENTO` ore e `GIORNI_REGIME` giorni, fissi: la finestra
    mostrata e' operabile anche quando comincia in una data passata, e la richiesta non dipende dai
    parametri della strategia. Le giornaliere sono di tutti gli asset, cosi' il filtro di ampiezza si
    accende senza un nuovo scarico. Solleva `market_data.LimiteRichieste` se Binance blocca l'IP.
    """
    universo = tuple(dict.fromkeys((*asset, hr.RIFERIMENTO)))
    simboli = tuple(hr.simboli(universo, valuta))
    if finestra.per_date:
        inizio, fine = finestra.limiti()
        da_orarie = (inizio - pd.Timedelta(hours=ORE_RISCALDAMENTO)).strftime("%Y-%m-%d %H:%M:%S")
        da_giornaliere = (inizio - pd.Timedelta(days=GIORNI_REGIME)).strftime("%Y-%m-%d %H:%M:%S")
        a = fine.strftime("%Y-%m-%d %H:%M:%S")
        if fonte == FONTI[0]:
            orarie, errori = market_data.get_universe_data_between(simboli, "1h", da_orarie, a)
            giornaliere, errori_g = market_data.get_universe_data_between(simboli, "1d", da_giornaliere, a)
        else:
            orarie, errori = _dallo_store(simboli, "1h", 0, da_orarie, a)
            giornaliere, errori_g = _dallo_store(simboli, "1d", 0, da_giornaliere, a)
    else:
        ore_totali = int(finestra.ore) + ORE_RISCALDAMENTO
        if fonte == FONTI[0]:
            orarie, errori = market_data.get_universe_data(simboli, "1h", ore_totali)
            giornaliere, errori_g = market_data.get_universe_data(simboli, "1d", GIORNI_REGIME * 24)
        else:
            orarie, errori = _dallo_store(simboli, "1h", ore_totali)
            giornaliere, errori_g = _dallo_store(simboli, "1d", GIORNI_REGIME * 24)
    base = {s: a for s, a in zip(simboli, universo)}
    return {
        "orarie": {base[s]: f for s, f in orarie.items()},
        "giornaliere": {base[s]: f for s, f in giornaliere.items() if s in base},
        "errori": {**errori, **{f"{s} (daily)": e for s, e in errori_g.items()}},
    }


# --- disegno ------------------------------------------------------------------------------------


def _periodi_spenti(regime: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Gli intervalli in cui il regime e' spento, come coppie (inizio, fine)."""
    spento = ~regime.astype(bool)
    if not spento.any():
        return []
    cambi = spento.ne(spento.shift(fill_value=False))
    gruppi = cambi.cumsum()[spento]
    return [(g.index[0], g.index[-1] + pd.Timedelta(hours=1)) for _, g in gruppi.groupby(gruppi)]


def figura_capitale(esito: hr.Esito, riferimenti: dict[str, pd.Series], da: pd.Timestamp) -> go.Figure:
    """Capitale della strategia contro universo a peso uguale e BTC, con regime e posti usati."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    equity = esito.equity.loc[da:]
    base = equity.iloc[0] if len(equity) else 1.0
    for nome, serie, colore, tratto, spessore in (
        ("BTC held", riferimenti.get("BTC tenuto"), panels.BLU_CHIARO, "dot", 1.6),
        ("Equal-weight universe", riferimenti.get("universo a peso uguale"), panels.BLU_SCURO, "dash", 1.6),
        ("Hourly rotation", equity, panels.ARANCIO, None, 2.6),
    ):
        if serie is None or serie.empty:
            continue
        serie = serie.loc[da:]
        fig.add_trace(
            go.Scatter(
                x=serie.index,
                y=serie / serie.iloc[0] * base,
                name=nome,
                mode="lines",
                line={"color": colore, "dash": tratto, "width": spessore},
            ),
            row=1,
            col=1,
        )
    slot = esito.slot_usati.loc[da:]
    fig.add_trace(
        go.Scatter(
            x=slot.index,
            y=slot,
            name="Slots used",
            mode="lines",
            line={"color": panels.ACQUA, "width": 1, "shape": "hv"},
            fill="tozeroy",
        ),
        row=2,
        col=1,
    )
    for inizio, fine in _periodi_spenti(esito.regime.loc[da:]):
        fig.add_vrect(x0=inizio, x1=fine, fillcolor=panels.RIBASSO, opacity=0.08, line_width=0, row="all", col=1)
    fig.update_layout(
        title="Capital (wallet currency) — shaded: regime off",
        template="plotly_dark",
        height=460,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        margin={"t": 60, "b": 20},
    )
    fig.update_yaxes(title="Capital", row=1, col=1)
    fig.update_yaxes(title="Slots", range=[0, esito.parametri.k + 0.2], row=2, col=1)
    return fig


def figura_posizioni(esito: hr.Esito, da: pd.Timestamp) -> go.Figure:
    """Una riga per asset, una barra per ogni periodo tenuto: verde se ha chiuso in utile, rosso se
    in perdita, grigia se ancora aperta. Sostituisce la heatmap della classifica, illeggibile su
    centinaia di ore: questa dice chi e' stato tenuto, quando, e se ha pagato.
    """
    asset = list(esito.punteggio.columns)
    ops = esito.operazioni
    fine = esito.equity.index[-1] + pd.Timedelta(hours=1) if len(esito.equity) else da
    fig = go.Figure()
    for etichetta, colore, maschera in (
        ("Closed in profit", panels.RIALZO, (ops["motivo"] != "open") & (ops["netto"] > 0)),
        ("Closed at a loss", panels.RIBASSO, (ops["motivo"] != "open") & (ops["netto"] <= 0)),
        ("Open", "#9aa0a6", ops["motivo"] == "open"),
    ):
        parte = ops[maschera]
        if parte.empty:
            continue
        inizio = parte["ingresso"].clip(lower=da)
        uscita = parte["uscita"].fillna(fine)
        visibili = uscita > da
        parte, inizio, uscita = parte[visibili], inizio[visibili], uscita[visibili]
        if parte.empty:
            continue
        durata_ms = (uscita - inizio).dt.total_seconds() * 1000
        fig.add_trace(
            go.Bar(
                y=parte["asset"],
                x=durata_ms,
                base=inizio,
                orientation="h",
                name=etichetta,
                marker={"color": colore, "line": {"width": 0}},
                customdata=np.column_stack(
                    [
                        parte["ingresso"].dt.strftime("%Y-%m-%d %H:%M"),
                        parte["uscita"].dt.strftime("%Y-%m-%d %H:%M").fillna("open"),
                        parte["netto"].fillna(0.0),
                        parte["lordo_%"],
                        parte["motivo"],
                        parte["ore"],
                    ]
                ),
                hovertemplate="%{y}: %{customdata[0]} → %{customdata[1]} (%{customdata[5]} h)"
                "<br>gross %{customdata[3]:+.2f}% · net %{customdata[2]:+.2f} · exit: %{customdata[4]}<extra></extra>",
            )
        )
    for inizio, fine_spento in _periodi_spenti(esito.regime.loc[da:]):
        fig.add_vrect(x0=inizio, x1=fine_spento, fillcolor=panels.RIBASSO, opacity=0.08, line_width=0)
    fig.update_layout(
        title="Positions held — green: closed in profit, red: at a loss, grey: open; shaded: regime off",
        template="plotly_dark",
        barmode="overlay",
        height=max(260, 34 * len(asset) + 130),
        margin={"t": 70, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(type="date", range=[da, fine])
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(asset)))
    return fig


def classifica_attuale(esito: hr.Esito) -> pd.DataFrame:
    """La classifica dell'ultima ora: rango, punteggio, rango di ogni componente, idoneita', tenuto.

    E' la risposta a "perche' adesso tiene questi": le componenti sono ranghi percentili fra gli
    asset (1,00 = il migliore), il punteggio e' la loro media pesata.
    """
    if esito.rango.empty:
        return pd.DataFrame()
    t = esito.rango.index[-1]
    tenuti = set(esito.operazioni.loc[esito.operazioni["motivo"] == "open", "asset"])
    righe = []
    for a in esito.rango.columns:
        riga = {
            "Asset": a,
            "Rank": esito.rango.at[t, a],
            "Score": esito.punteggio.at[t, a],
            **{
                hr.COMPONENTI[nome].etichetta.split(" · ")[1]: ranghi.at[t, a]
                for nome, ranghi in esito.ranghi_componenti.items()
            },
            "Eligible": bool(esito.idoneita.at[t, a]),
            "Held": a in tenuti,
        }
        righe.append(riga)
    tabella = pd.DataFrame(righe).sort_values("Rank", na_position="last").reset_index(drop=True)
    tabella["Rank"] = tabella["Rank"].astype("Int64")  # un rango e' un intero, non 1.00
    return tabella


def _sovrapposti(frame: pd.DataFrame, p: hr.Parametri, indicatori: tuple[str, ...]) -> list[tuple[str, pd.Series, str]]:
    cache = ExtraCache(frame)
    linee = []
    if "Fast/slow EMA" in indicatori:
        linee.append((f"EMA {p.struttura_ema_corta}", cache.ema(p.struttura_ema_corta), panels.BLU_CHIARO))
        linee.append((f"EMA {p.struttura_ema_lunga}", cache.ema(p.struttura_ema_lunga), panels.BLU_SCURO))
    if "Eligibility EMA" in indicatori:
        linee.append((f"EMA {p.idoneita_ema} (eligibility)", cache.ema(p.idoneita_ema), panels.ARANCIO))
    if "Donchian 72h" in indicatori:
        alto, basso = cache.donchian(72)
        linee.append(("Donchian high", alto, panels.ARANCIO_CHIARO))
        linee.append(("Donchian low", basso, panels.ARANCIO_SCURO))
    return [(nome, pd.Series(valori, index=frame.index), colore) for nome, valori, colore in linee]


def figura_candele(
    candele: dict[str, pd.DataFrame], esito: hr.Esito, da: pd.Timestamp, indicatori: tuple[str, ...]
) -> go.Figure:
    """Un grafico a candele per asset, due per riga, con ogni acquisto e vendita."""
    asset = list(esito.punteggio.columns)
    ops = esito.operazioni
    righe = math.ceil(len(asset) / 2)
    titoli = []
    for a in asset:
        sue = ops[(ops["asset"] == a) & (ops["motivo"] != "open")]
        titoli.append(f"{a} · {len(sue)} trades · net {sue['netto'].sum():+.2f}")
    fig = make_subplots(rows=righe, cols=2, subplot_titles=titoli, vertical_spacing=0.06 if righe > 1 else 0.1)
    mostra_da = max(da, esito.equity.index[-1] - pd.Timedelta(hours=ORE_GRAFICI)) if len(esito.equity) else da
    spenti = _periodi_spenti(esito.regime.loc[mostra_da:])
    for i, a in enumerate(asset):
        riga, colonna = i // 2 + 1, i % 2 + 1
        frame = candele[a].dropna(subset=["Close"])
        vista = frame.loc[mostra_da:]
        fig.add_trace(
            go.Candlestick(
                x=vista.index,
                open=vista["Open"],
                high=vista["High"],
                low=vista["Low"],
                close=vista["Close"],
                name=a,
                increasing_line_color=panels.RIALZO,
                decreasing_line_color=panels.RIBASSO,
                showlegend=False,
            ),
            row=riga,
            col=colonna,
        )
        for nome, serie, colore in _sovrapposti(frame, esito.parametri, indicatori):
            serie = serie.loc[mostra_da:]
            fig.add_trace(
                go.Scatter(
                    x=serie.index,
                    y=serie,
                    name=nome,
                    mode="lines",
                    line={"color": colore, "width": 1.2},
                    showlegend=i == 0,
                    legendgroup=nome,
                    hoverinfo="skip",
                ),
                row=riga,
                col=colonna,
            )
        sue = ops[ops["asset"] == a]
        acquisti = sue[sue["ingresso"] >= mostra_da]
        vendite = sue[(sue["motivo"] != "open") & (sue["uscita"] >= mostra_da)]
        if len(acquisti):
            fig.add_trace(
                go.Scatter(
                    x=acquisti["ingresso"],
                    y=acquisti["prezzo_ingresso"],
                    mode="markers",
                    name="Buy",
                    marker={
                        "symbol": "triangle-up",
                        "size": 11,
                        "color": panels.RIALZO,
                        "line": {"width": 1, "color": "#1a1a19"},
                    },
                    customdata=np.column_stack(
                        [
                            acquisti["quantita"],
                            acquisti["rango_ingresso"],
                            acquisti["punteggio_ingresso"],
                            acquisti["esecuzione_ingresso"],
                        ]
                    ),
                    hovertemplate="BUY %{x}<br>price %{y:.6g}<br>qty %{customdata[0]:.6g}"
                    "<br>rank %{customdata[1]:.0f} · score %{customdata[2]:.2f} · %{customdata[3]}<extra></extra>",
                    showlegend=i == 0,
                    legendgroup="buy",
                ),
                row=riga,
                col=colonna,
            )
        if len(vendite):
            fig.add_trace(
                go.Scatter(
                    x=vendite["uscita"],
                    y=vendite["prezzo_uscita"],
                    mode="markers",
                    name="Sell",
                    marker={
                        "symbol": "triangle-down",
                        "size": 11,
                        "color": panels.RIBASSO,
                        "line": {"width": 1, "color": "#1a1a19"},
                    },
                    customdata=np.column_stack(
                        [vendite["quantita"], vendite["motivo"], vendite["netto"], vendite["ore"]]
                    ),
                    hovertemplate="SELL %{x}<br>price %{y:.6g}<br>qty %{customdata[0]:.6g}"
                    "<br>exit: %{customdata[1]} · net %{customdata[2]:+.2f} · %{customdata[3]} h<extra></extra>",
                    showlegend=i == 0,
                    legendgroup="sell",
                ),
                row=riga,
                col=colonna,
            )
    for inizio, fine in spenti:
        fig.add_vrect(x0=inizio, x1=fine, fillcolor=panels.RIBASSO, opacity=0.07, line_width=0, row="all", col="all")
    fig.update_xaxes(rangeslider_visible=False)
    altezza = 330 * righe + 110
    fig.update_layout(
        template="plotly_dark",
        height=altezza,
        hovermode="closest",
        # Sopra i titoli dei grafici, non sopra il primo: 55 px oltre il bordo dell'area.
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0 + 55 / altezza, "x": 0},
        margin={"t": 110, "b": 20},
    )
    return fig


def tabella_operazioni(esito: hr.Esito) -> pd.DataFrame:
    """Le operazioni con etichette in inglese, le piu' recenti in alto."""
    ops = esito.operazioni.copy()
    ops["motivo"] = ops["motivo"].map(ETICHETTE_MOTIVI).fillna(ops["motivo"])
    tabella = ops.rename(
        columns={
            "asset": "Asset",
            "ingresso": "Buy time",
            "prezzo_ingresso": "Buy price",
            "quantita": "Quantity",
            "uscita": "Sell time",
            "prezzo_uscita": "Sell price",
            "lordo_%": "Gross %",
            "commissioni": "Fees",
            "netto": "Net P&L",
            "netto_%": "Net %",
            "motivo": "Exit",
            "rango_ingresso": "Rank at entry",
            "punteggio_ingresso": "Score at entry",
            "ore": "Hours held",
            "esecuzione_ingresso": "Entry order",
            "esecuzione_uscita": "Exit order",
        }
    )
    return tabella.sort_values("Buy time", ascending=False, kind="stable").reset_index(drop=True)


def _windows_won(esito: hr.Esito, universo: pd.Series | None, da: pd.Timestamp) -> float:
    if universo is None or universo.empty:
        return float("nan")
    equity = esito.equity.loc[da:]
    serie = universo.loc[da:].reindex(equity.index).ffill()
    finestre = finestre_contro_buy_hold(equity.to_numpy(), serie.to_numpy(), equity.index, "W-MON")
    return sintesi_contro_buy_hold(finestre)["finestre_vinte_%"]


def riepilogo(esito: hr.Esito, riferimenti: dict[str, pd.Series], da: pd.Timestamp) -> None:
    """Le metriche in alto: risultato, attivita', confronto con i due riferimenti."""
    stats = hr.statistiche(esito)

    def _resa(serie: pd.Series | None) -> float:
        if serie is None or serie.empty:
            return float("nan")
        serie = serie.loc[da:]
        return float((serie.iloc[-1] / serie.iloc[0] - 1) * 100)

    universo = riferimenti.get("universo a peso uguale")
    riga = st.columns(6)
    riga[0].metric("Return", f"{stats['rendimento_%']:+.2f}%")
    riga[1].metric("Net P&L", f"{stats['pnl']:+.2f}")
    riga[2].metric("Trades", f"{stats['operazioni']}", f"{stats['aperte']} open", delta_color="off")
    riga[3].metric("Win rate", "—" if np.isnan(stats["win_rate_%"]) else f"{stats['win_rate_%']:.1f}%")
    riga[4].metric("Max drawdown", f"{stats['drawdown_%']:.2f}%")
    riga[5].metric("Exposure", f"{stats['esposizione_%']:.0f}%")
    riga = st.columns(6)
    riga[0].metric("Equal-weight universe", f"{_resa(universo):+.2f}%")
    riga[1].metric("BTC held", f"{_resa(riferimenti.get('BTC tenuto')):+.2f}%")
    vinte = _windows_won(esito, universo, da)
    riga[2].metric("Weeks beating the universe", "—" if np.isnan(vinte) else f"{vinte:.0f}%")
    riga[3].metric("Fees paid", f"{stats['commissioni']:.2f}")
    riga[4].metric(
        "Maker fill rate", "—" if np.isnan(stats["riempimento_maker_%"]) else f"{stats['riempimento_maker_%']:.0f}%"
    )
    riga[5].metric("Regime on", f"{stats['regime_acceso_%']:.0f}%")
    motivi = ", ".join(f"{k} {v}" for k, v in stats["motivi_uscita"].items()) or "none"
    st.caption(
        f"Exits by reason: {motivi}. Average hold {stats['ore_medie']:.1f} h, "
        f"{stats['operazioni_al_giorno']:.2f} trades a day, {stats['slot_medi']:.2f} slots used on average. "
        "The number to beat is the equal-weight universe: it carries the same survivorship bias as the "
        "rotation. Nothing here is a measurement: the defaults are not tuned, and picking parameters on "
        "this chart is the mistake this project has measured (ρ = −0.69)."
    )


# --- la vista -----------------------------------------------------------------------------------


def _scarica(scelte: dict, text_placeholder) -> bool:
    """Scarica la richiesta della barra laterale e la mette in sessione. Falso se non si puo'."""
    finestra: Finestra = scelte["finestra"]
    if finestra.per_date:
        if finestra.fine < finestra.inizio:
            text_placeholder.warning("«From» comes after «To»: pick a period that starts before it ends.")
            return False
        giorni = (finestra.fine - finestra.inizio).days + 1
        if scelte["fonte"] == FONTI[0] and giorni > GIORNI_MASSIMI_EXCHANGE:
            text_placeholder.warning(
                f"{giorni} days is too much to download from the exchange (about "
                f"{math.ceil(giorni * 24 / 1000)} requests per asset): pick at most {GIORNI_MASSIMI_EXCHANGE} days, "
                "or the local store."
            )
            return False
    richiesta = richiesta_di(scelte)
    try:
        with st.spinner("Downloading candles…"):
            dati = carica(richiesta.asset, richiesta.valuta, richiesta.fonte, richiesta.finestra)
    except market_data.LimiteRichieste as blocco:
        quando = f" until {blocco.fino_a:%Y-%m-%d %H:%M} UTC" if blocco.fino_a is not None else ""
        text_placeholder.error(
            f"Binance has blocked this IP for request weight{quando}. Wait before pressing FETCH again: "
            "every request during the block makes it longer."
        )
        return False
    st.session_state[f"{CHIAVE}dati"] = {"richiesta": richiesta, **dati}
    return True


def pagina(text_placeholder, fig_placeholder=None) -> None:
    """La vista intera: chiamata da `simulator.py` quando si sceglie «Hourly rotation».

    Le candele arrivano solo da «FETCH CANDLES» e restano nella sessione: ogni altro widget ridisegna
    la strategia sulle candele gia' caricate, senza chiedere niente all'exchange.
    """
    scelte = barra_laterale()
    p: hr.Parametri = scelte["parametri"]
    if scelte["scarica"] and not _scarica(scelte, text_placeholder):
        return
    dati = st.session_state.get(f"{CHIAVE}dati")
    if dati is None:
        text_placeholder.info("Press **FETCH CANDLES** to download the assets for the chosen period.")
        return

    richiesta: Richiesta = dati["richiesta"]
    finestra = richiesta.finestra
    avvisi = []
    attuale = richiesta_di(scelte)
    if (attuale.valuta, attuale.fonte, attuale.finestra) != (richiesta.valuta, richiesta.fonte, richiesta.finestra):
        avvisi.append(
            "The quote, source or period changed: press FETCH CANDLES to load them. Shown: the last download."
        )
    mancanti = [a for a in scelte["asset"] if a not in dati["orarie"]]
    if mancanti and set(mancanti) - set(dati["errori"]):
        avvisi.append(f"Not downloaded yet: {', '.join(mancanti)}. Press FETCH CANDLES to add them.")
    if hr.riscaldamento(p) > ORE_RISCALDAMENTO:
        avvisi.append(
            f"The indicator windows need {hr.riscaldamento(p)} hours of history and {ORE_RISCALDAMENTO} are loaded "
            "before the period: its first hours cannot trade."
        )

    asset = scelte["asset"]
    if len(asset) < p.k + 1:
        text_placeholder.warning(f"Pick at least {p.k + 1} assets: with {p.k} slots a ranking needs more candidates.")
        return
    orarie, giornaliere = dati["orarie"], dati["giornaliere"]
    if hr.RIFERIMENTO not in orarie or (p.regime_attivo and hr.RIFERIMENTO not in giornaliere):
        sorgente = (
            "the exchange"
            if richiesta.fonte == FONTI[0]
            else "the local store (`python -m cryptofarm.data.klines --update`)"
        )
        text_placeholder.warning(
            f"No BTC candles from {sorgente}: the regime and the strength against BTC need them, so nothing runs."
        )
        if dati["errori"]:
            st.caption("; ".join(f"{s}: {e}" for s, e in dati["errori"].items()))
        return
    negoziati = {a: orarie[a] for a in asset if a in orarie}
    if len(negoziati) < p.k + 1:
        text_placeholder.warning(f"Only {len(negoziati)} assets have candles: at least {p.k + 1} are needed.")
        return
    giornaliere = {a: f for a, f in giornaliere.items() if a in negoziati or a == hr.RIFERIMENTO}

    esito = hr.ruota(negoziati, giornaliere, p, riferimento=orarie[hr.RIFERIMENTO])
    indice = esito.equity.index
    if indice.empty:  # the assets share no hour: nothing to rank, and the window below would index nothing
        text_placeholder.warning("The assets' candles share no common hour: nothing to rotate.")
        return
    if finestra.per_date:
        dentro = indice[indice >= finestra.inizio]
        if dentro.empty:
            text_placeholder.warning("No candles inside the chosen period.")
            return
        da = dentro[0]
    else:
        da = indice[max(len(indice) - int(finestra.ore), 0)]
    riferimenti = hr.riferimenti({a: f.loc[da:] for a, f in negoziati.items()}, capitale=p.capitale)
    if hr.RIFERIMENTO not in negoziati:
        btc = orarie[hr.RIFERIMENTO]["Close"].loc[da:]
        riferimenti["BTC tenuto"] = p.capitale * btc / btc.iloc[0]

    with text_placeholder.container():
        st.subheader("Hourly rotation")
        for avviso in avvisi:
            st.info(avviso)
        if dati["errori"]:
            st.warning("Dropped: " + "; ".join(f"{s} ({e})" for s, e in dati["errori"].items()))
        riepilogo(esito, riferimenti, da)
        st.plotly_chart(figura_capitale(esito, riferimenti, da), use_container_width=True)
        st.plotly_chart(figura_posizioni(esito, da), use_container_width=True)
        st.markdown(f"**Ranking at the last hour** ({esito.rango.index[-1]:%Y-%m-%d %H:%M})")
        st.dataframe(
            classifica_attuale(esito).style.format(precision=2, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Components are percentile ranks across the assets (1.00 = best); the score is their weighted mean. "
            "Bought only if eligible (close above its EMA and a positive trend) and within the top k."
        )
        st.plotly_chart(figura_candele(negoziati, esito, da, scelte["indicatori"]), use_container_width=True)
        if esito.equity.index[-1] - da > pd.Timedelta(hours=ORE_GRAFICI):
            st.caption(
                f"The candlestick charts show the last {ORE_GRAFICI // 24} days of the period; the summary, the "
                "capital, the positions and the trades cover all of it."
            )
        st.subheader("Trades")
        tabella = tabella_operazioni(esito)
        if tabella.empty:
            spento = 100.0 - float(esito.regime.loc[da:].mean() * 100.0)
            st.info(
                f"No trade in this window. The regime was off {spento:.0f}% of the time "
                f"(BTC below its {p.regime_sma}-day mean): the strategy stays in cash in bear markets. "
                "Pick a «Date range» in a rising phase to see it trade."
            )
        else:
            st.dataframe(tabella, use_container_width=True, hide_index=True)
            st.download_button(
                "Download trades (CSV)",
                tabella.to_csv(index=False).encode(),
                file_name="hourly_rotation_trades.csv",
                mime="text/csv",
                key=f"{CHIAVE}csv",
            )
