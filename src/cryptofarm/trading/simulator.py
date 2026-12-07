import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.signal import argrelextrema

from cryptofarm.data.klines import interval_to_minutes
from cryptofarm.ml import signals
from cryptofarm.ml.trainer import (
    active_model_name,
    load_signal_model,
)
from cryptofarm.paths import MODELS_DIR
from cryptofarm.trading import batch_view, config, confluence, panels, rotation_view, swing_structure, zone_signals
from cryptofarm.trading.exit_conditions import bandiera_turtle, gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from cryptofarm.trading.indicators_extra import ExtraCache
from cryptofarm.trading.market_data import (
    get_market_data,
    get_market_data_between_dates,
)
from cryptofarm.trading.pnl import FEE_PERCENT, simulate_positions, simulate_trading_with_commisions
from cryptofarm.trading.strategies import identify_trend_zones

# Disattiva i FutureWarning
warnings.simplefilter(action="ignore", category=FutureWarning)

MODEL_PATH = str(MODELS_DIR / "signal_model.joblib")


def modello_di_sessione():
    """Il modello con cui parte la pagina, oppure `None` se non ne e' stato addestrato nessuno.

    E' una funzione e non una riga dentro `__main__` perche' e' proprio quella riga ad aver
    mandato in errore il servizio in produzione: `load_signal_model()` chiamata senza condizione
    solleva `FileNotFoundError`, e la pagina non si apriva affatto -- non solo la strategia che il
    modello lo usa. I pezzi erano coperti da test, l'assemblaggio no, e il guasto e' passato di li'.
    """
    return load_signal_model() if active_model_name() else None


def modelli_dingresso() -> dict[str, str]:
    """Gli artefatti d'ingresso su disco, etichetta della pagina -> nome del file.

    Solo questi due sono intercambiabili: sono la stessa famiglia addestrata su due orizzonti, e
    la strategia sa gia' servirli entrambi. Le altre famiglie (`rl_model`, `swing_model`, ...)
    rispondono ad altre domande e la scelta fra loro resta quella di `MODEL_PRECEDENCE`, cioe' si
    fa spostando gli artefatti, non da un widget.

    Vuoto quando non ce n'e' nessuno, che e' la condizione della produzione.
    """
    candidati = {"Fast (trades)": signals.ENTRY_VELOCE, "Slow (gates)": signals.ENTRY_LENTO}
    return {etichetta: nome for etichetta, nome in candidati.items() if signals.entry_model_disponibile(nome)}


def available_strategies(model) -> list[str]:
    """Le voci offerte dal menu delle strategie.

    Senza un modello addestrato la strategia AI non e' selezionabile: Streamlit non sa
    disabilitare una singola voce di un selectbox, quindi l'unico modo per non renderla
    selezionabile e' non metterla in elenco.
    """
    if model is not None:
        return list(config.STRATEGIES)
    return [name for name in config.STRATEGIES if name != config.AI_STRATEGY]


# Below this many candles most indicators are still filling their window, and an empty trade list
# says more about the history than about the strategy: the page says so.
POCHE_CANDELE = 200


def giornaliere_filtri(indice: pd.DatetimeIndex) -> pd.DataFrame | None:
    """BTC's daily candles from `ATR_FILTER_WARMUP_DAYS` before the first bar to the last one, or None.

    Both ends are whole days, so the cache key changes once a day and not with every fetch. The daily
    bar still forming is harmless: the filters read a daily bar only from the moment it closes.
    """
    da = (indice[0] - pd.Timedelta(days=config.ATR_FILTER_WARMUP_DAYS)).normalize()
    a = indice[-1].normalize() + pd.Timedelta(days=1)
    try:
        giornaliere, _ = get_market_data_between_dates(
            asset=config.ATR_FILTER_REFERENCE, interval="1d", start_date=str(da), end_date=str(a)
        )
    except Exception:  # noqa: BLE001 -- the exchange refusing must not take the page down with it
        return None
    return None if giornaliere is None or giornaliere.empty else giornaliere


def filtri_atr(df: pd.DataFrame, valori: dict) -> str:
    """«ATR Bands»' daily filters as one boolean per bar, written into `valori` for the strategy.

    `ATR_INGRESSO` is G (entries admitted), `ATR_TIENI` the Turtle hold (no sale at the band); a filter
    switched off stays None, which is the plain rule. The daily candles come from
    `valori["GIORNALIERE_FILTRI"]` when the caller gives them (the tests), else from the exchange. Returns a
    warning for the page, empty when there is nothing to say. Without the daily candles G is closed (the
    gate abstains, so no trade opens) and the Turtle is off: the page says so instead of guessing.
    """
    usa_g, usa_turtle = bool(valori.get("ATR_BANDS_G")), bool(valori.get("ATR_BANDS_TURTLE"))
    valori["ATR_INGRESSO"] = valori["ATR_TIENI"] = None
    if not (usa_g or usa_turtle) or df.empty:
        return ""
    giornaliere = valori.get("GIORNALIERE_FILTRI")
    if giornaliere is None:
        giornaliere = giornaliere_filtri(pd.DatetimeIndex(df.index))
    if giornaliere is None or giornaliere.empty:
        n = len(df)
        valori["ATR_INGRESSO"] = np.zeros(n, dtype=bool) if usa_g else None
        valori["ATR_TIENI"] = np.zeros(n, dtype=bool) if usa_turtle else None
        return (
            f"No {config.ATR_FILTER_REFERENCE} daily candles from the exchange: "
            + ("G stays closed, so no trade opens. " if usa_g else "")
            + ("The Turtle hold stays off." if usa_turtle else "")
        )
    indice = pd.DatetimeIndex(df.index)
    if usa_g:
        valori["ATR_INGRESSO"] = gate_orso(indice, giornaliere, media=100)
    if usa_turtle:
        valori["ATR_TIENI"] = bandiera_turtle(indice, giornaliere)
    return ""


def trading_analysis(
    asset: str,
    interval: str,
    wallet: float,
    valori: dict,
    strategia: str = panels.VUOTA,
    time_hours: int = 24,
    fee_percent: float = FEE_PERCENT,
    show: bool = True,
    market_data=None,
):
    """Scarica le candele, calcola gli indicatori, esegue la strategia e costruisce il grafico.

    Restituisce `(figura, operazioni, ore effettive)`.

    `valori` sono i parametri letti dalla barra laterale, con i nomi delle costanti di `config`.
    Prima erano una trentina di argomenti nominali, uno per widget: aggiungere una strategia
    voleva dire allungare la firma, il punto di chiamata e la catena di `if` qui sotto. Ora la
    corrispondenza fra strategia, parametri e indicatori sta in `panels.py`, e questa funzione non
    sa piu' quali strategie esistono.

    Chi non compare in `valori` prende il valore iniziale: la barra laterale mostra solo i
    parametri della strategia scelta, quindi gli altri non hanno un widget da cui arrivare.
    """
    valori = {**panels.valori_predefiniti(), **valori}
    # La confluenza ricava i suoi quattro piani da qui: e' l'intervallo delle candele, non una
    # preferenza. Sovrascrive sempre, perche' nessun chiamante lo passa a mano.
    valori["INTERVALLO"] = interval
    # Il simbolo serve al modello delle gambe per le due feature di posizionamento, che vivono in
    # uno store separato indicizzato per coppia. Se la coppia scelta non c'e' (o non e' un
    # perpetuo) restano NaN, e il modello a gradienti le tratta come categoria a se'.
    valori["SIMBOLO"] = asset

    # ======================================
    # Scarica i dati di mercato e calcola il SAR
    if market_data is None:
        # Otteniamo i dati di mercato (funzione esterna da definire)
        # df = get_market_data(asset=asset, interval=interval, limit=limit)
        df, actual_hours = get_market_data(asset=asset, interval=interval, time_hours=time_hours)
    else:
        df = market_data
        actual_hours = time_hours

    # Aggiungiamo una colonna per i massimi e i minimi relativi
    # # Utilizziamo i prezzi massimi ('High') e minimi ('Low')
    price_high = df["High"]
    price_low = df["Low"]
    # Trova gli indici dei massimi e minimi relativi
    order = int(valori["PIVOT_WINDOW"] / 2)
    max_idx = argrelextrema(price_high.values, np.greater, order=order)[0]
    min_idx = argrelextrema(price_low.values, np.less, order=order)[0]
    # Inizializza gli array per massimi e minimi
    rel_max = []
    rel_min = []
    # Popola gli array con tuple (indice, prezzo)
    for i in min_idx:
        rel_min.append((df.index[i], df.loc[df.index[i], "Low"]))
    for i in max_idx:
        rel_max.append((df.index[i], df.loc[df.index[i], "High"]))

    # dinamic_atr = False
    # if strategia == "Dinamic ATR Bands" or strategia == "Dinamic Close ATR":
    #     dinamic_atr = True
    # df = calculate_relative_extrema(df)

    df = add_technical_indicator(
        df,
        con_psar=False,
        rsi_window=int(valori["RSI_SHORT"]),
        rsi_window2=int(valori["RSI_MEDIUM"]),
        rsi_window3=int(valori["RSI_LONG"]),
        ema_window=int(valori["EMA_SHORT"]),
        ema_window2=int(valori["EMA_MEDIUM"]),
        ema_window3=int(valori["EMA_LONG"]),
        atr_window=int(valori["ATR_WINDOW"]),
        atr_multiplier=float(valori["ATR_MULTIPLIER"]),
        kama_pow1=int(valori["KAMA_POW1"]),
        kama_pow2=int(valori["KAMA_POW2"]),
    )

    # ======================================
    # La strategia, presa dal registro invece che da una catena di confronti su stringhe.
    # Era quella catena a far divergere il menu dal codice: `"Supetrend"` scritto male non
    # eseguiva niente e nessuno se ne accorgeva, perche' una stringa che non corrisponde a nulla
    # non e' un errore. Ora una voce senza riga nel registro non arriva nemmeno al menu, e un
    # test lo verifica.
    avviso_filtri = filtri_atr(df, valori) if strategia == config.ATR_BANDS_STRATEGY else ""
    if avviso_filtri and show:
        st.warning(avviso_filtri)
    cache = ExtraCache(df)
    voce = panels.STRATEGIE.get(strategia)
    if voce is None:
        buy_signals, sell_signals = [], []
    else:
        if strategia == config.AI_STRATEGY and valori.get("MODELLO") is None:
            # Il menu non offre la voce quando manca l'artefatto, ma `trading_analysis` e'
            # chiamabile anche da fuori: meglio fermarsi con un messaggio che con un traceback.
            st.error(f"No trained model in {MODELS_DIR}: the «{config.AI_STRATEGY}» strategy is unavailable.")
            st.stop()
        buy_signals, sell_signals = voce.esegui(df, cache, valori)

    # Una strategia sempre a mercato non e' rappresentabile con due liste: `buy_signals` e
    # `sell_signals` sanno dire «dentro» e «fuori», non «corto». Quando la confluenza gira a
    # inversione il conto passa da `simulate_positions`, che il verso lo conosce -- e che addebita
    # anche il costo di mantenimento, il quale su una posizione sempre aperta non e' un dettaglio.
    # I marcatori restano quelli di sopra: un ribaltamento corto **e'** la vendita del lungo.
    eventi_posizione = panels.eventi_di_posizione(strategia, df, valori)
    if eventi_posizione is not None:
        operations = simulate_positions(eventi_posizione, wallet=wallet, fee_percent=fee_percent)
    else:
        operations = simulate_trading_with_commisions(
            wallet=wallet, buy_signals=buy_signals, sell_signals=sell_signals, fee_percent=fee_percent
        )

    # ======================================
    # Il grafico, costruito da `panels` invece che da un elenco fisso.
    #
    # Prima erano due riquadri sempre uguali e una dozzina di tracce sempre presenti: chi guardava
    # "Trend Zones" vedeva tre RSI, uno stocastico e un TSI che quella strategia non tocca, e
    # doveva sapere a memoria quali linee contassero. Ora la figura ha un riquadro per ogni
    # oscillatore che la strategia usa davvero, e sulle candele solo i suoi overlay.
    indicatori = panels.indicatori_di(strategia, valori)
    if valori.get("MOSTRA_ETICHETTA"):
        # L'etichetta non appartiene a nessuna strategia -- guarda avanti, quindi non e' operabile
        # -- e si aggiunge a qualunque vista: serve a vedere su queste candele quale numero il
        # modello impara a prevedere, non a decidere niente.
        indicatori = (*indicatori, "etichetta_swing")
    if valori.get("MOSTRA_PREVISIONE"):
        # Stessa idea, altra domanda: qui si vede cio' che il modello **prevede** accanto a cio'
        # che gli e' stato insegnato, nella stessa unita' e sullo stesso asse.
        indicatori = (*indicatori, "previsione_ingresso")
    pannelli = panels.pannelli_degli(indicatori)
    riga_di = {titolo: numero for numero, titolo in enumerate(pannelli, start=2)}

    ALTEZZA_CANDELE = 460
    ALTEZZA_PANNELLO = 170
    righe = 1 + len(pannelli)
    fig = make_subplots(
        rows=righe,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04 if righe > 1 else 0.0,
        row_heights=[ALTEZZA_CANDELE] + [ALTEZZA_PANNELLO] * len(pannelli),
        subplot_titles=("", *pannelli),
    )

    # Con le zone il riquadro unificato elencava diciotto linee a sei decimali e copriva il grafico: la
    # candela diventa una riga sola, a cinque cifre significative, e le linee tacciono.
    compatto = strategia == config.ZONE_STRATEGY

    if show:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=asset,
                increasing_line_color=panels.RIALZO,
                decreasing_line_color=panels.RIBASSO,
                increasing_fillcolor=panels.RIALZO,
                decreasing_fillcolor=panels.RIBASSO,
                line=dict(width=1),
                hoverinfo="skip" if compatto else None,
            ),
            row=1,
            col=1,
        )

        for chiave in indicatori:
            indicatore = panels.INDICATORI[chiave]
            riga = 1 if indicatore.pannello is None else riga_di[indicatore.pannello]
            calcolate = indicatore.serie(df, cache, valori)
            for traccia in indicatore.tracce:
                # Una serie puo' mancare per scelta: la media di regime a finestra zero e' spenta,
                # e disegnarla come linea vuota metterebbe in legenda un indicatore inattivo.
                if traccia.serie not in calcolate:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=calcolate[traccia.serie],
                        mode=traccia.modo,
                        name=traccia.nome,
                        legendgroup=chiave,
                        line=dict(color=traccia.colore, width=traccia.larghezza, dash=traccia.tratteggio),
                        marker=dict(size=traccia.dimensione, color=traccia.colore, symbol=traccia.simbolo),
                        hoverinfo="skip" if indicatore.hover == "none" else None,
                    ),
                    row=riga,
                    col=1,
                )

        if compatto:
            # Una riga per candela, a cinque cifre significative, e le zone che scattano **su quella**
            # candela: nel riquadro unificato un marcatore a qualche candela di distanza si sarebbe
            # elencato lo stesso, e avrebbe detto che scattava qui.
            zone = [""] * len(df)
            for traccia in fig.data:
                if traccia.legendgroup == "zona_segnali":
                    for i in np.flatnonzero(np.isfinite(np.asarray(traccia.y, dtype=float))):
                        zone[i] += " " + traccia.name.split(" ")[0]
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Close"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    name=asset,
                    customdata=df[["Open", "High", "Low"]].to_numpy(),
                    text=[f"<br>Zones{z}" if z else "" for z in zone],
                    hovertemplate="O %{customdata[0]:,.5~r} · H %{customdata[1]:,.5~r} · "
                    "L %{customdata[2]:,.5~r} · C %{y:,.5~r}%{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if "estremi" in indicatori:
            for punti, etichetta, simbolo in (
                (rel_max, "Swing highs", "triangle-down-open"),
                (rel_min, "Swing lows", "triangle-up-open"),
            ):
                fig.add_trace(
                    go.Scatter(
                        x=[quando for quando, _ in punti],
                        y=[prezzo for _, prezzo in punti],
                        mode="markers",
                        marker=dict(size=9, color=panels.ACQUA, symbol=simbolo),
                        name=etichetta,
                        legendgroup="estremi",
                    ),
                    row=1,
                    col=1,
                )

        # Le soglie dell'RSI si disegnano solo dove significano qualcosa: sono i livelli su cui la
        # strategia decide, non una decorazione del pannello.
        propri = panels.STRATEGIE[strategia].parametri if strategia in panels.STRATEGIE else ()
        if "rsi" in indicatori and "RSI_BUY_LIMIT" in propri:
            for nome_parametro, etichetta, colore in (
                ("RSI_SELL_LIMIT", "Sell threshold", panels.RIBASSO),
                ("RSI_BUY_LIMIT", "Buy threshold", panels.RIALZO),
            ):
                fig.add_trace(
                    go.Scatter(
                        x=[df.index.min(), df.index.max()],
                        y=[valori[nome_parametro]] * 2,
                        mode="lines",
                        line=dict(color=colore, width=1, dash="dot"),
                        name=etichetta,
                        legendgroup="soglie",
                    ),
                    row=riga_di["RSI"],
                    col=1,
                )

        # Un segnale puo' portare un terzo elemento: la spiegazione di chi l'ha generato. Le
        # strategie a indicatore singolo non ne hanno bisogno -- il segnale *e'* l'indicatore, che
        # e' gia' disegnato -- ma quella a confluenza si', perche' li' la decisione viene da sei
        # votanti e la sola posizione del marcatore non dice quali abbiano parlato.
        for punti, etichetta, simbolo, colore in (
            (buy_signals, "Buy", "triangle-up", panels.RIALZO),
            (sell_signals, "Sell", "triangle-down", panels.RIBASSO),
        ):
            if punti:
                spiegazioni = [punto[2] if len(punto) > 2 else "" for punto in punti]
                if any(spiegazioni):  # the unexplained ones in a mixed list would hover blank
                    spiegazioni = [t or f"{etichetta} · {punto[1]:,.6g}" for t, punto in zip(spiegazioni, punti)]
                fig.add_trace(
                    go.Scatter(
                        x=[punto[0] for punto in punti],
                        y=[punto[1] for punto in punti],
                        mode="markers",
                        marker=dict(size=13, color=colore, symbol=simbolo, line=dict(width=1, color="#1a1a19")),
                        name=etichetta,
                        legendgroup="segnali",
                        text=spiegazioni,
                        hovertemplate="%{text}<extra></extra>" if any(spiegazioni) else None,
                    ),
                    row=1,
                    col=1,
                )

        # Le fasce di trend leggono EMA20 ed EMA100: si mostrano dove quelle due ci sono davvero.
        fasce = identify_trend_zones(df=df) if "medie_trend" in indicatori else []

        fig.update_layout(
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            height=ALTEZZA_CANDELE + ALTEZZA_PANNELLO * len(pannelli) + 80,
            shapes=fasce,
            margin=dict(l=8, r=8, t=28, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
            hovermode="x unified",
            hoverlabel=dict(font_size=11) if compatto else None,
        )
        # Griglia e assi in secondo piano: le linee dei dati devono essere la cosa piu' evidente.
        fig.update_xaxes(showgrid=False, showspikes=True, spikemode="across", spikethickness=1)
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)

    # ======================================
    # Creazione del DataFrame finale con le operazioni
    if operations:
        trades_df = pd.DataFrame(operations)
        # Aggiungiamo qualche metrica sul periodo analizzato
        apertura = df["Open"].iloc[0]  # Prezzo di apertura (prima candela)
        chiusura = df["Close"].iloc[-1]  # Prezzo di chiusura (ultima candela)
        high_max = df["High"].max()
        low_min = df["Low"].min()
        # Variazione percentuale (close finale su open iniziale)
        variazione = (chiusura - apertura) / apertura * 100
        # Volatilità: std dei rendimenti "Close-to-Close", in termini %
        volatilita = df["Close"].pct_change().std() * 100
        # Inseriamo questi valori su ogni riga del DataFrame trades_df.
        trades_df["massimo"] = high_max
        trades_df["minimo"] = low_min
        trades_df["variazione(%)"] = variazione
        trades_df["volatilita(%)"] = volatilita
    else:
        # Nessun trade effettuato
        trades_df = pd.DataFrame(
            columns=["Buy_Time", "Buy_Price", "Sell_Time", "Sell_Price", "Quantity", "Profit", "Wallet_After"]
        )

    print(
        f"{wallet} USDC su {asset}, fee={fee_percent}%, {interval}, strategia: {strategia}, "
        f"profitto totale={round(trades_df['Profit'].sum())} USD"
    )

    return fig, trades_df, actual_hours


# -------------------------------------------------------------------------------------------------
# La seconda vista: la rotazione oraria
# -------------------------------------------------------------------------------------------------
# Non e' una voce del menu, e' un'altra pagina: il menu sceglie *quando* stare in un asset, la
# rotazione sceglie *quale* fra piu' asset, ogni ora. Il codice sta in `rotation_view` (widget,
# dati, grafici) e in `hourly_rotation` (la strategia, pura). Il 2026-12-02 ha sostituito la vista
# settimanale su `rotation.py`, che resta nel pacchetto per le misure di `ricerca-quant-ml.md`.


if __name__ == "__main__":
    st.set_page_config(
        page_title="CryptoFarm Simulator",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "df" not in st.session_state:
        st.session_state["df"] = None
    if "model" not in st.session_state:
        # Il modello e' opzionale: un clone del repository non ne ha (gli artefatti sono
        # gitignorati) e nemmeno l'immagine che va in produzione. Senza, la pagina serve
        # comunque tutte le strategie classiche, che dal modello non dipendono.
        #
        # `active_model_name` risponde senza sollevare; `load_signal_model` trova da solo il
        # formato dell'artefatto, cosi' cambiare famiglia di modello non tocca la dashboard.
        st.session_state["model"] = modello_di_sessione()

    text_placeholder = st.empty()
    fig_placeholder = st.empty()

    # --- Quale delle due viste ----------------------------------------------------------------
    # Non e' una strategia in piu' nel menu: e' un'altra domanda. Il menu sceglie *quando* stare
    # dentro un asset, la rotazione sceglie *quale* fra piu' asset, e le due non condividono ne'
    # i dati (una carica un simbolo, l'altra l'universo) ne' i controlli.
    modalita = st.sidebar.radio("View", options=config.ROTATION_MODES, index=0, horizontal=True)

    if modalita == config.ROTATION_MODES[1]:
        rotation_view.pagina(text_placeholder, fig_placeholder)
        st.stop()

    # --- Mercato ------------------------------------------------------------------------------
    st.sidebar.header("Market")
    col1, col2 = st.sidebar.columns(2)
    asset = col1.text_input(label="Asset", placeholder="e.g. BTC, ETH, XRP...", max_chars=8, value=config.ASSET)
    currency = col2.text_input(
        label="Currency", placeholder="e.g. USDC, USDT, EUR...", max_chars=8, value=config.CURRENCY
    )
    interval = col1.selectbox(label="Candle interval", options=config.INTERVALS, index=config.INTERVAL_INDEX)
    time_hours = col2.number_input(label="Hours of history", **config.TIME_HOURS)
    symbol = asset + currency
    wallet = st.sidebar.number_input(label=f"Wallet ({currency})", **config.WALLET)
    fee_percent = st.sidebar.number_input(
        label="Fee per leg %",
        help="0.02% is the Binance USD-M futures maker fee at VIP 0. It assumes the limit order fills.",
        **config.FEE_PERCENT.widget,
    )

    if st.sidebar.button("FETCH CANDLES", use_container_width=True, type="primary"):
        st.session_state["df"], _ = get_market_data(asset=symbol, interval=interval, time_hours=time_hours)

    # --- Strategia ----------------------------------------------------------------------------
    # `valori` nasce qui e non sotto i parametri: la modalita' della confluenza si sceglie nel
    # riquadro della strategia, perche' decide quali parametri contano e con che valore partono.
    valori: dict = {}
    st.sidebar.header("Strategy")
    strategia = st.sidebar.selectbox(
        label="Strategy",
        options=available_strategies(st.session_state["model"]),
        index=0,
        label_visibility="collapsed",
    )
    if st.session_state["model"] is None:
        st.sidebar.caption(
            f"«{config.AI_STRATEGY}» is not listed: no model in `{MODELS_DIR}`. "
            "Train one with `python -m cryptofarm.ml.trainer`."
        )
    # «ATR Bands» has a second page: the batch backtest against buy & hold over the local store
    # (`batch_view`, `batch_backtest`). It answers a different question from the chart below — how the
    # strategy does period after period over years, not on the hours just fetched — and it has its
    # own data (the local store) and controls, so it replaces the rest of the view while it is on.
    if strategia == config.ATR_BANDS_STRATEGY and st.sidebar.toggle(
        "Batch backtest vs buy & hold",
        key="atr_batch_backtest",
        help="3- and 6-month batches over the local candle store, with and without the bear-market gate G.",
    ):
        batch_view.pagina(text_placeholder, fig_placeholder, symbol, interval)
        st.stop()
    voce = panels.STRATEGIE.get(strategia)
    if voce is not None and voce.note:
        st.sidebar.caption(voce.note)
    if strategia == config.CONFLUENCE_STRATEGY:
        # Quali sono davvero i quattro piani a questo intervallo, e quanta storia chiedono. Sono
        # aggregazioni delle candele caricate (`resample_klines`), non scarichi separati: senza
        # dirlo, «timeframe piu' grandi» resta una promessa che non si vede da nessuna parte.
        scala = confluence.piani(interval)
        st.sidebar.caption(
            "Planes: " + " → ".join(f"{nome} {passo}" for nome, passo in scala.items()) + ". "
            "They are resampled from the loaded candles, not fetched separately."
        )
        ore = confluence.ore_richieste(interval, int(config.CONF_REGIME_EMA.value))
        st.sidebar.caption(
            f"The regime gate needs about **{ore} hours** of history at {interval} before it can "
            "open at all. With less, there are no trades and the reason is history, not the rules."
        )
        fuori = confluence.scala_fuori_misura(interval)
        if fuori:
            st.sidebar.warning(f"{interval}: {fuori}. Use 15m, 30m or 1h.")
        # Le due macchine di esecuzione. E' la prima scelta da fare, prima di ogni parametro,
        # perche' cambia **quali** parametri contano: in «inversione» isteresi, pazienza, barre
        # minime, ampiezza, innesco e cancello non vengono nemmeno letti.
        valori["CONF_MODALITA"] = st.sidebar.radio(
            "Execution",
            confluence.MODALITA,
            index=confluence.MODALITA.index(str(config.CONF_MODALITA)),
            format_func=lambda m: {"cancello": "Gated (measured)", "inversione": "Always in (reversal)"}[m],
            key=f"modalita_{interval}",
            horizontal=True,
        )
        if valori["CONF_MODALITA"] == "inversione":
            st.sidebar.caption(
                "Always long or short, never flat: the score crossing **−threshold** goes long, "
                "crossing **+threshold** flips to short, and nothing happens in between — so a "
                "trade lasts from one crossing to the opposite one. The threshold is symmetric "
                "and the macro discount is off. Short selling is forced on.\n\n"
                "**The trailing stop starts off here** (multiplier 0), and that is the difference "
                "between this machine and the gated one: here the stop *reverses* instead of "
                "closing, so every time it fires it opens the next trade. Measured on BTCUSDT at "
                "15m: at 3 ATR it decided **95% of the flips** — 5,056 of 5,328 — with a 3.5-hour "
                "median hold and the capital down 99%. Turn it on knowing it, not by default.\n\n"
                "**Measured, and it loses.** Fifteen assets, 15m, threshold swept from 0.05 to "
                "0.70: every value that trades loses on the median out of sample, and no value "
                "is picked by both 2021–2023 and 2024–2026, so the threshold keeps its "
                "hand-written default. The direction is not the defect — inverting every position "
                "is far worse (−81% against −8% gross) and winners are 1.8× losers — but the hit "
                "rate is 33.7% against the 35.5% that payoff needs, and an always-in machine pays "
                "carry every day. See `.claude/docs/strategia-confluenza.md`."
            )
        else:
            st.sidebar.caption(
                "Out of the market by default; enters when gate, score, breadth and trigger agree, "
                "and leaves on the stop, the hysteresis band or the gate. This is the one measured "
                "over fifteen assets and seven years."
            )
    elif strategia == config.ZONE_STRATEGY:
        # Le zone valgono ciascuna a un intervallo: il selettore offre solo quelle misurate qui, e il
        # registro mostra gli indicatori delle sole zone scelte.
        valori["INTERVALLO"] = interval
        valide = zone_signals.validi(interval)
        if not valide:
            st.sidebar.warning(
                f"No zone was measured at {interval}: the ten were measured at 15m, and the Bollinger width "
                "also at 5m. Nothing is marked here."
            )
        valori["ZONE_SIGNALS"] = st.sidebar.multiselect(
            "Zones",
            options=valide,
            default=valide,
            format_func=lambda chiave: zone_signals.SEGNALI[chiave].nome,
            key=f"zone_{interval}",
        )
        base = zone_signals.base_di(symbol)
        prima = zone_signals.SEGNALI[valide[0]] if valide else None
        w = zone_signals.finestra(prima, panels.valori_predefiniti()) if prima else 0
        if prima and zone_signals.soglia(base, valide[0], w, float(config.ZONE_TAIL.value)) is None:
            st.sidebar.warning(
                f"{base} has no 2017-2020 candles in the local store, so the zones have "
                "no edge and nothing is marked. Run `python -m cryptofarm.data.klines --update`."
            )
    elif voce is None:
        st.sidebar.caption("No strategy selected: every available indicator is shown.")

    # --- Parametri, solo quelli che servono ---------------------------------------------------
    # I widget nascono da `panels.gruppi_di`: cambiando strategia cambiano i riquadri, e un
    # parametro che la strategia scelta non usa non compare. Chi non ha widget resta al suo valore
    # iniziale, che e' cio' che `trading_analysis` usa per gli indicatori non mostrati.
    #
    # I valori iniziali dipendono dall'intervallo, perche' le finestre si contano in **barre**: la
    # stessa regola vuole un canale di 20 barre a un giorno e di 150 a un'ora per coprire lo stesso
    # tratto di calendario. La chiave del widget include l'intervallo apposta -- Streamlit conserva
    # lo stato di un widget con la stessa chiave, quindi senza, cambiando intervallo, i campi
    # resterebbero fermi sui valori del precedente e il default misurato non comparirebbe mai.
    st.sidebar.header("Parameters")
    misurati = panels.valori_misurati(strategia, interval)
    # At 15m «ATR Bands» starts from the tested baseline, not from the tuned values: no "·" on those.
    base = config.ATR_BANDS_BASE.get(interval, {}) if strategia == config.ATR_BANDS_STRATEGY else {}
    misurati = {nome: v for nome, v in misurati.items() if nome not in base}
    ancora = panels.ancora_di(interval)
    # La modalita' e' gia' stata scelta sopra, ed e' voluto: decide **quali** parametri contano e
    # con che valore partono -- lo stop a 3 ATR in «cancello» e a 0 in «inversione», dove
    # ribalterebbe invece di chiudere. Passarla qui e' cio' che fa arrivare quel default ai widget.
    modalita_scelta = str(valori.get("CONF_MODALITA", ""))
    iniziali = panels.valori_predefiniti(strategia, interval, modalita_scelta)
    valori.update({nome: valore for nome, valore in iniziali.items() if nome not in valori})
    # La chiave del widget include la modalita' per la stessa ragione per cui include l'intervallo:
    # Streamlit conserva lo stato di un widget con la stessa chiave, quindi senza, passando da
    # «cancello» a «inversione» i campi resterebbero fermi sui numeri dell'altra macchina e il
    # default della modalita' non comparirebbe mai. E' lo stesso difetto invisibile alla lettura
    # che l'intervallo ha gia' avuto, e `AppTest` non lo vede perche' ricostruisce lo stato a ogni
    # esecuzione: il test asserisce sulla **chiave**, non sul valore.
    suffisso = f"_{modalita_scelta}" if modalita_scelta else ""
    for titolo, nomi in panels.gruppi_di(strategia, valori):
        with st.sidebar.expander(titolo, expanded=True):
            colonne = st.columns(2)
            for posizione, nome in enumerate(nomi):
                campo = getattr(config, nome)
                etichetta = panels.ETICHETTE[nome] + (" ·" if nome in misurati else "")
                valori[nome] = colonne[posizione % 2].number_input(
                    label=etichetta,
                    key=f"par_{nome}_{interval}{suffisso}",
                    **{**campo.widget, "value": type(campo.value)(iniziali[nome])},
                )

    if base:
        st.sidebar.caption(
            f"Starting values at {interval}: the tested «ATR Bands» baseline, KAMA {base['EMA_SHORT']} "
            f"({base['KAMA_POW1']}/{base['KAMA_POW2']}), ATR {base['ATR_WINDOW']} × {base['ATR_MULTIPLIER']:g} — "
            "the one the batch backtest measures."
        )
    if misurati:
        st.sidebar.caption(
            f"· = starting value measured on five assets at {ancora}"
            + (f" (nearest measured interval to {interval})" if ancora != interval else "")
            + ". It is the value whose **median rank** is highest, not the one from the "
            "best-performing configuration — picking that transfers worse than picking at random."
        )
    elif ancora and not base:
        st.sidebar.caption(f"No parameter of this strategy discriminated at {ancora}: the hand-written defaults stand.")

    if strategia == "Squeeze Breakout":
        valori["CONFIRM_VOLUME"] = st.sidebar.checkbox(
            "Require volume confirmation", value=bool(iniziali["CONFIRM_VOLUME"]), key=f"vol_{interval}"
        )
    if strategia == "ATR Bands":
        esecuzioni = list(config.ATR_BANDS_EXECUTIONS)
        valori["ATR_BANDS_EXECUTION"] = st.sidebar.selectbox(
            "Execution",
            options=esecuzioni,
            index=esecuzioni.index(iniziali["ATR_BANDS_EXECUTION"]),
            format_func=config.ATR_BANDS_EXECUTIONS.get,
            key=f"atr_execution_{interval}",
        )
        st.sidebar.caption(
            "**Close**: the bar closes with its low on the lower band (high on the upper one) and the "
            "trade fills at that close — a market order, so a taker fee. **Live band**: inside the bar "
            "the band is recomputed with the running price as the close, and the order fills where the "
            "price meets that moving band; green bars are assumed to go open→low→high→close, red ones "
            "open→high→low→close. **Previous bar's band**: a limit order resting at the bands of the last "
            "closed bar, filled when the price reaches them, at the open on a gap — what a bot would place."
        )
        stops = list(config.ATR_BANDS_STOPS)
        valori["ATR_BANDS_STOP"] = st.sidebar.selectbox(
            "Defensive stop",
            options=stops,
            index=stops.index(iniziali["ATR_BANDS_STOP"]),
            format_func=config.ATR_BANDS_STOPS.get,
            key=f"atr_stop_{interval}",
        )
        if valori["ATR_BANDS_STOP"] == "atr":
            valori["ATR_STOP_MULTIPLIER"] = st.sidebar.number_input(
                "Stop: ATR under KAMA",
                key=f"atr_stop_k_{interval}",
                **config.ATR_STOP_MULTIPLIER._replace(value=float(iniziali["ATR_STOP_MULTIPLIER"])).widget,
            )
        elif valori["ATR_BANDS_STOP"] == "percentuale":
            valori["ATR_STOP_PERCENT"] = st.sidebar.number_input(
                "Stop: % under the entry",
                key=f"atr_stop_p_{interval}",
                **config.ATR_STOP_PERCENT._replace(value=float(iniziali["ATR_STOP_PERCENT"])).widget,
            )
        st.sidebar.caption(
            "**Defensive stop**: a close under the level sells at the **next open** (a market order, taker), "
            "and no new entry is taken until a bar's high reaches KAMA again. The disarm is what works: the "
            "same stop without it buys the next band touch and is stopped again. Measured on BTC 2021-2023 "
            "with the gate G: KAMA − 6·ATR took the total from +57% to +68% and the drawdown from 38% to 25%; "
            "no fixed % from 3 to 6 did better. The page charges every leg the same fee, so the stop's "
            "taker cost is not in the numbers below."
        )
        valori["ATR_BANDS_G"] = st.sidebar.toggle(
            "Bear-market gate G",
            value=bool(iniziali["ATR_BANDS_G"]),
            key=f"atr_g_{interval}",
            help="No new entry while BTC's daily close is under its 100-day mean. Open trades are not touched.",
        )
        valori["ATR_BANDS_TURTLE"] = st.sidebar.toggle(
            "Turtle trend hold",
            value=bool(iniziali["ATR_BANDS_TURTLE"]),
            key=f"atr_turtle_{interval}",
            help="While BTC's daily close is in a Turtle trend the upper band does not sell.",
        )
        st.sidebar.caption(
            "Both read **BTC's daily close**, the last one closed, whatever the asset. **G** blocks new entries "
            "while BTC is under its 100-day mean. **Turtle** turns on at the highest close of 20 days and off at the "
            "lowest of 10; while on, the upper band does not sell and the trade rides until the defensive stop or "
            "the first band touch after it turns off. Entries and the stop are not touched. On BTC 15m since 2017, "
            "3-month batches, with the stop: ATR +59%, DD 76% · + G +354%, DD 57% · + Turtle +1,164%, DD 72% · "
            "both +2,892%, DD 53% (buy & hold +556%). Both are on by default; the Turtle was chosen on that same "
            "history and confirmed on ETH. "
            f"They need {config.ATR_FILTER_WARMUP_DAYS} days of daily candles before the first one, fetched on "
            "their own; G is closed and Turtle off until they exist."
        )
    if strategia == "Ichimoku Trend":
        valori["REQUIRE_CLOUD"] = st.sidebar.checkbox(
            "Require cloud confirmation", value=bool(iniziali["REQUIRE_CLOUD"]), key=f"cloud_{interval}"
        )
    if strategia == config.STRUCTURE_STRATEGY:
        for nome, etichetta in (
            ("SWING_CHOCH", "Only the first after a change of character"),
            ("SWING_ALIGNED", "Only with the level above"),
            ("SWING_SHORT", "Trade the short side"),
        ):
            valori[nome] = st.sidebar.checkbox(etichetta, value=bool(iniziali[nome]), key=f"{nome}_{interval}")
        livello = int(valori["SWING_LEVEL"])
        ore = swing_structure.HORIZON[livello] * interval_to_minutes(interval) / 60
        st.sidebar.caption(
            f"Level {livello} legs last about {swing_structure.HORIZON[livello]} bars, **{ore:.0f} hours** here, "
            "and each level is about 3.2 times the one below; a trade ends after that many bars at most. "
            "Off, the first switch takes every higher low of an up structure and the second ignores the level "
            "above: both lost on 2023-2026. With shorts on, the account runs on the long/short engine, carry "
            "included. Measured at 15m and 1h; at 1h nothing held on 2023-2026."
        )
    if strategia == config.CONFLUENCE_STRATEGY:
        valori["CONF_IN_FORMAZIONE"] = st.sidebar.checkbox(
            "React inside forming higher-plane bars",
            value=bool(iniziali["CONF_IN_FORMAZIONE"]),
            key=f"forming_{interval}",
        )
        st.sidebar.caption(
            "On, the regime gate and the structure compare **the price now** with the closed "
            "higher-plane average — what the live bot sees mid-period. Off, they wait for the "
            "long bar to close: it is the ablation that measures what reacting early is worth. "
            "The seven voters decide at their own close either way."
        )
    # --- L'etichetta del modello, a richiesta -------------------------------------------------
    # Non e' una strategia e non entra in nessun conto: e' la domanda che il modello a swing viene
    # addestrato a rispondere, disegnata sulle stesse candele. Serve a guardarla prima di decidere
    # come cambiarla.
    valori["MOSTRA_ETICHETTA"] = st.sidebar.checkbox(
        "Show the swing model's target", value=False, key=f"target_{interval}"
    )
    if valori["MOSTRA_ETICHETTA"]:
        colonne = st.sidebar.columns(2)
        for nome in ("SWING_TARGET_WINDOW", "SWING_TARGET_TEMPO"):
            valori[nome] = colonne[nome == "SWING_TARGET_TEMPO"].number_input(
                label=panels.ETICHETTE[nome],
                key=f"par_{nome}_{interval}",
                **getattr(config, nome).widget,
            )
        finestra = int(valori["SWING_TARGET_WINDOW"])
        tempo = float(valori["SWING_TARGET_TEMPO"])
        ore = finestra * interval_to_minutes(interval) / 60
        st.sidebar.caption(
            f"-1 on a local low, +1 on the next local high, and it slides in between. An extreme "
            f"is the highest close among the {finestra} bars each side, here **{ore:.0f} hours** "
            f"each side. How far along the leg is **{tempo:.0%} elapsed bars** and "
            f"{1 - tempo:.0%} price, so a price that stalls still moves towards the extreme that "
            "is coming — that time weighting is what makes the label lead the price instead of "
            "following it. The value at an extreme is not always 1: it grows with how far the "
            "swing reaches beyond the local noise. It looks ahead to the next extreme, so the "
            "tail is empty and no strategy can trade it."
        )
        addestrato = signals.swing_etichetta_addestrata()
        if addestrato and (
            int(addestrato.get("window", finestra)) != finestra
            or abs(float(addestrato.get("peso_tempo", tempo)) - tempo) > 1e-9
        ):
            st.sidebar.caption(
                f":orange[The loaded model was trained on window "
                f"{int(addestrato['window'])} / time weight {float(addestrato['peso_tempo']):.2f}, "
                "so the curve drawn is not the one it learned.]"
            )
    valori["MODELLO"] = st.session_state["model"]

    # --- Quale dei due modelli d'ingresso -----------------------------------------------------
    # I due artefatti sono la stessa famiglia su due orizzonti, e in servizio lavorano insieme: il
    # veloce opera, il lento gli fa da cancello. Qui si puo' invece guardarli **uno alla volta**,
    # che e' l'unico modo di vedere in che cosa differiscono su queste candele.
    valori["FAMIGLIA"] = ""
    candele = st.session_state["df"]
    if strategia == config.AI_STRATEGY and (scelte := modelli_dingresso()):
        etichetta = list(scelte)[0]
        if len(scelte) > 1:
            etichetta = st.sidebar.radio(
                "Entry model", options=list(scelte), index=0, horizontal=True, key=f"famiglia_{interval}"
            )
        valori["FAMIGLIA"] = scelte[etichetta]
        valori["MODELLO"] = signals.entry_model(valori["FAMIGLIA"])
        servizio = signals.entry_metadata(valori["FAMIGLIA"])
        qui = f" (**{signals.entry_tenuta(candele.index, servizio)}** here)" if candele is not None else ""
        st.sidebar.caption(
            f"Threshold **{servizio.get('soglia', float('nan')):+.4f}** log-return, holding "
            f"**{int(servizio.get('tenuta', 0))}** 5m bars{qui}. Both come from the artifact. "
            "Picked alone, the slow model is a strategy of its own; served together it only gates "
            "the fast one's entries."
        )
        fuori = signals.entry_fuori_misura(candele.index) if candele is not None else ""
        if fuori:
            st.sidebar.warning(f"No signals here: {fuori}.")

    # --- La previsione del modello, a richiesta -----------------------------------------------
    # Sta accanto alla sua etichetta e nella stessa unita', non sul riquadro dello swing target:
    # quello vive in [-1, 1] e schiaccerebbe dei rendimenti dell'ordine del centesimo.
    valori["MOSTRA_PREVISIONE"] = False
    if valori["FAMIGLIA"]:
        valori["MOSTRA_PREVISIONE"] = st.sidebar.checkbox(
            "Show prediction vs realised return", value=False, key=f"previsione_{interval}"
        )
        if valori["MOSTRA_PREVISIONE"]:
            st.sidebar.caption(
                "Blue is what the model predicts on each candle; green is what actually happened "
                "over the same span, which is the number it was trained on and looks ahead, so "
                "the tail is empty. The dashed line is the buy threshold: how far blue stays "
                "below it is why the strategy trades rarely. **The two curves barely track each "
                "other, and that is the model** — rank IC is +0.007 over all bars, but above the "
                "line the realised return averages +2.0% against -0.004% over all bars. The edge "
                "is in the tail, not in the fit."
            )

    # --- Dati e visualizzazione ---------------------------------------------------------------
    st.sidebar.header("Data")
    show_graph = st.sidebar.checkbox(label="Show chart", value=config.SHOW_GRAPHS)
    with st.sidebar.expander("Other sources", expanded=False):
        csv_file = st.text_input(label="CSV file", value=config.CSV_FILE)
        if st.button("Load from CSV", use_container_width=True):
            letto = pd.read_csv(csv_file)
            letto.set_index("Open time", inplace=True)
            st.session_state["df"] = letto[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        col1, col2 = st.columns(2)
        start_date = col1.date_input(label="From")
        end_date = col2.date_input(label="To")
        if st.button("Fetch by date range", use_container_width=True):
            st.session_state["df"], _ = get_market_data_between_dates(
                asset=symbol, interval=interval, start_date=start_date, end_date=end_date
            )
        if st.session_state["df"] is not None and st.button("Show raw table", use_container_width=True):
            st.write(st.session_state["df"])

    # --- Risultato ----------------------------------------------------------------------------
    if st.session_state["df"] is None:
        text_placeholder.info("Fetch candles to get started.")
    elif st.session_state["df"].empty:
        # A date range with no candles on the exchange (before the listing, or From = To) comes back
        # as an empty frame: nothing to compute, and every indicator would fail on its first bar.
        text_placeholder.warning("No candles for this symbol and range: pick an earlier start or a wider range.")
    else:
        fig, trades_df, actual_hours = trading_analysis(
            asset=symbol,
            interval=interval,
            wallet=wallet,
            valori=valori,
            strategia=strategia,
            time_hours=time_hours,
            fee_percent=fee_percent,
            market_data=st.session_state["df"],
        )
        with text_placeholder.container():
            if strategia == config.ZONE_STRATEGY:
                # Nessuna operazione: si contano le candele marcate, zona per zona, sulle candele caricate.
                marcate = {
                    traccia.name: int(np.isfinite(np.asarray(traccia.y, dtype=float)).sum())
                    for traccia in fig.data
                    if traccia.legendgroup == "zona_segnali"
                }
                st.subheader("Marked candles")
                if marcate and not any(marcate.values()):
                    st.info(
                        "No candle here is in a zone. The tails are the 1% of 2017-2020, when a 15m candle moved "
                        "twice as much as now: on BTC they fire a few times a quarter. Load more hours of history."
                    )
                if marcate:
                    st.dataframe(
                        pd.DataFrame({"Zone": list(marcate), "Candles": list(marcate.values())}),
                        hide_index=True,
                        use_container_width=True,
                    )
                st.caption(
                    "Each zone was measured long: enter at the open of the second candle after the mark, hold the "
                    "candles shown in reports/zones_study_project.html. No trade is simulated here."
                )
            elif trades_df.empty:
                st.subheader("Trades")
                st.info("No trades with these parameters.")
                candele = len(st.session_state["df"])
                if candele < POCHE_CANDELE:
                    st.caption(
                        f"Only {candele} candles loaded: the indicators give no value until their window has "
                        "filled, tens to hundreds of bars. Load a longer range."
                    )
                if strategia == config.CONFLUENCE_STRATEGY and st.session_state["df"] is not None:
                    st.caption("Why: " + panels.diagnosi_confluenza(st.session_state["df"], valori, interval))
                if strategia == config.STRUCTURE_STRATEGY:
                    st.caption(
                        "About four trades a year per pair at 15m on level 4, and the level above has to be "
                        "built before the first one: load a year of history (8,760 hours)."
                    )
            else:
                st.subheader("Trades")
                profitto = trades_df["Profit"].sum()
                in_utile = len(trades_df[trades_df["Profit"] > 0])
                col1, col2, col3 = st.columns(3)
                col1.metric("Total profit", f"{profitto:.2f} {currency}")
                col2.metric("Trades", f"{len(trades_df)}")
                col3.metric("Win rate", f"{in_utile / len(trades_df) * 100:.1f}%")
            if strategia in panels.NUOVE_SENZA_MANTENIMENTO:
                st.caption(
                    "The page engine charges no daily carry and knows nothing about leverage: "
                    "these figures are more optimistic than the ones in `reports/lab_*.csv`."
                )
        if show_graph:
            fig_placeholder.plotly_chart(fig, use_container_width=True)
