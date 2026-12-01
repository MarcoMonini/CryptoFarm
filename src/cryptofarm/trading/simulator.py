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
from cryptofarm.trading import config, confluence, panels, rotation, swing_structure, zone_signals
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
        step=config.PSAR_STEP,
        max_step=config.PSAR_MAX_STEP,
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
# La seconda vista: rotazione fra asset
# -------------------------------------------------------------------------------------------------
# Non e' una voce del menu, e' un'altra pagina. Il menu sceglie *quando* stare in un asset; qui si
# sceglie *quale* fra piu' asset, e la domanda non e' esprimibile in `trading_analysis`, che carica
# un simbolo solo. I due riferimenti -- BTC tenuto fermo e l'universo a peso uguale tenuto fermo --
# sono disegnati sempre: il secondo e' quello che conta, perche' porta la stessa distorsione da
# sopravvivenza della rotazione.


@st.cache_data(ttl=3600, max_entries=8)
def universo_di_sessione(symbols: tuple[str, ...], interval: str, since: str) -> pd.DataFrame:
    """Le chiusure dell'universo, dallo store locale delle candele.

    Il tetto sulle voci c'e' per la stessa ragione degli altri quattro della cartella: i parametri
    arrivano dai widget, quindi la cardinalita' la decide chi muove i controlli.

    **Legge lo store, non la rete.** In produzione `market_data/` e' vuota (il piano non ha dischi
    persistenti), quindi la vista si spegne da sola invece di provare quindici scarichi.
    """
    return rotation.load_universe(list(symbols), interval, since)


def rotation_analysis(closes: pd.DataFrame, parametri: dict) -> tuple[go.Figure, dict, dict]:
    """La curva del capitale della rotazione contro i due riferimenti, piu' le metriche."""
    esito = rotation.backtest(
        closes,
        lookback=int(parametri["lookback"]),
        top=int(parametri["top"]),
        every=int(parametri["every"]),
        fee=float(parametri["fee"]),
        regime="btc" if parametri["regime"] else "none",
    )
    riferimenti = rotation.benchmarks(closes)

    fig = go.Figure()
    # Il capitale della rotazione e' l'unica linea che il lettore deve seguire: prende l'arancio,
    # i riferimenti restano blu, nella rampa chiaro/scuro che il registro usa per le serie
    # ordinate. Verde e rosso restano allo stato, come ovunque nella pagina.
    for nome, curva, colore, tratteggio in (
        ("BTC buy and hold", riferimenti.get("BTC comprare e tenere", {}).get("_equity"), panels.BLU_CHIARO, "dot"),
        ("Equal-weight universe", riferimenti["universo a peso uguale"]["_equity"], panels.BLU_SCURO, "dash"),
        ("Rotation", esito["_equity"], panels.ARANCIO, None),
    ):
        if curva is None:
            continue
        fig.add_trace(
            go.Scatter(
                x=closes.index,
                y=curva,
                name=nome,
                mode="lines",
                line={"color": colore, "width": 2.6 if tratteggio is None else 1.6, "dash": tratteggio},
            )
        )
    fig.update_layout(
        title="Capital, rebased to 100",
        template="plotly_dark",
        height=520,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_yaxes(type="log", title="Capital (log)")
    return fig, esito, riferimenti


def rotation_page(text_placeholder, fig_placeholder) -> None:
    """La barra laterale e il corpo della vista di rotazione."""
    st.sidebar.header("Universe")
    universo = st.sidebar.selectbox(label="Assets", options=config.ROTATION_UNIVERSES, index=0)
    interval = st.sidebar.selectbox(label="Candle interval", options=config.ROTATION_INTERVALS, index=1)
    since = st.sidebar.text_input(label="From", value=config.ROTATION_SINCE)
    if universo == "wide":
        st.sidebar.caption(
            "Measured: widening the universe **hurts**. Out of sample the median goes from +62% "
            "on the five majors to −0.9% on fifteen. It is here as the control that shows it."
        )

    st.sidebar.header("Rotation")
    parametri = {
        "lookback": st.sidebar.number_input(label="Lookback (bars)", **config.ROTATION_LOOKBACK.widget),
        "top": st.sidebar.number_input(label="Assets held", **config.ROTATION_TOP.widget),
        "every": st.sidebar.number_input(label="Rebalance every (bars)", **config.ROTATION_EVERY.widget),
        "fee": st.sidebar.number_input(label="Fee per leg %", **config.ROTATION_FEE.widget),
        "regime": st.sidebar.checkbox("Cash out when BTC is below its 50-bar average", value=True),
    }
    st.sidebar.caption(
        "These defaults are the **central** values, not a grid optimum. Picking the best "
        "in-sample configuration transfers worse than picking one at random (ρ = −0.69)."
    )

    closes = universo_di_sessione(tuple(rotation.UNIVERSI[universo]), interval, since)
    if closes.empty or closes.shape[1] < 2:
        text_placeholder.warning(
            "The candle store is empty or holds fewer than two assets. This view reads "
            "`market_data/`, not the exchange: fill it with "
            "`python -m cryptofarm.data.klines --update`."
        )
        return

    try:
        fig, esito, riferimenti = rotation_analysis(closes, parametri)
    except ValueError as errore:
        text_placeholder.warning(str(errore))
        return

    with text_placeholder.container():
        st.subheader("Rotation vs holding")
        colonne = st.columns(4)
        colonne[0].metric("Rotation", f"{esito['rendimento_%']:.1f}%", f"Sharpe {esito['Sharpe']:.2f}")
        universo_fermo = riferimenti["universo a peso uguale"]
        colonne[1].metric(
            "Equal-weight universe",
            f"{universo_fermo['rendimento_%']:.1f}%",
            f"Sharpe {universo_fermo['Sharpe']:.2f}",
        )
        btc_fermo = riferimenti.get("BTC comprare e tenere")
        if btc_fermo:
            colonne[2].metric(
                "BTC buy and hold",
                f"{btc_fermo['rendimento_%']:.1f}%",
                f"Sharpe {btc_fermo['Sharpe']:.2f}",
            )
        colonne[3].metric(
            "Max drawdown",
            f"{esito['drawdown_%']:.1f}%",
            f"{esito['drawdown_%'] - universo_fermo['drawdown_%']:+.1f} pts vs universe",
            delta_color="inverse",
        )
        st.caption(
            f"{esito['ribilanciamenti']} rebalances, turnover {esito['turnover_annuo']:.1f}× a year. "
            "The number to beat is the equal-weight universe, not BTC: it carries the same "
            "survivorship bias as the rotation, so the comparison isolates what the rotation adds."
        )

        if esito["_holdings"]:
            recenti = pd.DataFrame(
                [{"When": quando, "Held": ", ".join(nomi) or "cash"} for quando, nomi in esito["_holdings"][-8:]]
            )
            st.dataframe(recenti, use_container_width=True, hide_index=True)
        else:
            st.info("No asset ever had positive relative strength here: the portfolio stayed in cash.")

    fig_placeholder.plotly_chart(fig, use_container_width=True)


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
        rotation_page(text_placeholder, fig_placeholder)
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

    if misurati:
        st.sidebar.caption(
            f"· = starting value measured on five assets at {ancora}"
            + (f" (nearest measured interval to {interval})" if ancora != interval else "")
            + ". It is the value whose **median rank** is highest, not the one from the "
            "best-performing configuration — picking that transfers worse than picking at random."
        )
    elif ancora:
        st.sidebar.caption(f"No parameter of this strategy discriminated at {ancora}: the hand-written defaults stand.")

    if strategia == "Squeeze Breakout":
        valori["CONFIRM_VOLUME"] = st.sidebar.checkbox(
            "Require volume confirmation", value=bool(iniziali["CONFIRM_VOLUME"]), key=f"vol_{interval}"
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
