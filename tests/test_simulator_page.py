"""La pagina come pagina, non come somma di funzioni.

Il guasto che ha tolto il simulatore dalla produzione non stava in un pezzo: stava
nell'assemblaggio. `load_signal_model()` chiamata senza condizione dentro `__main__` sollevava, e
la pagina non si apriva affatto -- mentre ogni funzione che ci girava dentro aveva i suoi test e
passavano tutti. `AppTest` esegue lo script come lo esegue Streamlit, quindi vede quel livello.

Non serve la rete: la vista a un asset parte senza candele e lo dice, e a quella di rotazione oraria
si iniettano candele sintetiche al posto dell'exchange (`market_data.get_universe_data`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cryptofarm.ml import signals
from cryptofarm.ml.signals import entry_model_disponibile
from cryptofarm.trading import config, confluence, market_data
from cryptofarm.trading import hourly_rotation as hr

PAGINA = "src/cryptofarm/trading/simulator.py"
ROTAZIONE = config.ROTATION_MODES[1]


@pytest.fixture
def pagina() -> AppTest:
    prova = AppTest.from_file(PAGINA, default_timeout=120)
    prova.run()
    return prova


def test_la_pagina_si_apre(pagina: AppTest) -> None:
    """Senza candele non c'e' niente da simulare, ma la pagina deve esistere lo stesso."""
    assert not pagina.exception
    assert pagina.radio[0].options == config.ROTATION_MODES


def test_la_vista_a_un_asset_chiede_le_candele(pagina: AppTest) -> None:
    assert any("Fetch candles" in info.value for info in pagina.info)


def test_il_menu_offre_solo_le_strategie_del_registro(pagina: AppTest) -> None:
    """Il menu della pagina viva, non la lista in `config`: e' l'unico modo di vedere il filtro
    che toglie la voce AI quando il modello non c'e'."""
    menu = next(box for box in pagina.selectbox if box.label == "Strategy")
    assert set(menu.options) <= set(config.STRATEGIES)
    assert "Trend Pullback" not in menu.options  # tolta dal menu sulle misure fuori campione
    assert "Close RSI Reverse" in menu.options  # rimessa sulle stesse


def test_cambiare_intervallo_ricarica_i_valori_di_partenza(pagina: AppTest) -> None:
    """Il difetto che questa asserzione previene e' invisibile leggendo il codice.

    Streamlit conserva lo stato di un widget con la stessa chiave: senza l'intervallo dentro la
    chiave, cambiando timeframe i campi restavano fermi sui numeri del precedente e il default
    misurato non compariva mai. La pagina sembrava funzionare.
    """
    menu = next(box for box in pagina.selectbox if box.label == "Strategy")
    menu.set_value("Donchian Breakout").run()

    def canale(intervallo: str) -> tuple:
        """Valore e chiave letti **subito**: gli elementi di `AppTest` si rilegano al run corrente,
        quindi tenerne uno da parte e confrontarlo dopo un altro `run()` non misura niente."""
        next(b for b in pagina.selectbox if b.label == "Candle interval").set_value(intervallo).run()
        campo = next(n for n in pagina.number_input if n.label.startswith("Channel length"))
        return campo.value, campo.key

    (valore_ora, chiave_ora), (valore_giorno, chiave_giorno) = canale("1h"), canale("1d")
    assert valore_ora > valore_giorno
    # L'asserzione che conta e' questa, e va scritta sulla **chiave**: `AppTest` ricostruisce lo
    # stato a ogni `run()`, quindi il solo confronto fra i valori passa anche con la chiave
    # sbagliata -- verificato togliendo l'intervallo dalla chiave. In un browser vero no: li' la
    # sessione sopravvive, lo stato memorizzato vince sul valore iniziale, e i campi resterebbero
    # fermi sui numeri dell'intervallo precedente.
    assert chiave_ora != chiave_giorno, "la chiave del widget non porta l'intervallo"
    assert chiave_ora.endswith("_1h") and chiave_giorno.endswith("_1d")


def _universo_finto(simboli: tuple[str, ...], interval: str, ore: int) -> tuple[dict, dict]:
    """Candele sintetiche al posto del REST: stessa firma e stessa forma di `get_universe_data`."""
    passo = "1D" if interval == "1d" else "1h"
    barre = max(ore // 24, 2) if interval == "1d" else ore
    fine = pd.Timestamp("2026-11-30 23:00") if interval == "1h" else pd.Timestamp("2026-11-30")
    indice = pd.date_range(end=fine, periods=barre, freq=passo, name="Open time")
    uscita = {}
    for numero, simbolo in enumerate(simboli):
        rng = np.random.default_rng(numero + (100 if interval == "1d" else 0))
        deriva = 0.002 if interval == "1d" else 0.00004 * (numero - 2)
        close = 100 * np.exp(np.cumsum(deriva + rng.normal(0, 0.006 if interval == "1h" else 0.02, barre)))
        open_ = np.r_[close[0], close[:-1]]
        spread = np.abs(rng.normal(0, 0.003, barre)) * close
        uscita[simbolo] = pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) + spread,
                "Low": np.minimum(open_, close) - spread,
                "Close": close,
                "Volume": rng.uniform(100, 1000, barre),
            },
            index=indice,
        )
    return uscita, {}


def _vista_oraria(monkeypatch, sorgente, scarica: bool = True) -> AppTest:
    # Si sostituisce la funzione del modulo `market_data`, non quella della pagina: `AppTest` esegue
    # lo script in un suo spazio dei nomi, ma i moduli importati sono condivisi. La cache si svuota
    # prima e dopo, per non portare candele da un test all'altro.
    monkeypatch.setattr(market_data, "get_universe_data", sorgente)
    st.cache_data.clear()
    prova = AppTest.from_file(PAGINA, default_timeout=180)
    prova.run()
    prova.radio[0].set_value(ROTAZIONE).run()
    if scarica:
        _premi_fetch(prova)
    st.cache_data.clear()
    return prova


def _premi_fetch(prova: AppTest) -> None:
    next(b for b in prova.button if b.label == "FETCH CANDLES").click().run()


def test_la_vista_oraria_mostra_riepilogo_grafici_e_operazioni(monkeypatch) -> None:
    prova = _vista_oraria(monkeypatch, _universo_finto)
    assert not prova.exception, prova.exception
    etichette = {metrica.label for metrica in prova.metric}
    assert {"Return", "Trades", "Max drawdown", "Equal-weight universe", "BTC held", "Maker fill rate"} <= etichette
    # Capitale, posizioni tenute, candele: tre figure. La heatmap della classifica non c'e' piu'
    # (illeggibile): al suo posto la timeline delle posizioni e la classifica dell'ultima ora.
    figure = prova.get("plotly_chart")
    assert len(figure) == 3
    classifica = prova.dataframe[0].value
    assert list(classifica["Asset"])[:1] and {"Rank", "Score", "Eligible", "Held"} <= set(classifica.columns)
    # La barra laterale ha i controlli concordati, tenuta minima spenta compresa.
    caselle = {c.label: c.value for c in prova.checkbox}
    assert caselle["Minimum hold"] is False and caselle["Stay out in bear markets"] is True
    scelti = next(m for m in prova.multiselect if m.label == "Assets")
    assert tuple(scelti.value) == hr.UNIVERSO_PREDEFINITO


def _universo_fra_date(simboli: tuple[str, ...], interval: str, inizio: str, fine: str) -> tuple[dict, dict]:
    """Come `_universo_finto`, ma fra due date: la forma di `get_universe_data_between`."""
    passo = pd.Timedelta(days=1) if interval == "1d" else pd.Timedelta(hours=1)
    ore = int((pd.Timestamp(fine) - pd.Timestamp(inizio)) / pd.Timedelta(hours=1))
    candele, errori = _universo_finto(simboli, interval, ore)
    indice = pd.date_range(pd.Timestamp(inizio), pd.Timestamp(fine) - passo, freq=passo, name="Open time")
    uscita = {}
    for simbolo, frame in candele.items():
        frame = frame.iloc[-len(indice) :].copy()
        frame.index = indice[-len(frame) :]
        uscita[simbolo] = frame
    return uscita, errori


def test_la_vista_oraria_per_date_guarda_un_periodo_passato(monkeypatch) -> None:
    """In un mercato ribassista lungo le ultime ore non mostrano operazioni: serve poter scegliere le date."""
    monkeypatch.setattr(market_data, "get_universe_data_between", _universo_fra_date)
    prova = _vista_oraria(monkeypatch, _universo_finto)
    prova.radio[1].set_value("Date range").run()
    # Cambiare il periodo non scarica da se': lo dice, e mostra l'ultimo scarico finche' non si preme.
    assert any("press FETCH CANDLES" in info.value for info in prova.info)
    _premi_fetch(prova)
    st.cache_data.clear()
    assert not prova.exception, prova.exception
    etichette = {d.label for d in prova.date_input}
    assert {"From", "To"} <= etichette
    assert {"Return", "Trades"} <= {metrica.label for metrica in prova.metric}
    assert not any("press FETCH CANDLES" in info.value for info in prova.info)
    # «From» dopo «To»: un avviso, non un'eccezione.
    oggi = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize().date()
    next(d for d in prova.date_input if d.label == "From").set_value(oggi).run()
    next(d for d in prova.date_input if d.label == "To").set_value(oggi - pd.Timedelta(days=3)).run()
    _premi_fetch(prova)
    st.cache_data.clear()
    assert not prova.exception
    assert any("comes after" in avviso.value for avviso in prova.warning)


def test_la_vista_oraria_scarica_solo_col_bottone_e_una_volta(monkeypatch) -> None:
    """Il difetto che ha fatto bloccare l'IP da Binance: si scaricava a ogni ridisegno, e la chiave della
    cache conteneva il riscaldamento, che dipende dalle finestre degli indicatori. Ora si scarica solo
    con «FETCH CANDLES», e cambiare un parametro della strategia non chiede niente all'exchange."""
    chiamate = []

    def contando(simboli, interval, ore):
        chiamate.append((simboli, interval, ore))
        return _universo_finto(simboli, interval, ore)

    prova = _vista_oraria(monkeypatch, contando, scarica=False)
    assert not chiamate, "nothing must be downloaded before the button"
    assert any("FETCH CANDLES" in info.value for info in prova.info)
    assert not prova.metric
    _premi_fetch(prova)
    assert not prova.exception, prova.exception
    scaricati = len(chiamate)
    assert scaricati == 2  # one call for the hourly candles, one for the daily ones
    # Strategy and indicator parameters: no new download, the run uses the candles in the session.
    next(n for n in prova.number_input if n.label == "Assets held (k)").set_value(2).run()
    next(n for n in prova.number_input if n.label == "Volatility window (h)").set_value(96).run()
    next(c for c in prova.checkbox if c.label == "Breadth filter").check().run()
    st.cache_data.clear()
    assert not prova.exception, prova.exception
    assert len(chiamate) == scaricati
    assert {"Return", "Trades"} <= {metrica.label for metrica in prova.metric}


def test_un_blocco_di_binance_si_dice_e_non_si_insiste(monkeypatch) -> None:
    def bloccato(simboli, interval, ore):
        raise market_data.LimiteRichieste(
            "APIError(code=-1003): Way too much request weight used; IP banned until 1796219698234."
        )

    prova = _vista_oraria(monkeypatch, bloccato)
    assert not prova.exception, prova.exception
    errori = [e.value for e in prova.error]
    assert any("blocked this IP" in e and "2026-12-02 13:54" in e for e in errori), errori
    assert not prova.metric


def test_la_vista_oraria_senza_dati_avvisa_invece_di_rompersi(monkeypatch) -> None:
    """In produzione lo store manca e l'exchange puo' non rispondere: deve dirlo, non sollevare."""
    prova = _vista_oraria(monkeypatch, lambda simboli, interval, ore: ({}, {s: "unreachable" for s in simboli}))
    assert not prova.exception
    assert any("No BTC candles" in avviso.value for avviso in prova.warning), [w.value for w in prova.warning]
    assert not prova.metric


def test_la_confluenza_offre_l_interruttore_delle_barre_in_formazione(pagina: AppTest) -> None:
    """`CONF_IN_FORMAZIONE` decide se il cancello legge il prezzo di adesso o aspetta la chiusura
    del piano lungo: e' l'ablazione che il banco misura, e la pagina deve poterla girare.

    Finche' non aveva un widget non entrava nel dizionario della barra laterale, e
    `panels.diagnosi_confluenza` cadeva con `KeyError` proprio quando serviva -- senza operazioni.
    La chiave porta l'intervallo per la ragione di `test_cambiare_intervallo_ricarica_i_valori_di_partenza`.
    """
    menu = next(box for box in pagina.selectbox if box.label == "Strategy")
    menu.set_value(config.CONFLUENCE_STRATEGY).run()

    intervallo = next(box for box in pagina.selectbox if box.label == "Candle interval").value
    interruttore = next(c for c in pagina.checkbox if c.label.startswith("React inside forming"))
    assert interruttore.value is config.CONF_IN_FORMAZIONE
    assert interruttore.key.endswith(f"_{intervallo}")


def test_cambiare_modalita_ricarica_i_valori_di_partenza(pagina: AppTest) -> None:
    """Lo stop vale 3 ATR dove chiude e 0 dove ribalta, e il campo deve seguirlo.

    Stesso difetto invisibile di `test_cambiare_intervallo_ricarica_i_valori_di_partenza`, su un
    altro asse: Streamlit conserva lo stato di un widget con la stessa chiave, quindi senza la
    modalita' dentro la chiave, passando a «inversione» il campo resterebbe sui 3 ATR dell'altra
    macchina -- dove lo stop non chiude ma **ribalta**, e a 3 ATR decide il 98% delle operazioni.

    L'asserzione che conta e' sulla **chiave**: `AppTest` ricostruisce lo stato a ogni `run()`,
    quindi il confronto fra i soli valori passa anche con la chiave sbagliata. Verificato
    togliendo la modalita' dalla chiave: i valori restano giusti e la chiave no.
    """
    next(box for box in pagina.selectbox if box.label == "Strategy").set_value(config.CONFLUENCE_STRATEGY).run()

    def stop(modalita: str) -> tuple:
        """Valore e chiave letti **subito**: gli elementi di `AppTest` si rilegano al run corrente."""
        next(r for r in pagina.radio if r.label == "Execution").set_value(modalita).run()
        campo = next(n for n in pagina.number_input if n.label.startswith("Stop distance"))
        return campo.value, campo.key

    (valore_cancello, chiave_cancello), (valore_inversione, chiave_inversione) = (
        stop("cancello"),
        stop("inversione"),
    )
    assert valore_cancello == confluence.STOP_PREDEFINITO["cancello"]
    assert valore_inversione == confluence.STOP_PREDEFINITO["inversione"]
    assert chiave_cancello != chiave_inversione, "la chiave del widget non porta la modalita'"
    assert chiave_cancello.endswith("_cancello") and chiave_inversione.endswith("_inversione")


@pytest.mark.skipif(
    not all(entry_model_disponibile(n) for n in (signals.ENTRY_VELOCE, signals.ENTRY_LENTO)),
    reason="servono entrambi gli artefatti d'ingresso, che il repository non traccia",
)
def test_la_strategia_ai_lascia_scegliere_fra_i_due_modelli(pagina: AppTest) -> None:
    """I due artefatti sono due strategie, non due tarature: la pagina deve poterle separare.

    In servizio lavorano insieme -- il veloce opera, il lento fa da cancello -- e messi insieme
    non si vede in cosa differiscano. Il riquadro della previsione e' l'altra meta': mostra sullo
    stesso asse cio' che il modello prevede e cio' che gli e' stato insegnato, e per farlo deve
    aprirsi senza sollevare, che e' il livello da cui e' passato il guasto in produzione.
    """
    menu = next(box for box in pagina.selectbox if box.label == "Strategy")
    menu.set_value(config.AI_STRATEGY).run()

    scelta = next(r for r in pagina.radio if r.label == "Entry model")
    assert list(scelta.options) == ["Fast (trades)", "Slow (gates)"]

    next(c for c in pagina.checkbox if c.label.startswith("Show prediction")).set_value(True).run()
    assert not pagina.exception

    scelta = next(r for r in pagina.radio if r.label == "Entry model")
    scelta.set_value("Slow (gates)").run()
    assert not pagina.exception


def test_la_struttura_degli_swing_opera_e_mostra_i_suoi_interruttori(pagina: AppTest) -> None:
    """The swing structure strategy, run by the page on synthetic candles: its three switches carry the
    interval in their key, and with shorts on it trades on the long/short engine without breaking."""
    import numpy as np

    rng = np.random.default_rng(5)
    close = 30_000 * np.exp(np.cumsum(rng.standard_t(3, 6000) * 0.004))
    idx = pd.date_range("2025-01-01", periods=len(close), freq="15min")
    candele = pd.DataFrame(
        {"Open": close, "High": close * 1.001, "Low": close * 0.999, "Close": close, "Volume": 1.0}, index=idx
    )
    pagina.session_state["df"] = candele
    next(box for box in pagina.selectbox if box.label == "Strategy").set_value(config.STRUCTURE_STRATEGY).run()
    next(n for n in pagina.number_input if n.label.startswith("Structure level")).set_value(2).run()

    assert not pagina.exception
    intervallo = next(box for box in pagina.selectbox if box.label == "Candle interval").value
    interruttori = [c for c in pagina.checkbox if c.key and c.key.startswith("SWING_")]
    assert len(interruttori) == 3 and all(c.key.endswith(f"_{intervallo}") for c in interruttori)
    assert any(m.label == "Trades" and int(m.value) > 0 for m in pagina.metric)


@pytest.mark.parametrize("esecuzione", list(config.ATR_BANDS_EXECUTIONS))
def test_le_bande_atr_operano_in_ogni_esecuzione(pagina: AppTest, esecuzione: str) -> None:
    """«ATR Bands» on synthetic candles in each execution: the selector carries the interval in its
    key, and the live band's parameter check passes with the sidebar's values."""
    rng = np.random.default_rng(9)
    passi = rng.normal(0, 0.01 / np.sqrt(12), 3000 * 12)
    percorso = 30_000 * np.exp(np.cumsum(passi)).reshape(3000, 12)
    apertura = np.r_[30_000.0, percorso[:-1, -1]]
    candele = pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(percorso.max(axis=1), apertura),
            "Low": np.minimum(percorso.min(axis=1), apertura),
            "Close": percorso[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2025-01-01", periods=3000, freq="15min"),
    )
    pagina.session_state["df"] = candele
    next(box for box in pagina.selectbox if box.label == "Strategy").set_value("ATR Bands").run()
    intervallo = next(box for box in pagina.selectbox if box.label == "Candle interval").value
    selettore = next(box for box in pagina.selectbox if box.label == "Execution")
    assert selettore.key == f"atr_execution_{intervallo}"
    assert selettore.options == list(config.ATR_BANDS_EXECUTIONS.values())
    selettore.set_value(esecuzione).run()

    assert not pagina.exception
    assert not any("Stop loss" in n.label for n in pagina.number_input)
    assert any(m.label == "Trades" and int(m.value) > 0 for m in pagina.metric)


@pytest.mark.parametrize("stop", list(config.ATR_BANDS_STOPS))
def test_lo_stop_difensivo_delle_bande_atr(pagina: AppTest, stop: str) -> None:
    """The defensive stop starts on «KAMA − k·ATR» with k = 6, carries the interval in its key, and the
    page runs in each mode with the right value field (`.claude/docs/atr-ride-exit.md` §2 E)."""
    rng = np.random.default_rng(9)
    percorso = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.01 / np.sqrt(12), 3000 * 12))).reshape(3000, 12)
    apertura = np.r_[30_000.0, percorso[:-1, -1]]
    pagina.session_state["df"] = pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(percorso.max(axis=1), apertura),
            "Low": np.minimum(percorso.min(axis=1), apertura),
            "Close": percorso[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2025-01-01", periods=3000, freq="15min"),
    )
    next(box for box in pagina.selectbox if box.label == "Strategy").set_value("ATR Bands").run()
    intervallo = next(box for box in pagina.selectbox if box.label == "Candle interval").value
    selettore = next(box for box in pagina.selectbox if box.label == "Defensive stop")
    assert selettore.key == f"atr_stop_{intervallo}"
    assert selettore.value == "atr"
    assert next(n for n in pagina.number_input if n.label == "Stop: ATR under KAMA").value == 6.0
    selettore.set_value(stop).run()

    assert not pagina.exception
    campi = {n.label for n in pagina.number_input}
    assert ("Stop: ATR under KAMA" in campi) == (stop == "atr")
    assert ("Stop: % under the entry" in campi) == (stop == "percentuale")
    assert any(m.label == "Trades" and int(m.value) > 0 for m in pagina.metric)


@pytest.mark.parametrize("candele", [0, 20])
def test_la_pagina_regge_poche_candele_o_nessuna(pagina: AppTest, candele: int) -> None:
    """A date range with no candles, or fewer than the indicators' windows: a message, never a traceback.

    With 20 daily candles `ta`'s ATR raised from its seed and took every strategy down (2026-12-06).
    """
    rng = np.random.default_rng(3)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.02, candele)))
    pagina.session_state["df"] = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1.0},
        index=pd.date_range("2017-11-05", periods=candele, freq="1D", name="Open time"),
    )
    pagina.run()
    opzioni = next(box for box in pagina.selectbox if box.label == "Strategy").options
    for strategia in [s for s in opzioni if s != config.AI_STRATEGY]:
        next(box for box in pagina.selectbox if box.label == "Strategy").set_value(strategia).run()
        assert not pagina.exception, (strategia, pagina.exception)
    if candele == 0:
        assert any("No candles for this symbol and range" in w.value for w in pagina.warning)


def _giornaliere_in_salita(asset: str, interval: str, start_date: str, end_date: str) -> tuple:
    """The exchange's BTC daily candles, replaced: a steady rise, so G is open and the Turtle on."""
    assert (asset, interval) == (config.ATR_FILTER_REFERENCE, "1d")
    giorni = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="1D", name="Open time")
    close = 20_000 * 1.004 ** np.arange(len(giorni))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=giorni), 0


def _rifiuto(**_kw) -> tuple:
    raise RuntimeError("exchange refused")


@pytest.mark.parametrize("sorgente", [_giornaliere_in_salita, _rifiuto])
def test_i_filtri_g_e_turtle_delle_bande_atr(monkeypatch, sorgente) -> None:
    """The two switches start off, carry the interval in their key, and the page runs with them on —
    and, when the exchange refuses the daily candles, says so and opens no trade instead of failing."""
    monkeypatch.setattr(market_data, "get_market_data_between_dates", sorgente)
    prova = AppTest.from_file(PAGINA, default_timeout=120)
    prova.run()
    rng = np.random.default_rng(9)
    percorso = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.01 / np.sqrt(12), 3000 * 12))).reshape(3000, 12)
    apertura = np.r_[30_000.0, percorso[:-1, -1]]
    prova.session_state["df"] = pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(percorso.max(axis=1), apertura),
            "Low": np.minimum(percorso.min(axis=1), apertura),
            "Close": percorso[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2025-01-01", periods=3000, freq="15min"),
    )
    next(box for box in prova.selectbox if box.label == "Strategy").set_value("ATR Bands").run()
    intervallo = next(box for box in prova.selectbox if box.label == "Candle interval").value
    rifiutato = sorgente is _rifiuto
    for etichetta, chiave in (("Bear-market gate G", "atr_g"), ("Turtle trend hold", "atr_turtle")):
        interruttore = next(t for t in prova.toggle if t.label == etichetta)
        assert interruttore.key == f"{chiave}_{intervallo}" and interruttore.value is False
        interruttore.set_value(True).run()
        assert not prova.exception
        assert any("G stays closed" in w.value for w in prova.warning) == rifiutato
        if chiave == "atr_g":  # G alone: the rising BTC keeps it open; refused, it stays closed
            scambi = [m for m in prova.metric if m.label == "Trades"]
            assert (not scambi) if rifiutato else int(scambi[0].value) > 0
    # With the Turtle on for the whole fake rise the one trade rides to the end and never closes: the
    # page counts closed trades, so there is nothing to assert on their number beyond running.
