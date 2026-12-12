"""Chi usa cosa: il registro che lega ogni strategia ai suoi indicatori e parametri.

La pagina mostrava sempre tutto -- quindici colonne di indicatori nella barra laterale e una
dozzina di tracce nel grafico -- qualunque strategia fosse selezionata. "Trend Zones" legge due
medie e si vedeva accanto a StochRSI, TSI e tre RSI che non tocca; "Green Candles" non legge
nessun indicatore e li mostrava tutti.

Qui sta la mappa, in forma di dati. `simulator.py` la legge e si limita a disporre widget e
tracce: non contiene piu' ne' la catena di `if strategia == ...` ne' l'elenco fisso delle tracce.

**La mappa e' verificata a mano, non dedotta.** Uno scan statico delle colonne lette non basta:
`close_bullish_ema_simulation` prende le medie con `(df[c].to_numpy() for c in ("EMA20", ...))`,
uno slice variabile che nessuna analisi banale dell'albero sintattico vede, e quella strategia
sarebbe finita nel registro senza le sue tre medie.

**Le dipendenze contano piu' delle apparenze.** `Upper_Band`/`Lower_Band` sono
`KAMA +/- moltiplicatore * ATR`, e `KAMA` usa `ema_window`, cioe' il parametro "EMA Short". Una
strategia a bande come "Close ATR" dipende quindi da EMA Short, dalle due potenze di KAMA e dai
due parametri dell'ATR, anche se di medie non ne disegna nessuna: i `parametri` di `bande_atr` li
elencano tutti, altrimenti la barra laterale nasconderebbe un campo che muove le bande.

## La palette

Tre tinte, non di piu': sono le uniche tre che passano tutte le coppie del validatore su
superficie scura (blu/arancio/acqua, ΔE normale peggiore 20,9, ΔE per daltonismo 9,4). Il quarto
slot -- il giallo -- contro l'arancio scende a 4,8 per deuteranopia e 10,6 a colori pieni, cioe'
due serie che non si distinguono. Quando una vista ha bisogno di piu' di tre linee, la quarta
riusa una tinta cambiando tratteggio, mai una tinta nuova.

Le stesse tre tinte tornano in strategie diverse -- il canale di Donchian e' arancio dove non ci
sono bande, le bande sono arancio dove non c'e' un canale -- perche' due famiglie che non
compaiono mai nella stessa vista possono condividere una tinta senza ambiguita'. Verde e rosso
restano riservati allo stato (candele, acquisti, vendite) e non sono mai il colore di un
indicatore.

**L'acquamarina vive solo nei pannelli.** Sopra le candele e' troppo vicina al verde del corpo
rialzista: una linea di indicatore e una candela in salita si leggono come la stessa cosa. Gli
overlay usano quindi solo blu e arancio, e il terzo slot resta agli oscillatori, che stanno nel
loro riquadro dove le candele non ci sono. Un test lo tiene fermo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from cryptofarm.data.klines import interval_to_minutes
from cryptofarm.trading import config, confluence, strategies, strategies_ls, swing_structure, zone_signals
from cryptofarm.trading.indicators_extra import ExtraCache

# Le tre tinte categoriche, validate insieme sulla superficie scura di Streamlit.
BLU = "#3987e5"
ARANCIO = "#d95926"
ACQUA = "#199e70"

# Dentro una famiglia le serie sono **ordinate** -- corta, media e lunga si distinguono per la
# finestra, non per identita' -- e la codifica giusta per un ordine e' una rampa di chiarezza, non
# tre tratteggi della stessa tinta. Tre linee blu che differiscono solo per il tratteggio non si
# distinguono a colpo d'occhio: era il difetto della prima versione. Qui chiarezza e spessore
# crescono insieme alla finestra, cosi' due canali dicono la stessa cosa.
# Le due rampe passano tutti i controlli ordinali del validatore sulla superficie scura: chiarezza
# monotona, salti di almeno 0,06, estremo scuro sopra 2:1 di contrasto.
BLU_CHIARO = "#9ec5f4"
BLU_SCURO = "#184f95"
ARANCIO_CHIARO = "#f5a183"
ARANCIO_SCURO = "#8c3413"
FAMIGLIA_BLU = (BLU_CHIARO, BLU, BLU_SCURO)
FAMIGLIA_ARANCIO = (ARANCIO_CHIARO, ARANCIO, ARANCIO_SCURO)
# Stato: non sono mai il colore di un indicatore.
RIALZO = "#26a69a"
RIBASSO = "#ef5350"


@dataclass(frozen=True)
class Traccia:
    """Una serie del grafico: da dove viene e come si disegna."""

    serie: str
    nome: str
    colore: str
    tratteggio: str | None = None
    larghezza: float = 1.5
    modo: str = "lines"
    simbolo: str = "circle"
    dimensione: float = 5.0  # solo per i marcatori
    # Dichiara che la serie puo' mancare **legittimamente**, e non e' un dettaglio di disegno:
    # `simulator` salta da se' qualunque serie assente, quindi senza questo campo la differenza
    # fra «l'artefatto non c'e'» e «il nome della colonna e' sbagliato» non esiste piu' per
    # nessuno. E' il test che la legge, ed e' l'unico posto da cui si puo' leggere.
    condizionale: bool = False


@dataclass(frozen=True)
class Indicatore:
    """Un indicatore: i suoi parametri, dove si disegna, come si ricavano le sue serie.

    `pannello` a `None` significa sovrapposto alle candele; altrimenti e' il titolo del riquadro
    che l'indicatore si prende sotto il grafico principale.
    """

    etichetta: str
    parametri: tuple[str, ...]
    pannello: str | None
    serie: Callable[[pd.DataFrame, ExtraCache, dict], dict[str, pd.Series]]
    tracce: tuple[Traccia, ...]
    # `condizionale` dice che questo indicatore puo' legittimamente non disegnare niente su un
    # dato frame -- lo stop a trailing esiste solo dove c'e' una posizione aperta, e su una storia
    # in cui la strategia non e' mai entrata non esiste affatto. Serve al test che verifica che
    # ogni traccia dichiarata abbia davvero la sua serie: senza, quel test dovrebbe accettare il
    # dizionario vuoto da chiunque, e smetterebbe di intercettare il nome di colonna sbagliato che
    # e' la ragione per cui esiste.
    condizionale: bool = False
    # Cosa dice al passaggio del mouse: "value" il nome e il numero (il default di Plotly), "none" nulla --
    # per le linee che il grafico mostra gia' e che nel riquadro unificato lo allungherebbero, e per i
    # marcatori delle zone, che la riga della candela elenca da se'.
    hover: str = "value"


@dataclass(frozen=True)
class Strategia:
    """Una voce del menu: cosa esegue, quali indicatori usa, quali parametri le servono.

    `esegui` prende il frame, la cache degli indicatori e i valori letti dalla barra laterale, e restituisce
    `(buy_signals, sell_signals)`. E' una chiamata scritta per esteso invece di una tabella di
    corrispondenze fra nomi: le firme delle strategie non sono uniformi, e una riga esplicita si
    legge meglio di un meccanismo che le uniformi.

    `parametri` sono i suoi soli: le finestre degli indicatori arrivano gia' da
    `Indicatore.parametri`, e la barra laterale unisce i due insiemi senza ripetizioni.
    """

    indicatori: tuple[str, ...]
    esegui: Callable[[pd.DataFrame, ExtraCache, dict], tuple[list, list]]
    parametri: tuple[str, ...] = ()
    note: str = ""


# La confluenza viene chiesta tre volte per ogni ridisegno della pagina -- una dalla strategia e
# una per ciascuno dei suoi due riquadri -- e ogni volta costa quanto sei strategie. La chiave e'
# **derivata dal contenuto**, non da `id()`: due frame con la stessa lunghezza, gli stessi estremi
# di indice, gli stessi prezzi ai bordi e gli stessi parametri danno lo stesso risultato, quindi
# una collisione non e' un errore ma una risposta giusta.
# ponytail: memoria a una cella, basta perche' le tre chiamate sono consecutive; se un giorno la
# pagina dovesse confrontare due configurazioni affiancate, serve una `lru_cache` vera.
_ULTIMA_CONFLUENZA: tuple = ()


def confluenza_di(df: pd.DataFrame, valori: dict):
    """La confluenza sulle candele date, calcolata una volta sola per ridisegno.

    Restituisce `None` quando la storia e' troppo corta perche' i piani lunghi esistano: e' il
    caso della pagina appena aperta con poche ore di dati, e va detto invece che sollevato.
    """
    global _ULTIMA_CONFLUENZA

    # `valori` puo' arrivare **parziale**: la barra laterale lo costruisce da zero mettendoci solo
    # cio' che disegna, e chi chiama da fuori la pagina passa quel che ha. `trading_analysis`
    # riempie i buchi per conto suo, ma non e' l'unico chiamante -- `diagnosi_confluenza` riceve il
    # dizionario della barra laterale cosi' com'e', e cadeva con `KeyError` proprio nel caso per cui
    # esiste, quello senza operazioni. Riempirli qui copre tutti i chiamanti in una volta.
    # I buchi si riempiono col default della modalita' **richiesta**: un chiamante che chiede
    # «inversione» senza dire niente sullo stop non deve ricevere il 3.0 dell'altra macchina, che
    # li' ribalta invece di chiudere e deciderebbe lui il 98% delle operazioni.
    valori = {**valori_predefiniti(modalita=str(valori.get("CONF_MODALITA", ""))), **valori}

    parametri = {
        "theta_base": float(valori["CONF_THETA_BASE"]),
        "theta_macro": float(valori["CONF_THETA_MACRO"]),
        "isteresi": float(valori["CONF_ISTERESI"]),
        "barre_minime": int(valori["CONF_BARRE_MINIME"]),
        "pazienza": int(valori["CONF_PAZIENZA"]),
        "emivita": float(valori["CONF_EMIVITA"]),
        "w_max": float(valori["CONF_W_MAX"]),
        "k_famiglie": int(valori["CONF_K_FAMIGLIE"]),
        "innesco": int(valori["CONF_INNESCO"]),
        "atr_window": int(valori["CONF_ATR_WINDOW"]),
        "atr_multiplier": float(valori["CONF_ATR_MULT"]),
        "regime_ema": int(valori["CONF_REGIME_EMA"]),
        "struttura_ema": int(valori["CONF_STRUTTURA_EMA"]),
        "barre_in_formazione": bool(valori["CONF_IN_FORMAZIONE"]),
        "modalita": str(valori["CONF_MODALITA"]),
        # In «inversione» il verso corto non e' una scelta: senza, una macchina che non va mai a
        # flat resterebbe lunga per sempre. Si accende qui invece di chiederlo con un widget che
        # in una modalita' su due non avrebbe senso spegnere.
        "allow_short": bool(valori["CONF_ALLOW_SHORT"]) or valori["CONF_MODALITA"] == "inversione",
    }
    intervallo = str(valori["INTERVALLO"])
    # Gli override dei votanti: quel che i widget hanno mosso rispetto ai loro default. Passarli
    # sempre tutti sarebbe equivalente ma renderebbe la chiave della memoria enorme.
    parametri["parametri_votanti"] = {
        votante.nome: {
            parametro.kwarg: valori[parametro.config] for parametro in votante.parametri if parametro.config in valori
        }
        for votante in confluence.VOTANTI
    }
    chiave = (
        len(df),
        df.index[0],
        df.index[-1],
        float(df["Close"].iloc[0]),
        float(df["Close"].iloc[-1]),
        intervallo,
        tuple(sorted((k, v) for k, v in parametri.items() if k != "parametri_votanti")),
        tuple(sorted((n, tuple(sorted(d.items()))) for n, d in parametri["parametri_votanti"].items())),
    )
    if _ULTIMA_CONFLUENZA and _ULTIMA_CONFLUENZA[0] == chiave:
        return _ULTIMA_CONFLUENZA[1]

    # Serve almeno una barra del piano piu' lungo, piu' quelle che le medie chiedono.
    minimo = max(confluence.FATTORI.values()) * 3
    risultato = confluence.evaluate(df, intervallo, **parametri) if len(df) >= minimo else None
    _ULTIMA_CONFLUENZA = (chiave, risultato)
    return risultato


def diagnosi_confluenza(df: pd.DataFrame, valori: dict, intervallo: str) -> str:
    """Perche' la confluenza non ha operato, in una riga, o "" se ha operato.

    Zero operazioni non e' un risultato ma una domanda, e le condizioni d'ingresso sono quattro in
    `and`: senza sapere quale non si e' mai avverata, chi guarda non sa se guardare la storia
    caricata, la soglia o l'ampiezza. Riusa il calcolo gia' fatto per il grafico.
    """
    risultato = confluenza_di(df, {**valori, "INTERVALLO": intervallo})
    if risultato is None:
        minimo = max(confluence.FATTORI.values()) * 3
        return f"only {len(df)} bars loaded: the longer planes need at least {minimo}."
    return risultato.perche_non_entra()


def _serie_confluenza(df, cache, valori):
    """Il punteggio e le **due** soglie, sull'asse dei voti: -1 e' lungo, +1 e' corto.

    Le soglie sono magnitudini in `Confluenza`; qui vanno portate sull'asse del punteggio, una per
    verso e con il segno giusto, altrimenti si vedrebbe una linea sola a +0,35 mentre il punteggio
    scende a -0,41 per comprare -- cioe' un ingresso che avviene dalla parte opposta della sua
    soglia. Sono due linee e non una anche perche' il macro le muove all'opposto: quando scende
    quella lunga sale quella corta.
    """
    risultato = confluenza_di(df, valori)
    if risultato is None:
        return {}
    return _serie(
        df.index,
        punteggio=risultato.punteggio,
        soglia=confluence.VERSO_DEL_VOTO * risultato.soglia,
        soglia_corta=-confluence.VERSO_DEL_VOTO * risultato.soglia_corta,
    )


def _serie_piani(df, cache, valori):
    """I due piani lunghi, **omettendo quello che non si sa**.

    Un piano la cui media chiede piu' barre di quante la finestra ne offra vale NaN dappertutto, e
    va lasciato fuori invece di essere disegnato: e' la stessa regola di `_serie_stop`, e qui pesa
    di piu'. Il piano di regime e' il cancello, e finche' resta ignoto **nessun ingresso e'
    possibile**; disegnarlo come una riga piatta a 0,0 -- che e' cio' che faceva `nan_to_num` --
    lo faceva leggere come «macro neutro» invece che «non lo so», cioe' mostrava una strategia
    che sembrava poter operare e non poteva. Una traccia assente, con la didascalia che dice
    quante ore mancano, e' l'unica lettura onesta.
    """
    risultato = confluenza_di(df, valori)
    if risultato is None:
        return {}
    piani = {"regime": risultato.regime, "struttura": risultato.struttura}
    return _serie(df.index, **{nome: v for nome, v in piani.items() if np.isfinite(v).any()})


def _serie_stop(df, cache, valori):
    """Lo stop a trailing, o niente quando non si e' mai stati dentro il mercato.

    Restituire una serie tutta vuota metterebbe in legenda un indicatore che non disegna niente --
    la stessa ragione per cui `media_regime` a finestra zero non restituisce nulla.
    """
    risultato = confluenza_di(df, valori)
    if risultato is None or risultato.stop is None or not np.isfinite(risultato.stop).any():
        return {}
    return _serie(df.index, stop=risultato.stop)


def _serie_votanti(df, cache, valori):
    risultato = confluenza_di(df, valori)
    return _serie(df.index, **risultato.voti) if risultato is not None else {}


def _serie_etichetta(df, cache, valori):
    """L'etichetta con cui il modello a swing viene addestrato, sulle candele caricate.

    Non e' un indicatore: `swing_leg_target` guarda avanti fino all'estremo successivo, quindi non
    e' operabile e le barre dopo l'ultimo estremo confermato escono vuote. Sta qui perche' e'
    l'unico modo di vedere, sulle candele che si stanno guardando, quale numero il modello impara
    a prevedere su ognuna -- e dove cadono gli estremi che lo definiscono.
    """
    from cryptofarm.ml.labeling import swing_leg_target, swing_pivots

    finestra = int(valori["SWING_TARGET_WINDOW"])
    bersaglio = swing_leg_target(df["Close"], finestra, peso_tempo=float(valori["SWING_TARGET_TEMPO"]))
    estremi = pd.Series(np.nan, index=df.index)
    indici, _ = swing_pivots(df["Close"], finestra)
    if len(indici):
        estremi.iloc[indici] = bersaglio.to_numpy()[indici]
    return {"swing_target": bersaglio, "swing_pivot": estremi}


def _serie_previsione(df, cache, valori):
    """Cosa il modello d'ingresso prevede su ogni candela, accanto a cio' che gli e' stato chiesto.

    Le due serie sono **nella stessa unita'** -- rendimento logaritmico sullo stesso tratto di
    calendario -- ed e' l'unico motivo per cui stanno sullo stesso asse. L'etichetta a swing sta
    in un riquadro suo perche' vive in [-1, 1]: metterle insieme schiaccerebbe l'una sull'altra.

    Il bersaglio guarda avanti di `h` barre e quindi la coda esce vuota: nessuna strategia lo puo'
    operare, e il confronto e' diagnostico. La soglia disegnata e' quella dei metadata, cioe' la
    riga sopra la quale il modello **compra**: e' l'unico modo di vedere sul grafico quanto e'
    lontana la previsione dal far scattare un'operazione.
    """
    from cryptofarm.ml import signals
    from cryptofarm.ml.entry_trainer import rendimento_futuro

    nome, modello = valori.get("FAMIGLIA", ""), valori.get("MODELLO")
    if modello is None or nome not in (signals.ENTRY_VELOCE, signals.ENTRY_LENTO):
        return {}
    servizio = signals.entry_metadata(nome)
    # `h` dai metadata dell'etichetta e non dalla tenuta: sono due argomenti distinti del trainer,
    # uguali solo per come e' stato lanciato finora.
    h = int(signals.entry_metadata(nome, "labeling").get("h", servizio.get("tenuta", 20)))
    previsto = signals.entry_predictions(df, modello, symbol=valori.get("SIMBOLO", ""))
    bersaglio = rendimento_futuro(df["Close"].to_numpy(dtype=float), signals.barre_equivalenti(df.index, h))
    return {
        "entry_previsto": pd.Series(previsto, index=df.index),
        "entry_bersaglio": pd.Series(bersaglio, index=df.index),
        "entry_soglia": pd.Series(float(servizio.get("soglia", np.nan)), index=df.index),
    }


def _colonne(*nomi: str):
    """Le serie sono gia' colonne del frame: la sorgente piu' comune.

    Le strategie nuove invece non hanno colonne nel frame -- i loro indicatori li calcola
    `ExtraCache` sul momento, con la finestra scelta nella barra laterale -- e per quelle la
    funzione legge la cache. Da qui la firma a tre argomenti, uguale per tutti.
    """
    return lambda df, cache, valori: {nome: df[nome] for nome in nomi}


def _lunghezze_corpo(valori: dict) -> tuple[int, ...]:
    """Le tre lunghezze di «Open/Close EMA», nell'ordine dei widget; 0 vuol dire spenta."""
    return tuple(int(valori[f"OC_EMA_{k}"]) for k in (1, 2, 3))


def _serie_corpo_medio(df: pd.DataFrame, cache: ExtraCache, valori: dict) -> dict[str, pd.Series]:
    """Una serie per lunghezza accesa: la media del corpo della candela in punti base."""
    return {
        f"corpo_{k}": pd.Series(strategies.corpo_medio(df, n), index=df.index)
        for k, n in enumerate(_lunghezze_corpo(valori), start=1)
        if n > 0
    }


def _serie(indice: pd.Index, **colonne) -> dict[str, pd.Series]:
    """Gli array numpy che tornano da `ExtraCache`, allineati all'indice delle candele."""
    return {nome: pd.Series(valori, index=indice) for nome, valori in colonne.items()}


# -------------------------------------------------------------------------------------------------
# Gli indicatori che `indicators.add_technical_indicator` gia' produce
# -------------------------------------------------------------------------------------------------

INDICATORI: dict[str, Indicatore] = {
    "medie": Indicatore(
        etichetta="Exponential moving averages",
        parametri=("EMA_SHORT", "EMA_MEDIUM", "EMA_LONG"),
        pannello=None,
        serie=_colonne("EMA20", "EMA50", "EMA100"),
        tracce=(
            Traccia("EMA20", "EMA fast", BLU_CHIARO, larghezza=1.0),
            Traccia("EMA50", "EMA mid", BLU, larghezza=2.0),
            Traccia("EMA100", "EMA slow", BLU_SCURO, larghezza=3.2),
        ),
    ),
    "medie_trend": Indicatore(
        # "Trend Zones" confronta la corta con la lunga: la media di mezzo non la tocca.
        etichetta="Fast and slow averages",
        parametri=("EMA_SHORT", "EMA_LONG"),
        pannello=None,
        serie=_colonne("EMA20", "EMA100"),
        tracce=(
            Traccia("EMA20", "EMA fast", BLU_CHIARO, larghezza=1.0),
            Traccia("EMA100", "EMA slow", BLU_SCURO, larghezza=3.2),
        ),
    ),
    "bande_atr": Indicatore(
        # KAMA usa `ema_window`, e le bande sono KAMA +/- moltiplicatore * ATR: i cinque
        # parametri servono tutti, anche se il nome ne cita uno solo.
        etichetta="ATR bands on KAMA",
        parametri=("ATR_WINDOW", "ATR_MULTIPLIER", "KAMA_POW1", "KAMA_POW2", "EMA_SHORT"),
        pannello=None,
        serie=_colonne("KAMA", "Upper_Band", "Lower_Band"),
        tracce=(
            Traccia("KAMA", "KAMA", ARANCIO_SCURO, larghezza=2.2),
            Traccia("Upper_Band", "Upper band", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.3),
            Traccia("Lower_Band", "Lower band", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.3),
        ),
    ),
    "stop_difensivo": Indicatore(
        # The level of «ATR Bands»' defensive stop, KAMA − k·ATR: a close under it sells at the next open
        # and disarms entries until a high reaches KAMA. Drawn only in the ATR mode: the % mode's level
        # belongs to each trade's entry price, and with the stop off there is nothing to draw.
        etichetta="Defensive stop",
        parametri=(),
        pannello=None,
        serie=lambda df, cache, valori: (
            {"Stop_Band": (df["KAMA"] - float(valori["ATR_STOP_MULTIPLIER"]) * df["ATR"]).where(df["ATR"] > 0)}
            if valori.get("ATR_BANDS_STOP") == "atr"
            else {}
        ),
        tracce=(Traccia("Stop_Band", "Defensive stop (KAMA − k·ATR)", ARANCIO_SCURO, tratteggio="dot", larghezza=1.3),),
        condizionale=True,
    ),
    "filtri_atr": Indicatore(
        # When «ATR Bands»' two daily filters are on: G (entries admitted) and the Turtle hold (no sale at
        # the upper band). A timeline, each filter its own row, drawn only where it is on: without it a
        # missing entry or a band touch that does not sell cannot be explained from the chart. Shown only
        # while a switch is on (`indicatori_di`); the arrays come from `simulator.filtri_atr`.
        etichetta="ATR Bands filters",
        parametri=(),
        pannello="Filters: G (1) · Turtle hold (2)",
        serie=lambda df, cache, valori: {
            nome: pd.Series(np.where(np.asarray(valori[chiave], dtype=bool), livello, np.nan), index=df.index)
            for nome, chiave, livello in (("filtro_g", "ATR_INGRESSO", 1.0), ("filtro_turtle", "ATR_TIENI", 2.0))
            if valori.get(chiave) is not None
        },
        tracce=(
            Traccia("filtro_g", "G open: entries admitted", BLU, larghezza=6.0, condizionale=True),
            Traccia("filtro_turtle", "Turtle on: no sale at the band", ACQUA, larghezza=6.0, condizionale=True),
        ),
        condizionale=True,
    ),
    "pivot_struttura": Indicatore(
        # The pivots of the traded level where they happened, which is hindsight: the strategy reads each
        # one only from the bar it was confirmed on, often a leg later. Open shapes, so they do not read
        # as the filled buy and sell triangles. A level has pivots only on a long history -- level 4 legs
        # last about 185 bars -- so a short frame legitimately has none.
        etichetta="Swing structure",
        parametri=("SWING_LEVEL",),
        pannello=None,
        serie=lambda df, cache, valori: swing_structure.pivots_of(df, int(valori["SWING_LEVEL"])),
        tracce=tuple(
            Traccia(serie, nome, colore, modo="markers", simbolo="diamond-open", dimensione=9.0, condizionale=True)
            for serie, nome, colore in (
                ("struttura_massimi", "Structure highs", ARANCIO),
                ("struttura_minimi", "Structure lows", BLU),
            )
        ),
    ),
    "estremi": Indicatore(
        # Non e' letto da nessuna strategia: e' il riferimento visivo dei massimi e minimi
        # relativi, e resta disponibile nella panoramica senza strategia selezionata.
        etichetta="Swing highs and lows",
        parametri=("PIVOT_WINDOW",),
        pannello=None,
        serie=lambda df, cache, valori: {},
        tracce=(),
    ),
    "rsi": Indicatore(
        etichetta="RSI",
        parametri=("RSI_SHORT", "RSI_MEDIUM", "RSI_LONG"),
        pannello="RSI",
        serie=_colonne("RSI", "RSI2", "RSI3"),
        tracce=(
            Traccia("RSI", "RSI fast", BLU_CHIARO, larghezza=1.0),
            Traccia("RSI2", "RSI mid", BLU, larghezza=2.0),
            Traccia("RSI3", "RSI slow", BLU_SCURO, larghezza=3.2),
        ),
    ),
    "stocastico": Indicatore(
        etichetta="Stochastic",
        parametri=("RSI_SHORT",),
        pannello="Stochastic",
        serie=_colonne("STOCH", "STOCH_S"),
        tracce=(
            Traccia("STOCH", "Stochastic", ARANCIO, larghezza=1.8),
            Traccia("STOCH_S", "Signal", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.2),
        ),
    ),
    "tsi": Indicatore(
        etichetta="True Strength Index",
        parametri=(),
        pannello="TSI",
        serie=_colonne("TSI"),
        tracce=(Traccia("TSI", "TSI", ACQUA, larghezza=1.8),),
    ),
    "donchian": Indicatore(
        etichetta="Donchian channel",
        parametri=("DONCHIAN_CHANNEL",),
        pannello=None,
        serie=lambda df, cache, v: _serie(
            df.index, **dict(zip(("canale_alto", "canale_basso"), cache.donchian(int(v["DONCHIAN_CHANNEL"]))))
        ),
        tracce=(
            Traccia("canale_alto", "Channel high", ARANCIO, larghezza=1.8),
            Traccia("canale_basso", "Channel low", ARANCIO, larghezza=1.8),
        ),
    ),
    "confluenza": Indicatore(
        # La decisione, disegnata per intero: il punteggio, la soglia che gli si muove incontro
        # quando i piani alti concordano, e il cancello che manda a flat senza discutere. Chi
        # guarda deve poter dire perche' quella barra ha aperto e non la precedente.
        etichetta="Confluence score",
        parametri=("CONF_THETA_BASE", "CONF_THETA_MACRO", "CONF_ISTERESI", "CONF_BARRE_MINIME", "CONF_PAZIENZA"),
        pannello="Confluence",
        serie=_serie_confluenza,
        tracce=(
            Traccia("punteggio", "Score", BLU, larghezza=2.0),
            Traccia("soglia", "Long threshold", ARANCIO, tratteggio="dash", larghezza=1.4),
            Traccia("soglia_corta", "Short threshold", ARANCIO, tratteggio="dot", larghezza=1.2),
        ),
    ),
    "piani_lunghi": Indicatore(
        # I due piani lunghi stanno in un riquadro **loro**, e non e' una questione di ordine:
        # valgono +-1 e il punteggio sta in +-0,5, quindi sullo stesso asse il cancello occupa il
        # doppio dell'ampiezza del punteggio e lo schiaccia in una riga piatta vicino allo zero. Si
        # vedeva una linea ferma a 1 mentre si comprava e si vendeva, e sembrava incoerente proprio
        # perche' la serie che decide non era leggibile.
        etichetta="Higher planes",
        parametri=("CONF_REGIME_EMA", "CONF_STRUTTURA_EMA"),
        pannello="Higher planes",
        serie=_serie_piani,
        tracce=(
            # Condizionali tutte e due: su una finestra troppo corta per la loro media il piano
            # non si sa, e allora non si disegna. Il riquadro vuoto e' il segnale.
            Traccia("regime", "Regime plane (gate)", ACQUA, larghezza=2.0, condizionale=True),
            Traccia("struttura", "Structure plane", ARANCIO, tratteggio="dash", larghezza=1.4, condizionale=True),
        ),
    ),
    "stop_confluenza": Indicatore(
        # Quattro uscite su cinque sono lo stop a trailing. Senza questa linea il grafico mostra una
        # vendita mentre il punteggio e' sopra la soglia, e non c'e' modo di capire perche'.
        etichetta="Trailing stop",
        parametri=("CONF_ATR_WINDOW", "CONF_ATR_MULT"),
        pannello=None,
        serie=_serie_stop,
        tracce=(Traccia("stop", "Trailing stop", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.3),),
        condizionale=True,
    ),
    "votanti": Indicatore(
        # **Chi** ha votato, e quanto forte. Con il passaggio del mouse unificato questo riquadro
        # elenca i sei valori sulla barra puntata: e' li' che si legge chi ha generato il segnale,
        # perche' sei linee sovrapposte in [-1, +1] da sole non si distinguono a colpo d'occhio.
        # Sei serie categoriche su tre tinte: la quarta riusa una tinta cambiando tratteggio, mai
        # una tinta nuova, e nessuna e' una rampa -- fra i votanti non c'e' nessun ordine.
        etichetta="Voters",
        parametri=("CONF_EMIVITA", "CONF_W_MAX", "CONF_K_FAMIGLIE"),
        pannello="Voters",
        serie=_serie_votanti,
        tracce=(
            # Il colore dice la **famiglia**, il tratteggio il **piano**. Prima erano sei votanti
            # in sei famiglie e la distinzione non aveva niente da codificare; adesso due famiglie
            # hanno due votanti ciascuna -- le stesse bande a due scale, le stesse zone a due
            # piani -- e il colore condiviso e' cio' che si vuole leggere a colpo d'occhio,
            # perche' e' quello che `k_famiglie` conta.
            Traccia("ichimoku", "Ichimoku · structure", BLU, larghezza=1.4),
            Traccia("flusso", "Volume flow · structure", ARANCIO, larghezza=1.4),
            Traccia("pullback", "Pullback · confirmation", ACQUA, larghezza=1.4),
            Traccia("bande_conferma", "ATR bands · confirmation", BLU, tratteggio="dash", larghezza=1.4),
            Traccia("bande_innesco", "ATR bands · trigger", BLU, tratteggio="dot", larghezza=1.4),
            Traccia("zone_regime", "Trend zones · regime", ARANCIO, tratteggio="dash", larghezza=1.4),
            Traccia("zone_struttura", "Trend zones · structure", ARANCIO, tratteggio="dot", larghezza=1.4),
            # Il votante a modello e' l'unico che non scende mai sotto zero: vota +1 quando
            # `|previsione|` e' alta e 0 altrimenti, perche' la forma misurata del segnale non
            # dice il verso. Una linea che sta solo in [0, 1] si legge a colpo d'occhio come
            # diversa dalle altre, ed e' giusto cosi'. Se l'artefatto non c'e' `votanti_predefiniti`
            # lo toglie dal default, la serie non esiste e la traccia si salta da se' -- che e' la
            # condizione della produzione, dove `models/` e' vuoto per costruzione.
            Traccia("modello", "Swing model · trigger", ACQUA, tratteggio="dot", larghezza=1.4, condizionale=True),
        ),
    ),
    "media_regime": Indicatore(
        etichetta="Regime average",
        parametri=("REGIME_EMA",),
        pannello=None,
        serie=lambda df, cache, v: (
            _serie(df.index, regime=cache.ema(int(v["REGIME_EMA"]))) if int(v["REGIME_EMA"]) else {}
        ),
        tracce=(Traccia("regime", "Regime EMA", BLU_CHIARO, tratteggio="dash", larghezza=2.2),),
    ),
    "bollinger": Indicatore(
        etichetta="Bollinger bands",
        parametri=("BB_WINDOW", "BB_DEV"),
        pannello=None,
        serie=lambda df, cache, v: _serie(
            df.index,
            **dict(
                zip(
                    ("bb_alta", "bb_bassa", "bb_media"),
                    cache.bollinger(int(v["BB_WINDOW"]), float(v["BB_DEV"])),
                )
            ),
        ),
        tracce=(
            Traccia("bb_alta", "Bollinger upper", BLU_CHIARO, larghezza=1.6),
            Traccia("bb_media", "Bollinger mid", BLU_SCURO, tratteggio="dot", larghezza=1.2),
            Traccia("bb_bassa", "Bollinger lower", BLU_CHIARO, larghezza=1.6),
        ),
    ),
    "keltner": Indicatore(
        # Il canale di Keltner usa la stessa finestra ATR dell'uscita a trailing.
        etichetta="Keltner channel",
        parametri=("KC_WINDOW", "KC_MULTIPLIER", "TRAIL_ATR_WINDOW"),
        pannello=None,
        serie=lambda df, cache, v: _serie(
            df.index,
            **dict(
                zip(
                    ("kc_alta", "kc_bassa"),
                    cache.keltner(int(v["KC_WINDOW"]), int(v["TRAIL_ATR_WINDOW"]), float(v["KC_MULTIPLIER"])),
                )
            ),
        ),
        tracce=(
            Traccia("kc_alta", "Keltner upper", ARANCIO, tratteggio="dash", larghezza=1.4),
            Traccia("kc_bassa", "Keltner lower", ARANCIO, tratteggio="dash", larghezza=1.4),
        ),
    ),
    "ichimoku": Indicatore(
        etichetta="Ichimoku",
        parametri=("ICHIMOKU_FAST", "ICHIMOKU_SLOW", "ICHIMOKU_SPAN"),
        pannello=None,
        serie=lambda df, cache, v: _serie(
            df.index,
            **dict(
                zip(
                    ("tenkan", "kijun", "span_a", "span_b"),
                    cache.ichimoku(int(v["ICHIMOKU_FAST"]), int(v["ICHIMOKU_SLOW"]), int(v["ICHIMOKU_SPAN"])),
                )
            ),
        ),
        tracce=(
            Traccia("tenkan", "Tenkan", BLU_CHIARO, larghezza=1.8),
            Traccia("kijun", "Kijun", ARANCIO, larghezza=1.8),
            Traccia("span_a", "Cloud A", BLU_SCURO, tratteggio="dot", larghezza=1.2),
            Traccia("span_b", "Cloud B", ARANCIO_SCURO, tratteggio="dot", larghezza=1.2),
        ),
    ),
    "bande_kama": Indicatore(
        # Non sono le `Upper_Band`/`Lower_Band` del frame: stessa forma, ma finestra e
        # moltiplicatore sono quelli della strategia di ritorno alla media.
        etichetta="Mean-reversion bands",
        parametri=("REVERSION_KAMA_WINDOW", "REVERSION_BAND_MULT", "TRAIL_ATR_WINDOW"),
        pannello=None,
        serie=lambda df, cache, v: _serie(
            df.index,
            kama=cache.kama(int(v["REVERSION_KAMA_WINDOW"])),
            banda_alta=cache.kama(int(v["REVERSION_KAMA_WINDOW"]))
            + float(v["REVERSION_BAND_MULT"]) * cache.atr(int(v["TRAIL_ATR_WINDOW"])),
            banda_bassa=cache.kama(int(v["REVERSION_KAMA_WINDOW"]))
            - float(v["REVERSION_BAND_MULT"]) * cache.atr(int(v["TRAIL_ATR_WINDOW"])),
        ),
        tracce=(
            Traccia("kama", "KAMA", ARANCIO_SCURO, larghezza=2.2),
            Traccia("banda_alta", "Upper band", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.3),
            Traccia("banda_bassa", "Lower band", ARANCIO_CHIARO, tratteggio="dash", larghezza=1.3),
        ),
    ),
    "adx": Indicatore(
        etichetta="ADX (trend strength)",
        parametri=("ADX_WINDOW",),
        pannello="ADX",
        serie=lambda df, cache, v: _serie(df.index, adx=cache.adx(int(v["ADX_WINDOW"]))),
        tracce=(Traccia("adx", "ADX", ACQUA, larghezza=1.8),),
    ),
    "stochrsi": Indicatore(
        etichetta="StochRSI",
        parametri=("STOCHRSI_WINDOW", "STOCHRSI_SMOOTH"),
        pannello="StochRSI",
        serie=lambda df, cache, v: _serie(
            df.index, stochrsi=cache.stochrsi(int(v["STOCHRSI_WINDOW"]), int(v["STOCHRSI_SMOOTH"]))
        ),
        tracce=(Traccia("stochrsi", "StochRSI", ACQUA, larghezza=1.8),),
    ),
    "corpo_medio": Indicatore(
        etichetta="Mean candle body",
        parametri=("OC_EMA_1", "OC_EMA_2", "OC_EMA_3"),
        pannello="Mean candle body (bp)",
        serie=_serie_corpo_medio,
        tracce=tuple(
            # La seconda e la terza lunghezza partono spente (0): la loro serie puo' mancare.
            Traccia(f"corpo_{k}", f"Body EMA {k}", colore, larghezza=1.0 + 0.8 * k, condizionale=k > 1)
            for k, colore in zip((1, 2, 3), FAMIGLIA_BLU)
        ),
    ),
    "obv": Indicatore(
        etichetta="OBV slope",
        parametri=("OBV_WINDOW",),
        pannello="Volume (OBV)",
        serie=lambda df, cache, v: _serie(df.index, obv=cache.obv_slope(int(v["OBV_WINDOW"]))),
        tracce=(Traccia("obv", "OBV slope", ACQUA, larghezza=1.8),),
    ),
    # Non e' un indicatore di nessuna strategia: e' l'etichetta del modello, e si mostra a
    # richiesta (`MOSTRA_ETICHETTA`). Sta nel registro perche' da li' prende widget, colori e
    # riquadro come tutti gli altri.
    "etichetta_swing": Indicatore(
        etichetta="Swing target",
        parametri=("SWING_TARGET_WINDOW", "SWING_TARGET_TEMPO"),
        pannello="Swing target (label, looks ahead)",
        serie=_serie_etichetta,
        tracce=(
            Traccia("swing_target", "Target", ACQUA, larghezza=2.0),
            Traccia("swing_pivot", "Local extremes", BLU, modo="markers", dimensione=7.0),
        ),
    ),
    # Nemmeno questo appartiene a una strategia: e' il modello d'ingresso messo accanto alla sua
    # domanda, per vedere su queste candele quanto le due si somiglino. Riquadro separato da
    # `etichetta_swing` perche' le unita' sono altre -- rendimenti, non una posizione in [-1, 1].
    "previsione_ingresso": Indicatore(
        etichetta="Entry model",
        parametri=(),
        pannello="Entry model: prediction vs realised return",
        # Senza artefatto in `valori` non c'e' niente da disegnare, ed e' la condizione della
        # produzione: `models/` e' vuoto per costruzione.
        condizionale=True,
        serie=_serie_previsione,
        tracce=(
            Traccia("entry_previsto", "Predicted", BLU, larghezza=2.0),
            Traccia("entry_bersaglio", "Realised (looks ahead)", ACQUA, larghezza=1.5),
            Traccia("entry_soglia", "Buy threshold", ARANCIO, tratteggio="dash", larghezza=1.2),
        ),
    ),
}


# -------------------------------------------------------------------------------------------------
# I segnali delle zone (`zone_signals`): la Top 10 del report, senza operazioni
# -------------------------------------------------------------------------------------------------
# Ogni zona porta il suo indicatore: sopra le candele se e' una distanza da una linea di prezzo
# (massimo della finestra, KAMA, VWAP), ricavata dall'indicatore stesso, con il bordo della coda
# come seconda linea tratteggiata; in un riquadro altrimenti, con il bordo come orizzontale. I
# bordi vengono dallo store locale (2017-2020 della coppia): senza, le tracce del bordo e i
# marcatori mancano, e per questo sono condizionali. La finestra e' quella del parametro.


def _chiave_zona(valori: dict, *chiavi: str) -> str:
    """Di due zone sulla stessa colonna (la larghezza di Bollinger a 15m e a 5m) quella valida qui."""
    intervallo = str(valori.get("INTERVALLO", ""))
    return next((c for c in chiavi if zone_signals.SEGNALI[c].timeframe == intervallo), chiavi[0])


def _serie_zona(*chiavi: str, linea: str, bordo: str):
    def serie(df: pd.DataFrame, cache: ExtraCache, valori: dict) -> dict[str, pd.Series]:
        chiave = _chiave_zona(valori, *chiavi)
        segnale = zone_signals.SEGNALI[chiave]
        w = zone_signals.finestra(segnale, valori)
        x = zone_signals.valore(df, segnale, w)
        soglia = zone_signals.soglia(
            zone_signals.base_di(str(valori.get("SIMBOLO", ""))), chiave, w, float(valori["ZONE_TAIL"])
        )
        if segnale.prezzo:
            prezzo = zone_signals.linea(df, x)
            out = {linea: prezzo}
            if soglia is not None:
                out[bordo] = prezzo * np.exp(soglia)
            return out
        out = {linea: x}
        if soglia is not None:
            out[bordo] = pd.Series(soglia, index=df.index)
        return out

    return serie


def _serie_ema_zona(df: pd.DataFrame, cache: ExtraCache, valori: dict) -> dict[str, pd.Series]:
    """La media di cui `ema_slope` misura la pendenza, come la calcola `candle_features`."""
    w = int(valori["ZONE_SLOPE_WINDOW"])
    return {"zona_ema": df["Close"].ewm(span=w, adjust=False).mean()}


def _serie_bollinger_zona(df: pd.DataFrame, cache: ExtraCache, valori: dict) -> dict[str, pd.Series]:
    alta, bassa, media = cache.bollinger(int(valori["ZONE_BB_WINDOW"]), 2.0)
    return _serie(df.index, zona_bb_alta=alta, zona_bb_bassa=bassa, zona_bb_media=media)


def _serie_segnali(df: pd.DataFrame, cache: ExtraCache, valori: dict) -> dict[str, pd.Series]:
    """Un marcatore sotto il minimo di ogni candela che scatta, sfalsato per zona perche' due zone sulla
    stessa candela restino entrambe visibili."""
    base = zone_signals.base_di(str(valori.get("SIMBOLO", "")))
    out: dict[str, pd.Series] = {}
    for chiave in zone_signals.scelti(valori):
        segnale = zone_signals.SEGNALI[chiave]
        w = zone_signals.finestra(segnale, valori)
        soglia = zone_signals.soglia(base, chiave, w, float(valori["ZONE_TAIL"]))
        if soglia is None:
            continue
        scatta = zone_signals.scatta(zone_signals.valore(df, segnale, w), segnale, soglia)
        passo = 1 + list(zone_signals.SEGNALI).index(chiave)
        out[f"zona_{chiave}"] = (df["Low"] * (1 - 0.002 * passo)).where(scatta)
    return out


# Simbolo e tinta di ogni zona: il simbolo la distingue, la tinta resta nelle due famiglie ammesse sopra
# le candele, al massimo due zone per tinta.
STILE_ZONE: dict[str, tuple[str, str]] = {
    "bb_width": (BLU, "diamond"),
    "window_high": (ARANCIO, "triangle-up"),
    "bar_range": (BLU_CHIARO, "square"),
    "upper_wick": (ARANCIO_CHIARO, "star"),
    "kama_fast": (BLU_SCURO, "circle"),
    "kama_slow": (ARANCIO_SCURO, "hexagon"),
    "bb_width_5m": (BLU, "diamond"),
    "window_return": (BLU_CHIARO, "pentagon"),
    "ema_slope": (ARANCIO_CHIARO, "cross"),
    "vwap": (BLU_SCURO, "x"),
}


def _sovrapposto(etichetta: str, chiave: str, parametro: str, nome: str, colore: str) -> Indicatore:
    return Indicatore(
        etichetta=etichetta,
        parametri=(parametro,),
        pannello=None,
        hover="none",
        serie=_serie_zona(chiave, linea=f"{chiave}_linea", bordo=f"{chiave}_bordo"),
        tracce=(
            Traccia(f"{chiave}_linea", nome, colore, larghezza=1.6),
            Traccia(f"{chiave}_bordo", f"{nome} · edge", colore, tratteggio="dash", larghezza=1.1, condizionale=True),
        ),
    )


def _riquadro(etichetta: str, chiavi: tuple[str, ...], parametri: tuple[str, ...], pannello: str) -> Indicatore:
    return Indicatore(
        etichetta=etichetta,
        parametri=parametri,
        pannello=pannello,
        hover="none",
        serie=_serie_zona(*chiavi, linea=f"{chiavi[0]}_valore", bordo=f"{chiavi[0]}_bordo"),
        tracce=(
            Traccia(f"{chiavi[0]}_valore", pannello, ACQUA, larghezza=1.6),
            Traccia(
                f"{chiavi[0]}_bordo", f"{pannello} · edge", ARANCIO, tratteggio="dash", larghezza=1.2, condizionale=True
            ),
        ),
    )


INDICATORI.update(
    {
        "zona_massimo": _sovrapposto("Window high", "window_high", "ZONE_HIGH_WINDOW", "Window high", ARANCIO),
        "zona_kama_veloce": _sovrapposto("Fast KAMA", "kama_fast", "ZONE_KAMA_FAST", "Fast KAMA", BLU),
        "zona_kama_lenta": _sovrapposto("Slow KAMA", "kama_slow", "ZONE_KAMA_SLOW", "Slow KAMA", BLU_SCURO),
        "zona_vwap": _sovrapposto("VWAP", "vwap", "ZONE_VWAP_WINDOW", "VWAP", ARANCIO_SCURO),
        "zona_ema": Indicatore(
            etichetta="EMA (slope)",
            parametri=("ZONE_SLOPE_WINDOW",),
            pannello=None,
            hover="none",
            serie=_serie_ema_zona,
            tracce=(Traccia("zona_ema", "EMA (slope)", ARANCIO_CHIARO, larghezza=1.4),),
        ),
        "zona_bollinger": Indicatore(
            etichetta="Bollinger bands (zone)",
            parametri=("ZONE_BB_WINDOW",),
            pannello=None,
            hover="none",
            serie=_serie_bollinger_zona,
            tracce=(
                Traccia("zona_bb_alta", "Bollinger (zone) upper", BLU_CHIARO, larghezza=1.2),
                Traccia("zona_bb_media", "Bollinger (zone) mid", BLU_CHIARO, tratteggio="dot", larghezza=1.0),
                Traccia("zona_bb_bassa", "Bollinger (zone) lower", BLU_CHIARO, larghezza=1.2),
            ),
        ),
        "zona_ritorno": _riquadro(
            "Return over the window", ("window_return",), ("ZONE_RETURN_WINDOW",), "Return over the window"
        ),
        "zona_pendenza": _riquadro("EMA slope", ("ema_slope",), ("ZONE_SLOPE_WINDOW",), "EMA slope"),
        "zona_range": _riquadro("Bar range", ("bar_range",), (), "Bar range"),
        "zona_wick": _riquadro("Upper wick", ("upper_wick",), (), "Upper wick"),
        "zona_ampiezza": _riquadro(
            "Bollinger width", ("bb_width", "bb_width_5m"), ("ZONE_BB_WINDOW",), "Bollinger width"
        ),
        "zona_segnali": Indicatore(
            etichetta="Zone signals",
            parametri=(),
            pannello=None,
            serie=_serie_segnali,
            condizionale=True,
            hover="none",
            tracce=tuple(
                Traccia(
                    f"zona_{chiave}",
                    segnale.nome,
                    STILE_ZONE[chiave][0],
                    modo="markers",
                    simbolo=STILE_ZONE[chiave][1],
                    dimensione=10.0,
                    condizionale=True,
                )
                for chiave, segnale in zone_signals.SEGNALI.items()
            ),
        ),
    }
)

# Quali indicatori porta ogni zona: spegnendone una nel selettore spariscono anche questi.
INDICATORI_ZONA: dict[str, tuple[str, ...]] = {
    "bb_width": ("zona_bollinger", "zona_ampiezza"),
    "window_high": ("zona_massimo",),
    "bar_range": ("zona_range",),
    "upper_wick": ("zona_wick",),
    "kama_fast": ("zona_kama_veloce",),
    "kama_slow": ("zona_kama_lenta",),
    "bb_width_5m": ("zona_bollinger", "zona_ampiezza"),
    "window_return": ("zona_ritorno",),
    "ema_slope": ("zona_ema", "zona_pendenza"),
    "vwap": ("zona_vwap",),
}


def _solo_lunghe(eventi: list) -> tuple[list, list]:
    """Da cambi di posizione alle due liste che la pagina sa gia' trattare.

    Le strategie di `strategies_ls` restituiscono `(tempo, prezzo, obiettivo)`. Chiamate con
    `allow_short=False` l'obiettivo e' solo `+1` o `0`, alternati, ed e' proprio la forma che
    `simulate_trading_with_commisions` si aspetta accoppiando per indice. La conversione e' quindi
    esatta, non un'approssimazione -- ma vale **solo** senza il verso corto: un'inversione diretta
    da lungo a corto in due liste separate non e' rappresentabile, ed e' il motivo per cui quel
    formato esisteva.

    Quello che si perde e' il motore: `simulate_positions` addebita il costo di mantenimento
    giornaliero e conosce la leva, `simulate_trading_with_commisions` no. I risultati che la
    pagina mostra per queste cinque strategie sono percio' piu' ottimisti di quelli misurati in
    `reports/lab_*.csv`, che il funding lo pagano.
    """
    acquisti = [(tempo, prezzo) for tempo, prezzo, obiettivo in eventi if obiettivo > 0]
    uscite = [(tempo, prezzo) for tempo, prezzo, obiettivo in eventi if obiettivo == 0]
    return acquisti, uscite


# -------------------------------------------------------------------------------------------------
# Le strategie del menu
# -------------------------------------------------------------------------------------------------
# Gli indicatori sono stati letti funzione per funzione, non dedotti. Due voci non ne usano
# nessuno: "Green Candles" guarda solo la forma delle candele, "AI Model" chiede al modello.

STRATEGIE: dict[str, Strategia] = {
    "ATR Bands": Strategia(
        indicatori=("bande_atr", "stop_difensivo", "filtri_atr"),
        esegui=lambda df, cache, v: strategies.atr_buy_sell_simulation(
            df=df,
            esecuzione=str(v["ATR_BANDS_EXECUTION"]),
            kama_window=int(v["EMA_SHORT"]),
            kama_pow1=int(v["KAMA_POW1"]),
            kama_pow2=int(v["KAMA_POW2"]),
            atr_window=int(v["ATR_WINDOW"]),
            atr_multiplier=float(v["ATR_MULTIPLIER"]),
            stop=None if v["ATR_BANDS_STOP"] == "nessuno" else str(v["ATR_BANDS_STOP"]),
            stop_atr=float(v["ATR_STOP_MULTIPLIER"]),
            stop_percent=float(v["ATR_STOP_PERCENT"]),
            ingresso=v.get("ATR_INGRESSO"),
            tieni=v.get("ATR_TIENI"),
        ),
        note="Buys when the low reaches the lower band, sells when the high reaches the upper one. Three rules "
        "on top, all on by default: the **defensive stop** (a close under KAMA − 6·ATR sells at the next open, "
        "and no entry until the price is back at KAMA); the **bear-market gate G** (no new entry while BTC's "
        "daily close is under its 100-day mean); the **Turtle trend hold** (no sale at the upper band while "
        "BTC's daily close is in a Turtle trend — the trade rides until the stop or the first band touch after "
        "the trend ends). On BTC 15m since 2017, 3-month batches: +2,892% with a 53% drawdown, against buy & "
        "hold's +556%. The toggle «Batch backtest vs buy & hold» above measures it batch by batch over the "
        "local store.",
    ),
    "Close EMA Crossover": Strategia(
        indicatori=("medie",),
        esegui=lambda df, cache, v: strategies.close_ema_crossover_simulation(df=df),
    ),
    "Close RSI Reverse": Strategia(
        indicatori=("rsi",),
        esegui=lambda df, cache, v: strategies.close_rsi_buy_sell_limits_simulation(df=df),
        note="Fast/mid RSI crossover. Daily bars only: at 4h it makes 160 trades a year and loses.",
    ),
    "Supertrend": Strategia(
        indicatori=("bande_atr",),
        esegui=lambda df, cache, v: strategies.supertrend_simulation(df=df),
    ),
    "Trend Zones": Strategia(
        indicatori=("medie_trend",),
        esegui=lambda df, cache, v: strategies.trend_zone_simulation(df=df),
    ),
    "Open/Close EMA": Strategia(
        indicatori=("corpo_medio",),
        parametri=("OC_VOTES_IN", "OC_VOTES_OUT"),
        esegui=lambda df, cache, v: strategies.open_close_ema_simulation(
            df=df,
            lunghezze=_lunghezze_corpo(v),
            voti_ingresso=int(v["OC_VOTES_IN"]),
            voti_uscita=int(v["OC_VOTES_OUT"]),
        ),
        note="Long while the EMA of the close sits above the EMA of the open — the mean candle body is "
        "green. Up to three lengths vote: enter when at least «votes to enter» point up, exit when "
        "«votes to exit» or fewer do. With one short length it trades very often, so the fee decides "
        "it: at 15m the original rule made ~0.07% gross a trade.",
    ),
    "TP/SL with ATR": Strategia(
        indicatori=("bande_atr",),
        esegui=lambda df, cache, v: strategies.tp_sl_simulation(df=df),
    ),
    "AI Model": Strategia(
        indicatori=(),
        esegui=lambda df, cache, v: strategies.ai_model_simulation(
            df=df, model=v["MODELLO"], symbol=v.get("SIMBOLO", ""), famiglia=v.get("FAMIGLIA", "")
        ),
        note="Signals come from the trained model: nothing to plot. The entry model asks how much "
        "the next few hours pay, not what the chart looks like; the fast one trades and the slow "
        "one gates it. Out of sample: +2.07% net per trade over 148 trades, 14 of 15 assets in "
        "profit, and the 100th percentile against exposure-matched random entries. Its edge is "
        "selectivity, so threshold and holding time come from the artifact, not from a slider — "
        "and for the same reason it is calibrated on 5m bars and stays silent above 30m, where "
        "that same threshold would flag 3% of bars at 1h and 28% at 1d instead of 0.5%. Being "
        "this selective, it flags roughly one bar in 1,500: short windows will show no trades.",
    ),
    "Donchian Breakout": Strategia(
        indicatori=("donchian", "media_regime", "adx"),
        parametri=("DONCHIAN_CHANNEL", "ADX_WINDOW", "ADX_MIN", "TRAIL_ATR_WINDOW", "DONCHIAN_ATR_MULT", "REGIME_EMA"),
        esegui=lambda df, cache, v: _solo_lunghe(
            strategies_ls.donchian_breakout(
                df,
                cache,
                channel=int(v["DONCHIAN_CHANNEL"]),
                adx_window=int(v["ADX_WINDOW"]),
                adx_min=float(v["ADX_MIN"]),
                atr_window=int(v["TRAIL_ATR_WINDOW"]),
                atr_multiplier=float(v["DONCHIAN_ATR_MULT"]),
                regime_ema=int(v["REGIME_EMA"]),
                allow_short=False,
            )
        ),
        note="Channel breakout, ADX-filtered, with an ATR trailing exit.",
    ),
    "Squeeze Breakout": Strategia(
        indicatori=("bollinger", "keltner", "obv"),
        parametri=(
            "BB_WINDOW",
            "BB_DEV",
            "KC_WINDOW",
            "KC_MULTIPLIER",
            "TRAIL_ATR_WINDOW",
            "SQUEEZE_ATR_MULT",
            "OBV_WINDOW",
        ),
        esegui=lambda df, cache, v: _solo_lunghe(
            strategies_ls.squeeze_breakout(
                df,
                cache,
                bb_window=int(v["BB_WINDOW"]),
                bb_dev=float(v["BB_DEV"]),
                kc_window=int(v["KC_WINDOW"]),
                kc_multiplier=float(v["KC_MULTIPLIER"]),
                atr_window=int(v["TRAIL_ATR_WINDOW"]),
                atr_multiplier=float(v["SQUEEZE_ATR_MULT"]),
                confirm_volume=bool(v["CONFIRM_VOLUME"]),
                obv_window=int(v["OBV_WINDOW"]),
                allow_short=False,
            )
        ),
        note="Enters when the Bollinger bands expand out of the Keltner channel.",
    ),
    "Ichimoku Trend": Strategia(
        indicatori=("ichimoku",),
        parametri=("ICHIMOKU_FAST", "ICHIMOKU_SLOW", "ICHIMOKU_SPAN"),
        esegui=lambda df, cache, v: _solo_lunghe(
            strategies_ls.ichimoku_trend(
                df,
                cache,
                fast=int(v["ICHIMOKU_FAST"]),
                slow=int(v["ICHIMOKU_SLOW"]),
                span=int(v["ICHIMOKU_SPAN"]),
                require_cloud=bool(v["REQUIRE_CLOUD"]),
                allow_short=False,
            )
        ),
        note="The textbook trend system, kept as a benchmark.",
    ),
    "Confluence": Strategia(
        indicatori=("stop_confluenza", "confluenza", "piani_lunghi", "votanti"),
        # I parametri dei votanti si ricavano dal registro invece di essere elencati qui: e' cio'
        # che rende «aggiungere un votante» un'operazione sola. Un elenco a mano si sarebbe
        # disallineato al primo votante nuovo, e il disallineamento sarebbe stato invisibile.
        parametri=("CONF_INNESCO", *(p.config for v in confluence.VOTANTI for p in v.parametri)),
        esegui=lambda df, cache, v: _confluenza_lunga(df, v),
        note=(
            "Six voters on four timeframes derived from the one selected: trigger, confirmation, "
            "structure, regime. Confluence shows score against threshold, Higher planes shows the "
            "two long timeframes, Voters shows who drove it, and the dashed line on the candles is "
            "the trailing stop — which closes most trades. Voter parameters are frozen at their "
            "measured values and are not adjustable."
        ),
    ),
    config.STRUCTURE_STRATEGY: Strategia(
        indicatori=("pivot_struttura",),
        esegui=lambda df, cache, v: _marcatori(_struttura(df, v)),
        note=(
            "Wyckoff's last point of support on the close's swing hierarchy, which has no window: long once "
            "the first higher low after a change of character is confirmed, short once the first lower high "
            "is. The confirmation is slow — on 15m level 4 a median 245 bars after the low itself, longer "
            "than the leg — so the entry is well past the low and the stop on it a median 5-6% away. Out "
            "at a close beyond that pivot or after the level's median leg. Over fifteen pairs at 15m on "
            "level 4: +1.27% a trade on 2018-2022 and +0.63% on 2023-2026 before fees, about two standard "
            "errors, chosen out of 192 variants: a candidate, not a result. About four trades a year per "
            "pair, and the level above has to be built first: load a year."
        ),
    ),
    config.ZONE_STRATEGY: Strategia(
        indicatori=(
            "zona_massimo",
            "zona_kama_veloce",
            "zona_kama_lenta",
            "zona_vwap",
            "zona_ema",
            "zona_bollinger",
            "zona_ritorno",
            "zona_pendenza",
            "zona_range",
            "zona_wick",
            "zona_ampiezza",
            "zona_segnali",
        ),
        parametri=("ZONE_TAIL",),
        esegui=lambda df, cache, v: ([], []),
        note=(
            "Marks the candles in the ten zones of the Top 10 in reports/zones_study_project.html, "
            "one symbol each, and trades nothing. A zone fires when its indicator, at the close, is "
            "in the tail of its 2017-2020 history on this pair, read from the local candle store. "
            "Measured long, a candle after the mark, at 15m (the Bollinger width also at 5m)."
        ),
    ),
}


def _struttura(df: pd.DataFrame, valori: dict) -> list:
    """The swing structure strategy's position changes, from the sidebar's values."""
    return swing_structure.posizioni(
        df,
        int(valori["SWING_LEVEL"]),
        bool(valori["SWING_CHOCH"]),
        bool(valori["SWING_ALIGNED"]),
        bool(valori["SWING_SHORT"]),
    )


def _marcatori(eventi: list) -> tuple[list, list]:
    """Position changes as the page's two lists of markers: a buy wherever the position goes up (a long
    opened, a short covered), a sell wherever it goes down. The account is `simulate_positions`'s, through
    `eventi_di_posizione`: two lists cannot hold a short."""
    acquisti, vendite, prima = [], [], 0
    for quando, prezzo, obiettivo in eventi:
        (acquisti if obiettivo > prima else vendite).append((quando, prezzo))
        prima = obiettivo
    return acquisti, vendite


def _confluenza_lunga(df: pd.DataFrame, valori: dict) -> tuple[list, list]:
    """I segnali della confluenza, ognuno con **chi l'ha generato** attaccato.

    Il terzo elemento e' la sola differenza rispetto alle altre strategie, e c'e' per una ragione
    precisa: qui la decisione viene da sei votanti, e la posizione del marcatore sul grafico non
    dice quali abbiano parlato ne' con che contributo. Il grafico lo mostra al passaggio del
    mouse; senza, chi guarda vedrebbe un triangolo e dovrebbe crederci.
    """
    risultato = confluenza_di(df, valori)
    if risultato is None:
        return [], []
    if risultato.modalita == "inversione":
        # **`_solo_lunghe` qui non funziona, e falliva in silenzio.** Tiene come vendite i soli
        # eventi con obiettivo zero, e in questa modalita' gli eventi a zero non esistono per
        # costruzione: ogni ribaltamento corto finiva scartato e sul grafico restavano solo
        # triangoli d'acquisto, senza una sola vendita. Qui un ribaltamento corto **e'** la
        # vendita della posizione lunga precedente, ed e' cosi' che va disegnato.
        compra = [(q, pr) for q, pr, o in risultato.eventi if o > 0]
        vende = [(q, pr) for q, pr, o in risultato.eventi if o <= 0]
    else:
        compra, vende = _solo_lunghe(risultato.eventi)
    return (
        [(quando, prezzo, risultato.spiega(quando)) for quando, prezzo in compra],
        [(quando, prezzo, risultato.spiega(quando)) for quando, prezzo in vende],
    )


def eventi_di_posizione(strategia: str, df: pd.DataFrame, valori: dict) -> list | None:
    """I cambi di posizione da eseguire con `pnl.simulate_positions`, o `None` se non servono.

    La pagina e' costruita su due liste, acquisti e vendite, che `simulate_trading_with_commisions`
    accoppia per indice. Quel formato sa dire «dentro» e «fuori» e **non sa rappresentare una
    posizione corta**: su una strategia sempre a mercato conterebbe le gambe lunghe e tratterebbe
    quelle corte come tempo passato in contanti, cioe' mostrerebbe un profitto che non e' quello
    della strategia. I marcatori si possono disegnare lo stesso -- un ribaltamento corto e' la
    vendita del lungo precedente -- ma il conto no.

    Restituisce gli eventi grezzi `(quando, prezzo, obiettivo)` per la confluenza in modalita'
    inversione e per la struttura degli swing, che va corta; per tutto il resto `None`, e la pagina
    resta sul motore di sempre.
    """
    if strategia == config.STRUCTURE_STRATEGY:
        return _struttura(df, valori)
    if strategia != CONFLUENZA:
        return None
    risultato = confluenza_di(df, valori)
    if risultato is None or risultato.modalita != "inversione":
        return None
    return [e[:3] for e in risultato.eventi]


VUOTA = "-"  # la voce che non seleziona nessuna strategia: si mostra tutto
CONFLUENZA = "Confluence"

# Nella panoramica senza strategia questi due si tolgono, perche' sarebbero doppioni visivi:
# `medie_trend` disegna due delle tre linee di `medie`, e `bande_kama` ha la stessa forma di
# `bande_atr` con finestra e moltiplicatore diversi. Mostrarli tutti metteva in legenda due
# "EMA fast" e due "Upper band", cioe' due etichette identiche su linee diverse -- che e'
# peggio di un'informazione mancante, perche' sembra un errore di lettura di chi guarda.
PANORAMICA_ESCLUSI = (
    "stop_difensivo",
    "medie_trend",
    "bande_kama",
    "etichetta_swing",
    "previsione_ingresso",
    "filtri_atr",
    # The structure's pivots belong to its strategy: in the overview they would be a second set of
    # swing highs and lows next to the window-based ones.
    "pivot_struttura",
    # Le zone hanno senso solo con la loro voce: nella panoramica sarebbero dodici serie in piu'.
    *(chiave for chiave in INDICATORI if chiave.startswith("zona_")),
)


# Quale misura copre quale intervallo. E' una **decisione**, scritta come dato invece che calcolata:
# le griglie sono girate su quattro intervalli, la pagina ne offre nove, e dire "il piu' vicino" e'
# gia' una scelta -- 30m sta in mezzo fra 15m e 1h, e va deciso da che parte cade.
#
# Sotto l'ora nessuna misura di questo progetto ha mai trovato qualcosa che batta il possesso
# passivo: i default a 15m sono i migliori **fra quelli provati**, non buoni. La pagina lo dice.
ANCORA_MISURATA: dict[str, str] = {
    "1m": "15m",
    "3m": "15m",
    "5m": "15m",
    "15m": "15m",
    "30m": "1h",
    "1h": "1h",
    "2h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def ancora_di(intervallo: str) -> str | None:
    """L'intervallo misurato che fa da riferimento per quello scelto, o `None` se non ce n'e' uno."""
    from cryptofarm.trading.tuned_defaults import PER_INTERVALLO

    ancora = ANCORA_MISURATA.get(intervallo)
    return ancora if ancora in PER_INTERVALLO else None


def valori_misurati(strategia: str, intervallo: str) -> dict:
    """I soli parametri per cui una misura ha scelto un valore diverso da quello di `config`.

    Vuoto quando la strategia non e' stata misurata a quell'intervallo, quando il parametro non
    discrimina, o quando la scelta non regge sulla meta' dei dati: in tutti e tre i casi resta il
    default scritto a mano, che e' la scelta prudente.
    """
    from cryptofarm.trading.tuned_defaults import PER_INTERVALLO

    if strategia == CONFLUENZA:
        # Ogni votante gira sul **suo** piano, quindi il suo valore misurato e' quello
        # dell'intervallo del piano -- non di quello scelto nella pagina. Prendere quello della
        # pagina darebbe alla confluenza i default di un altro timeframe, in silenzio.
        misurati: dict = {}
        for votante in confluence.VOTANTI:
            misurati.update(valori_del_piano(votante, intervallo))
        return misurati

    ancora = ancora_di(intervallo)
    return dict(PER_INTERVALLO.get(ancora, {}).get(strategia, {})) if ancora else {}


def valori_del_piano(votante, intervallo: str) -> dict:
    """I valori misurati di un votante, tradotti nei nomi dei suoi widget.

    L'ancora serve anche qui: le griglie coprono quattro intervalli e un piano puo' caderne fuori
    (a base 1h il piano di struttura e' 16h, che nessuno ha misurato). In quel caso non si
    sostituisce niente e restano i default di `config`, che e' la scelta prudente.
    """
    from cryptofarm.trading.tuned_defaults import PER_INTERVALLO

    minuti = interval_to_minutes(intervallo) * confluence.FATTORI[votante.piano]
    ancora = ancora_di(confluence._intervallo(minuti))
    if not ancora or not votante.menu:
        return {}
    misurati = PER_INTERVALLO.get(ancora, {}).get(votante.menu, {})
    return {
        parametro.config: misurati[parametro.misurato]
        for parametro in votante.parametri
        if parametro.misurato in misurati
    }


def valori_predefiniti(strategia: str = "", intervallo: str = "", modalita: str = "") -> dict:
    """Il valore iniziale di ogni parametro noto, cioe' cosa vede la pagina prima che si tocchi
    qualcosa. Serve alla pagina come base su cui scrivere le scelte dei widget, e ai test come
    contesto per calcolare le serie.

    Con `strategia` e `intervallo` i valori misurati per quella coppia si sovrappongono a quelli
    scritti a mano. Senza, si ottengono i default di `config` e basta -- che e' quel che serve ai
    test e a chi calcola una serie fuori dalla pagina.

    `modalita` e' il terzo strato e riguarda la sola confluenza: lo stop non vuol dire la stessa
    cosa nelle due macchine -- in «cancello» chiude, in «inversione» ribalta, cioe' apre
    l'operazione successiva -- e il suo valore di partenza viene da `confluence.STOP_PREDEFINITO`,
    che e' l'unico posto in cui quel numero e' scritto.
    """
    from cryptofarm.trading import config

    valori = {
        nome: getattr(config, nome).value for nome in dir(config) if isinstance(getattr(config, nome), config.Param)
    }
    valori["CONFIRM_VOLUME"] = config.CONFIRM_VOLUME
    valori["CONF_IN_FORMAZIONE"] = config.CONF_IN_FORMAZIONE
    valori["CONF_MODALITA"] = config.CONF_MODALITA
    valori["CONF_ALLOW_SHORT"] = config.CONF_ALLOW_SHORT
    # L'intervallo e' un parametro come gli altri per la confluenza, che da li' ricava i suoi
    # quattro piani. La pagina lo sovrascrive con quello scelto; fuori dalla pagina resta questo.
    valori["INTERVALLO"] = config.INTERVALS[config.INTERVAL_INDEX]
    valori["REQUIRE_CLOUD"] = config.REQUIRE_CLOUD
    valori["ATR_BANDS_EXECUTION"] = config.ATR_BANDS_EXECUTION
    valori["ATR_BANDS_STOP"] = config.ATR_BANDS_STOP
    valori["ATR_BANDS_G"] = config.ATR_BANDS_G
    valori["ATR_BANDS_TURTLE"] = config.ATR_BANDS_TURTLE
    for nome in ("SWING_CHOCH", "SWING_ALIGNED", "SWING_SHORT"):
        valori[nome] = getattr(config, nome)
    if strategia and intervallo:
        valori.update(valori_misurati(strategia, intervallo))
        if strategia == config.ATR_BANDS_STRATEGY:
            valori.update(config.ATR_BANDS_BASE.get(intervallo, {}))
    modalita = modalita or str(valori["CONF_MODALITA"])
    if modalita in confluence.STOP_PREDEFINITO:
        valori["CONF_MODALITA"] = modalita
        valori["CONF_ATR_MULT"] = confluence.STOP_PREDEFINITO[modalita]
    return valori


def indicatori_di(strategia: str, valori: dict | None = None) -> tuple[str, ...]:
    """Gli indicatori da mostrare. Senza strategia selezionata si mostra tutto, come richiesto.

    Con `valori`, la voce delle zone mostra solo gli indicatori delle zone scelte e valide a
    quell'intervallo: senza zone, nessuno. Senza `valori` resta l'elenco completo, che e' quello
    che serve al registro e ai test.
    """
    if strategia not in STRATEGIE:
        return tuple(chiave for chiave in INDICATORI if chiave not in PANORAMICA_ESCLUSI)
    if strategia == config.ZONE_STRATEGY and valori is not None:
        voluti = {c for z in zone_signals.scelti(valori) for c in INDICATORI_ZONA[z]}
        voluti |= {"zona_segnali"} if voluti else set()
        return tuple(c for c in STRATEGIE[strategia].indicatori if c in voluti)
    if strategia == config.ATR_BANDS_STRATEGY and valori is not None:
        # The filters' panel only while one of them is on: switched off, it would be an empty row.
        acceso = valori.get("ATR_BANDS_G") or valori.get("ATR_BANDS_TURTLE")
        return tuple(c for c in STRATEGIE[strategia].indicatori if acceso or c != "filtri_atr")
    return STRATEGIE[strategia].indicatori


def parametri_di(strategia: str, valori: dict | None = None) -> list[str]:
    """I parametri della barra laterale, senza ripetizioni e in ordine stabile.

    Sono l'unione di quelli degli indicatori usati e di quelli propri della strategia: le finestre
    arrivano dagli indicatori, le soglie dalla strategia.
    """
    voluti: list[str] = []
    for chiave in indicatori_di(strategia, valori):
        voluti.extend(INDICATORI[chiave].parametri)
    if strategia in STRATEGIE:
        voluti.extend(STRATEGIE[strategia].parametri)
    else:
        for nota in STRATEGIE.values():
            voluti.extend(nota.parametri)
    return list(dict.fromkeys(voluti))


def pannelli_di(strategia: str, valori: dict | None = None) -> list[str]:
    """I titoli dei riquadri sotto le candele, nell'ordine in cui vanno impilati."""
    return pannelli_degli(indicatori_di(strategia, valori))


def pannelli_degli(chiavi) -> list[str]:
    """Come sopra, ma per un elenco qualunque: la pagina puo' aggiungere l'etichetta del modello,
    che non appartiene a nessuna strategia."""
    titoli: list[str] = []
    for chiave in chiavi:
        pannello = INDICATORI[chiave].pannello
        if pannello is not None and pannello not in titoli:
            titoli.append(pannello)
    return titoli


# -------------------------------------------------------------------------------------------------
# Come si presentano nella barra laterale
# -------------------------------------------------------------------------------------------------
# Il nome della costante dice a cosa serve nel codice; l'etichetta dice cosa muove a chi guarda il
# grafico. `STOP_LOSS_PERCENT` e' "Stop loss %", `TRAIL_ATR_WINDOW` e' "Finestra ATR (uscita)" e non
# semplicemente "ATR", perche' nella stessa vista puo' esserci anche l'ATR delle bande.

# -------------------------------------------------------------------------------------------------
# Come si presentano nella barra laterale
# -------------------------------------------------------------------------------------------------
# Il nome della costante dice a cosa serve nel codice; l'etichetta dice cosa muove a chi guarda il
# grafico. `STOP_LOSS_PERCENT` e' "Stop loss %", `TRAIL_ATR_WINDOW` e' "Finestra ATR (uscita)" e non
# semplicemente "ATR", perche' nella stessa vista puo' esserci anche l'ATR delle bande.

ETICHETTE: dict[str, str] = {
    "ATR_MULTIPLIER": "ATR multiplier",
    "ATR_WINDOW": "ATR window",
    "RSI_SHORT": "RSI fast",
    "RSI_MEDIUM": "RSI mid",
    "RSI_LONG": "RSI slow",
    "EMA_SHORT": "EMA fast",
    "EMA_MEDIUM": "EMA mid",
    "EMA_LONG": "EMA slow",
    "KAMA_POW1": "KAMA power 1",
    "KAMA_POW2": "KAMA power 2",
    "RSI_BUY_LIMIT": "RSI buy threshold",
    "RSI_SELL_LIMIT": "RSI sell threshold",
    "STOP_LOSS_PERCENT": "Stop loss %",
    "NUM_CONDITIONS": "Conditions required",
    "PIVOT_WINDOW": "Swing window",
    "SWING_LEVEL": "Structure level",
    "SWING_TARGET_WINDOW": "Target window (bars per side)",
    "SWING_TARGET_TEMPO": "Time weight along the leg",
    "CONF_THETA_BASE": "Entry threshold",
    "CONF_THETA_MACRO": "Threshold relief from higher planes",
    "CONF_ISTERESI": "Exit hysteresis",
    "CONF_BARRE_MINIME": "Minimum bars held (score exit only)",
    "CONF_PAZIENZA": "Bars below threshold before giving up",
    "CONF_EMIVITA": "Signal half-life (voter bars)",
    "CONF_W_MAX": "Weight cap per voter",
    "CONF_K_FAMIGLIE": "Families required to agree",
    "CONF_INNESCO": "Trigger breakout window",
    "CONF_ATR_WINDOW": "ATR window (trailing exit)",
    "CONF_ATR_MULT": "Stop distance (ATR)",
    "CONF_REGIME_EMA": "Regime plane EMA",
    "CONF_STRUTTURA_EMA": "Structure plane EMA",
    "CONF_ICHIMOKU_FAST": "Tenkan (fast)",
    "CONF_ICHIMOKU_SLOW": "Kijun (slow)",
    "CONF_ICHIMOKU_SPAN": "Cloud span",
    "CONF_ICHIMOKU_CLOUD": "Require cloud (1 = yes)",
    "CONF_FLOW_WINDOW": "OBV and MFI window",
    "CONF_FLOW_MFI_ALTO": "MFI ceiling for longs",
    "CONF_FLOW_MFI_BASSO": "MFI floor for shorts",
    "CONF_PULLBACK_REGIME_EMA": "Regime EMA",
    "CONF_PULLBACK_STOCH_WINDOW": "StochRSI window",
    "CONF_PULLBACK_STOCH_SMOOTH": "StochRSI smoothing",
    "CONF_PULLBACK_OVERSOLD": "Oversold level",
    "CONF_PULLBACK_OVERBOUGHT": "Overbought level",
    "CONF_PULLBACK_ATR_MULT": "Stop distance (ATR)",
    "CONF_BANDE_KAMA": "KAMA window (confirmation)",
    "CONF_BANDE_BAND_MULT": "Band width (ATR, confirmation)",
    "CONF_BANDE_STOP_MULT": "Stop distance (ATR, confirmation)",
    "CONF_BANDE_KAMA_VELOCE": "KAMA window (trigger)",
    "CONF_BANDE_BAND_MULT_VELOCE": "Band width (ATR, trigger)",
    "CONF_BANDE_STOP_MULT_VELOCE": "Stop distance (ATR, trigger)",
    "CONF_ZONE_FAST": "Fast EMA (regime)",
    "CONF_ZONE_SLOW": "Slow EMA (regime)",
    "CONF_ZONE_FAST_STRUTTURA": "Fast EMA (structure)",
    "CONF_ZONE_SLOW_STRUTTURA": "Slow EMA (structure)",
    "CONF_MODELLO_ENTRA": "Model |prediction| in",
    "CONF_MODELLO_ESCI": "Model |prediction| out",
    "ADX_WINDOW": "ADX window",
    "ADX_MIN": "ADX minimum (trend required)",
    "ADX_MAX": "ADX maximum (range required)",
    "REGIME_EMA": "Regime EMA",
    "TRAIL_ATR_WINDOW": "ATR window (exit)",
    "DONCHIAN_CHANNEL": "Channel length",
    "DONCHIAN_ATR_MULT": "Stop distance (ATR)",
    "BB_WINDOW": "Bollinger window",
    "BB_DEV": "Bollinger deviations",
    "KC_WINDOW": "Keltner window",
    "KC_MULTIPLIER": "Keltner multiplier",
    "OBV_WINDOW": "OBV window",
    "SQUEEZE_ATR_MULT": "Stop distance (ATR)",
    "STOCHRSI_WINDOW": "StochRSI window",
    "STOCHRSI_SMOOTH": "StochRSI smoothing",
    "STOCH_OVERSOLD": "Oversold threshold",
    "STOCH_OVERBOUGHT": "Overbought threshold",
    "PULLBACK_ATR_MULT": "Stop distance (ATR)",
    "ICHIMOKU_FAST": "Tenkan",
    "ICHIMOKU_SLOW": "Kijun",
    "ICHIMOKU_SPAN": "Senkou B",
    "REVERSION_KAMA_WINDOW": "KAMA window",
    "REVERSION_BAND_MULT": "Band width (ATR)",
    "REVERSION_STOP_MULT": "Stop distance (ATR)",
    "REVERSION_REGIME_EMA": "Regime EMA (0 = off)",
    "ZONE_TAIL": "Tail, % of 2017-2020",
    "ZONE_BB_WINDOW": "Bollinger window",
    "ZONE_HIGH_WINDOW": "Window high, candles",
    "ZONE_KAMA_FAST": "Fast KAMA window",
    "ZONE_KAMA_SLOW": "Slow KAMA window",
    "ZONE_RETURN_WINDOW": "Return window",
    "ZONE_SLOPE_WINDOW": "EMA slope window",
    "ZONE_VWAP_WINDOW": "VWAP window",
    "OC_EMA_1": "Body EMA 1",
    "OC_EMA_2": "Body EMA 2 (0 = off)",
    "OC_EMA_3": "Body EMA 3 (0 = off)",
    "OC_VOTES_IN": "Votes to enter",
    "OC_VOTES_OUT": "Votes to exit",
}


SOGLIE = "Strategy thresholds"

# Le strategie che nella pagina passano dal motore classico: quello non addebita il costo di
# mantenimento e non conosce la leva, quindi i loro numeri qui sono piu' ottimisti di quelli
# misurati. La pagina lo dice accanto al risultato invece di lasciarlo scoprire per confronto.
NUOVE_SENZA_MANTENIMENTO = (
    "Donchian Breakout",
    "Squeeze Breakout",
    "Ichimoku Trend",
)


def gruppi_di(strategia: str, valori: dict | None = None) -> list[tuple[str, list[str]]]:
    """I riquadri della barra laterale: un titolo e i parametri che ci vanno dentro.

    Un parametro compare **una volta sola**, nel primo gruppo che lo rivendica: `EMA_SHORT` serve
    sia alle medie sia alle bande costruite su KAMA, e disegnarlo due volte darebbe due widget con
    la stessa chiave -- cioe' un errore di Streamlit, non un doppione innocuo.
    """
    gruppi: list[tuple[str, list[str]]] = []
    gia_visti: set[str] = set()
    for chiave in indicatori_di(strategia, valori):
        indicatore = INDICATORI[chiave]
        dentro = [nome for nome in indicatore.parametri if nome not in gia_visti]
        gia_visti.update(dentro)
        if dentro:
            gruppi.append((indicatore.etichetta, dentro))
    if strategia == CONFLUENZA:
        # Un riquadro per votante invece di trentuno campi in fila sotto un titolo solo. I nomi
        # arrivano dal registro, quindi un votante aggiunto porta con se' il proprio riquadro.
        for votante in confluence.VOTANTI:
            dentro = [p.config for p in votante.parametri if p.config not in gia_visti]
            gia_visti.update(dentro)
            if dentro:
                gruppi.append((f"Voter · {votante.nome}", dentro))
    propri = [nome for nome in parametri_di(strategia, valori) if nome not in gia_visti]
    if propri:
        gruppi.append((SOGLIE, propri))
    return gruppi
