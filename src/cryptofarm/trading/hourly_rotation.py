"""Rotazione oraria: ogni ora si classificano pochi asset liquidi e si tengono i migliori.

Specifica in `.claude/docs/hourly-rotation.md` (approvata il 2026-12-02). In breve:

- **universo**: otto asset liquidi e molto seguiti (`UNIVERSO_PREDEFINITO`), al massimo dieci,
  niente meme coin (`ESCLUSI`);
- **classifica**: cinque componenti tecniche (`COMPONENTI`), ciascuna trasformata nel **rango
  percentile fra gli asset** a quella barra, poi media pesata dei ranghi. Pesi uguali di default e
  mai ottimizzati da questo codice: scegliere i parametri sul passato, su questo progetto, trasferisce
  peggio di prenderli a caso (rho = -0,69 sulla rotazione lenta);
- **idoneita'**: si compra solo cio' che e' in rialzo per conto suo (close sopra EMA50 e trend C1
  positivo), non il meno peggio;
- **regime**: BTC sopra la sua media a 100 giorni, letta sull'ultima candela giornaliera **chiusa**
  (`mtf.align_to_lower`); sotto, tutto in contanti;
- **tenuta**: `k` posti; un asset tenuto esce solo oltre il rango `m`, o se non e' piu' idoneo, o
  per regime o stop. La tenuta minima esiste ma e' spenta di default (scelta dell'utente);
- **esecuzione**: ordine limite maker al close della barra, eseguito alla barra dopo solo se il prezzo
  lo attraversa -- la stessa regola di `pnl.maker_fills` -- oppure taker al close.

Tutto qui e' puro: niente Streamlit, niente rete. La pagina e il banco caricano le candele e
chiamano `ruota`. Le decisioni alla barra `t` leggono solo barre chiuse fino a `t`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Callable

import numpy as np
import pandas as pd

from cryptofarm.trading.indicators_extra import ExtraCache
from cryptofarm.trading.mtf import align_to_lower
from cryptofarm.trading.pnl import FEE_PERCENT, TAKER_FEE_PERCENT, calmar, drawdown

# --- universo -----------------------------------------------------------------------------------

# Scelto con l'utente il 2026-12-02: i piu' liquidi e i piu' seguiti. UNI al posto di AVAX, che
# resta fra i candidati. Distorsione nota da scrivere accanto a ogni risultato: e' un universo di
# sopravvissuti scelto oggi.
UNIVERSO_PREDEFINITO: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "LINK", "UNI")
CANDIDATI: tuple[str, ...] = (*UNIVERSO_PREDEFINITO, "AVAX", "DOT", "LTC", "TRX", "NEAR", "ATOM")
# Fuori per regola, non per scelta della barra laterale: imprevedibili per costruzione.
ESCLUSI: tuple[str, ...] = ("DOGE",)
MASSIMO_ASSET = 10
RIFERIMENTO = "BTC"  # serve a C2 e al regime anche quando non e' fra gli asset negoziati
INTERVALLO = "1h"


def simboli(asset: tuple[str, ...] | list[str], valuta: str = "USDT") -> list[str]:
    """`("BTC", "ETH")` -> `["BTCUSDT", "ETHUSDT"]`."""
    return [f"{a}{valuta}" for a in asset]


def valida_universo(asset: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Le regole dell'universo: niente esclusi, niente sconosciuti, al massimo dieci."""
    asset = tuple(dict.fromkeys(asset))
    esclusi = [a for a in asset if a in ESCLUSI]
    if esclusi:
        raise ValueError(f"esclusi per regola (meme coin): {esclusi}")
    ignoti = [a for a in asset if a not in CANDIDATI]
    if ignoti:
        raise ValueError(f"fuori dai candidati: {ignoti}")
    if len(asset) > MASSIMO_ASSET:
        raise ValueError(f"al massimo {MASSIMO_ASSET} asset, ne sono stati chiesti {len(asset)}")
    return asset


# --- parametri ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Parametri:
    """Ogni parametro della strategia, con il suo valore di partenza. Uno solo per pagina, banco e test."""

    # portafoglio
    k: int = 3
    m: int = 5
    tenuta_minima_attiva: bool = False
    tenuta_minima: int = 3
    stop_atr: float = 0.0
    # regime
    regime_attivo: bool = True
    regime_sma: int = 100
    ampiezza_attiva: bool = False
    ampiezza_soglia: float = 0.5
    ampiezza_ema: int = 50
    # idoneita'
    idoneita_ema: int = 50
    # esecuzione
    esecuzione: str = "maker"
    fee: float = FEE_PERCENT
    fee_taker: float = TAKER_FEE_PERCENT
    capitale: float = 100.0
    # C1 trend corretto per il rischio
    peso_trend: float = 1.0
    trend_orizzonti: tuple[int, ...] = (6, 24, 72)
    trend_volatilita: int = 72
    # C2 forza contro BTC
    peso_forza_btc: float = 1.0
    forza_btc_finestra: int = 24
    # C3 struttura del trend
    peso_struttura: float = 1.0
    struttura_ema_corta: int = 20
    struttura_ema_lunga: int = 50
    struttura_atr: int = 14
    struttura_tetto: float = 4.0
    # C4 volume di conferma
    peso_volume: float = 1.0
    volume_finestra: int = 6
    volume_base: int = 168
    # C5 penalita' di ipercomprato
    peso_ipercomprato: float = 1.0
    rsi_finestra: int = 14
    rsi_soglia: float = 70.0

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k deve essere almeno 1")
        if self.m < self.k:
            raise ValueError(f"il rango d'uscita m={self.m} non puo' stare sotto k={self.k}")
        if self.esecuzione not in ("maker", "taker"):
            raise ValueError(f"esecuzione 'maker' o 'taker', non {self.esecuzione!r}")

    def con(self, **modifiche) -> Parametri:
        return replace(self, **modifiche)


def nomi_dei_parametri() -> list[str]:
    return [f.name for f in fields(Parametri)]


def riscaldamento(p: Parametri) -> int:
    """Le barre orarie che servono prima che un asset abbia tutte le componenti e l'idoneita'.

    La pagina ne carica tante in piu' delle ore mostrate, cosi' la finestra visibile e' tutta
    operabile invece di cominciare con giorni di classifica vuota.
    """
    servono = [
        max(p.trend_orizzonti) + p.trend_volatilita,
        p.forza_btc_finestra,
        max(p.struttura_ema_lunga, p.struttura_ema_corta, p.struttura_atr),
        p.volume_finestra + p.volume_base,
        p.rsi_finestra,
        p.idoneita_ema,
    ]
    return int(max(servono)) + 24


# --- componenti ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Contesto:
    """Quello che una componente puo' leggere oltre alle candele del proprio asset."""

    asset: str
    btc_close: pd.Series | None
    parametri: Parametri


@dataclass(frozen=True)
class Componente:
    """Una colonna della classifica. Valore grezzo per asset: piu' alto e' meglio."""

    nome: str
    etichetta: str
    campo_peso: str
    parametri: tuple[str, ...]
    calcola: Callable[[pd.DataFrame, ExtraCache, Contesto], np.ndarray]
    descrizione: str = ""


def _trend(candele: pd.DataFrame, cache: ExtraCache, ctx: Contesto) -> np.ndarray:
    p = ctx.parametri
    close = candele["Close"]
    volatilita = np.log(close).diff().rolling(p.trend_volatilita).std()
    misure = [(close / close.shift(h) - 1.0) / (volatilita * np.sqrt(h)) for h in p.trend_orizzonti]
    return pd.concat(misure, axis=1).mean(axis=1, skipna=False).to_numpy(dtype=float)


def _forza_btc(candele: pd.DataFrame, cache: ExtraCache, ctx: Contesto) -> np.ndarray:
    p = ctx.parametri
    if ctx.asset == RIFERIMENTO:
        valori = np.zeros(len(candele))
        valori[: p.forza_btc_finestra] = np.nan
        return valori
    if ctx.btc_close is None:
        return np.full(len(candele), np.nan)
    rapporto = candele["Close"] / ctx.btc_close.reindex(candele.index)
    return (rapporto / rapporto.shift(p.forza_btc_finestra) - 1.0).to_numpy(dtype=float)


def _struttura(candele: pd.DataFrame, cache: ExtraCache, ctx: Contesto) -> np.ndarray:
    p = ctx.parametri
    close = candele["Close"].to_numpy(dtype=float)
    corta = cache.ema(p.struttura_ema_corta)
    lunga = cache.ema(p.struttura_ema_lunga)
    atr = cache.atr(p.struttura_atr)
    with np.errstate(divide="ignore", invalid="ignore"):
        distanza = np.clip((close - lunga) / atr, -p.struttura_tetto, p.struttura_tetto)
    # Senza la corta sopra la lunga la struttura non c'e': il valore resta negativo.
    valori = np.where(corta > lunga, distanza, -np.abs(distanza))
    valori[~np.isfinite(atr) | (atr <= 0) | ~np.isfinite(corta) | ~np.isfinite(lunga)] = np.nan
    return valori


def _volume(candele: pd.DataFrame, cache: ExtraCache, ctx: Contesto) -> np.ndarray:
    p = ctx.parametri
    volume = candele["Volume"]
    segno = np.sign(candele["Close"] - candele["Open"])
    firmato = (volume * segno).rolling(p.volume_finestra).sum()
    base = volume.rolling(p.volume_finestra).sum().rolling(p.volume_base).median()
    return (firmato / base.where(base > 0)).to_numpy(dtype=float)


def rsi(close: pd.Series, finestra: int) -> pd.Series:
    """RSI di Wilder, la stessa formula di `ta.momentum.RSIIndicator` (media esponenziale 1/n)."""
    delta = close.diff()
    su = delta.clip(lower=0).ewm(alpha=1.0 / finestra, adjust=False, min_periods=finestra).mean()
    giu = (-delta.clip(upper=0)).ewm(alpha=1.0 / finestra, adjust=False, min_periods=finestra).mean()
    rs = su / giu
    valori = 100.0 - 100.0 / (1.0 + rs)
    return valori.where(giu > 0, 100.0).where(su.notna())


def _ipercomprato(candele: pd.DataFrame, cache: ExtraCache, ctx: Contesto) -> np.ndarray:
    p = ctx.parametri
    valori = rsi(candele["Close"], p.rsi_finestra)
    return (-(valori - p.rsi_soglia).clip(lower=0)).to_numpy(dtype=float)


COMPONENTI: dict[str, Componente] = {}


def registra(componente: Componente) -> Componente:
    """Aggiungere una componente e' registrarla: punteggio, barra laterale e test la vedono da se'."""
    COMPONENTI[componente.nome] = componente
    return componente


registra(
    Componente(
        "trend",
        "C1 · Risk-adjusted trend",
        "peso_trend",
        ("trend_orizzonti", "trend_volatilita"),
        _trend,
        "Return over 6/24/72 h divided by the asset's own hourly volatility: a move per unit of noise.",
    )
)
registra(
    Componente(
        "forza_btc",
        "C2 · Strength against BTC",
        "peso_forza_btc",
        ("forza_btc_finestra",),
        _forza_btc,
        "Change of the asset/BTC ratio: what the asset does beyond the market.",
    )
)
registra(
    Componente(
        "struttura",
        "C3 · Trend structure",
        "peso_struttura",
        ("struttura_ema_corta", "struttura_ema_lunga", "struttura_atr", "struttura_tetto"),
        _struttura,
        "Distance of the close from EMA50 in ATRs, negative unless EMA20 sits above EMA50.",
    )
)
registra(
    Componente(
        "volume",
        "C4 · Volume confirmation",
        "peso_volume",
        ("volume_finestra", "volume_base"),
        _volume,
        "Signed volume of the last hours against its usual level: a rise with participation.",
    )
)
registra(
    Componente(
        "ipercomprato",
        "C5 · Over-extension penalty",
        "peso_ipercomprato",
        ("rsi_finestra", "rsi_soglia"),
        _ipercomprato,
        "RSI above the threshold lowers the score: the short-term reversal side.",
    )
)


def pesi(p: Parametri) -> dict[str, float]:
    """Le componenti accese con il loro peso; peso zero vuol dire spenta."""
    return {nome: float(getattr(p, c.campo_peso)) for nome, c in COMPONENTI.items() if getattr(p, c.campo_peso) > 0}


# --- dalle candele alla classifica --------------------------------------------------------------


def indice_comune(candele: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """L'unione degli indici: un asset quotato dopo resta NaN prima della sua prima candela."""
    indice = pd.DatetimeIndex([])
    for frame in candele.values():
        indice = indice.union(frame.index)
    return pd.DatetimeIndex(indice, name="Open time")


def componenti(
    candele: dict[str, pd.DataFrame], p: Parametri, btc_close: pd.Series | None = None
) -> dict[str, pd.DataFrame]:
    """Valori grezzi di ogni componente: indice = ore comuni, colonne = asset.

    Ogni asset si calcola sulle **sue** candele (le NaN di un asset quotato dopo non contaminano le
    medie) e poi si allinea all'indice comune.
    """
    indice = indice_comune(candele)
    if btc_close is None and RIFERIMENTO in candele:
        btc_close = candele[RIFERIMENTO]["Close"]
    grezzi: dict[str, dict[str, pd.Series]] = {nome: {} for nome in COMPONENTI}
    for asset, frame in candele.items():
        frame = frame.dropna(subset=["Close"])
        cache = ExtraCache(frame)
        ctx = Contesto(asset, btc_close, p)
        for nome, comp in COMPONENTI.items():
            grezzi[nome][asset] = pd.Series(comp.calcola(frame, cache, ctx), index=frame.index)
    return {nome: pd.DataFrame(serie).reindex(indice) for nome, serie in grezzi.items()}


def ranghi_percentili(valori: pd.DataFrame) -> pd.DataFrame:
    """Rango percentile fra gli asset a ogni ora, in (0, 1], 1 = migliore. NaN resta NaN."""
    return valori.rank(axis=1, pct=True, method="average")


def punteggio(comp: dict[str, pd.DataFrame], p: Parametri) -> pd.DataFrame:
    """Media pesata dei ranghi percentili delle componenti accese.

    Un asset senza tutte le componenti accese a quella barra (riscaldamento, non ancora quotato) non
    ha punteggio: non viene classificato, invece di esserlo su meta' delle informazioni.
    """
    accese = pesi(p)
    if not accese:
        raise ValueError("nessuna componente accesa: almeno un peso deve essere positivo")
    totale = sum(accese.values())
    somma = None
    for nome, peso in accese.items():
        termine = ranghi_percentili(comp[nome]) * (peso / totale)
        somma = termine if somma is None else somma + termine
    return somma


def classifica(punti: pd.DataFrame) -> pd.DataFrame:
    """1 = punteggio piu' alto a quell'ora. A parita' vince l'ordine delle colonne, stabile."""
    return punti.rank(axis=1, ascending=False, method="first")


def idoneita(candele: dict[str, pd.DataFrame], comp: dict[str, pd.DataFrame], punti: pd.DataFrame, p: Parametri):
    """Filtri assoluti: close sopra EMA `idoneita_ema`, trend C1 positivo, punteggio presente."""
    indice = punti.index
    sopra = {}
    for asset, frame in candele.items():
        frame = frame.dropna(subset=["Close"])
        ema = pd.Series(ExtraCache(frame).ema(p.idoneita_ema), index=frame.index)
        sopra[asset] = (frame["Close"] > ema).reindex(indice).fillna(False).astype(bool)
    sopra = pd.DataFrame(sopra)[punti.columns]
    trend_positivo = (comp["trend"][punti.columns] > 0).fillna(False)
    return sopra & trend_positivo & punti.notna()


def regime(giornaliere: dict[str, pd.DataFrame], indice_orario: pd.DatetimeIndex, p: Parametri) -> pd.Series:
    """Vero dove si puo' operare. Legge l'ultima candela giornaliera **chiusa** al momento della
    decisione, che e' il close della barra oraria (apertura + 1 h). Prima che la media esista: falso.
    """
    if not p.regime_attivo:
        return pd.Series(True, index=indice_orario)
    decisione = indice_orario + pd.Timedelta(hours=1)
    btc = giornaliere[RIFERIMENTO]["Close"]
    sma = btc.rolling(p.regime_sma).mean()
    sopra = (btc > sma).astype(float).where(sma.notna())
    acceso = align_to_lower(sopra, btc.index, "1d", decisione)
    acceso = np.nan_to_num(acceso, nan=0.0) > 0.5
    if p.ampiezza_attiva:
        quote = []
        for frame in giornaliere.values():
            close = frame["Close"]
            ema = close.ewm(span=p.ampiezza_ema, adjust=False, min_periods=p.ampiezza_ema).mean()
            sopra_ema = (close > ema).astype(float).where(ema.notna())
            quote.append(align_to_lower(sopra_ema, close.index, "1d", decisione))
        # Media sui soli asset con una EMA gia' formata; dove nessuno ce l'ha l'ampiezza vale 0.
        matrice = np.vstack(quote) if quote else np.full((1, len(decisione)), np.nan)
        noti = np.isfinite(matrice).sum(axis=0)
        ampiezza = np.where(noti > 0, np.nansum(matrice, axis=0) / np.maximum(noti, 1), 0.0)
        acceso &= np.nan_to_num(ampiezza, nan=0.0) >= p.ampiezza_soglia
    return pd.Series(acceso, index=indice_orario)


# --- la decisione di una barra ------------------------------------------------------------------


@dataclass
class Posizione:
    asset: str
    barra_ingresso: int
    prezzo: float
    quantita: float
    costo: float  # contante uscito, commissione compresa
    commissione: float
    rango: float
    punteggio: float
    esecuzione: str
    massimo_close: float


def decidi(
    tenuti: dict[str, int],
    rango: dict[str, float],
    idoneo: dict[str, bool],
    regime_acceso: bool,
    stop_colpito: dict[str, bool],
    p: Parametri,
) -> tuple[dict[str, str], list[str]]:
    """Le regole del §1.6 per una barra: chi esce (con il motivo) e chi entra, in ordine di rango.

    `tenuti` mappa ogni asset tenuto alle ore di tenuta. Pura, senza prezzi: e' il pezzo da leggere
    per capire *perche'* e' successa un'operazione.
    """
    uscite: dict[str, str] = {}
    for asset, ore in tenuti.items():
        r = rango.get(asset, np.nan)
        if not regime_acceso:
            uscite[asset] = "regime"
        elif not idoneo.get(asset, False) or not np.isfinite(r):
            uscite[asset] = "ineligible"
        elif stop_colpito.get(asset, False):
            uscite[asset] = "stop"
        elif r > p.m and (not p.tenuta_minima_attiva or ore >= p.tenuta_minima):
            uscite[asset] = "rank"
    if not regime_acceso:
        return uscite, []
    restano = [a for a in tenuti if a not in uscite]
    liberi = p.k - len(restano)
    candidati = sorted(
        (a for a, r in rango.items() if np.isfinite(r) and r <= p.k and idoneo.get(a, False) and a not in tenuti),
        key=lambda a: rango[a],
    )
    return uscite, candidati[: max(liberi, 0)]


# --- simulazione --------------------------------------------------------------------------------


@dataclass
class Esito:
    operazioni: pd.DataFrame
    equity: pd.Series
    slot_usati: pd.Series
    punteggio: pd.DataFrame
    rango: pd.DataFrame
    idoneita: pd.DataFrame
    regime: pd.Series
    conteggi: dict = field(default_factory=dict)
    parametri: Parametri = field(default_factory=Parametri)
    # Il rango percentile di ogni componente accesa (1 = migliore), per spiegare una classifica.
    ranghi_componenti: dict = field(default_factory=dict)


COLONNE_OPERAZIONI = [
    "asset",
    "ingresso",
    "prezzo_ingresso",
    "quantita",
    "uscita",
    "prezzo_uscita",
    "lordo_%",
    "commissioni",
    "netto",
    "netto_%",
    "motivo",
    "rango_ingresso",
    "punteggio_ingresso",
    "ore",
    "esecuzione_ingresso",
    "esecuzione_uscita",
]


def _matrice(candele: dict[str, pd.DataFrame], indice: pd.DatetimeIndex, colonna: str, asset: list[str]) -> np.ndarray:
    return np.column_stack([candele[a][colonna].reindex(indice).to_numpy(dtype=float) for a in asset])


def _atr_allineato(frame: pd.DataFrame, indice: pd.DatetimeIndex, finestra: int) -> np.ndarray:
    frame = frame.dropna(subset=["Close"])
    return pd.Series(ExtraCache(frame).atr(finestra), index=frame.index).reindex(indice).to_numpy(dtype=float)


def simula(
    candele: dict[str, pd.DataFrame],
    punti: pd.DataFrame,
    rango: pd.DataFrame,
    idonei: pd.DataFrame,
    acceso: pd.Series,
    p: Parametri,
) -> Esito:
    """Capitale condiviso in `k` posti, decisioni al close della barra `t`, esecuzione a `t` o `t+1`.

    - **taker**: tutto al close di `t`, commissione taker; il ricavato delle uscite si reinveste subito;
    - **maker**: limite al close di `t`. L'ingresso si esegue alla barra `t+1` se il minimo scende
      **sotto** il prezzo, altrimenti il posto resta vuoto e l'asset si rivaluta all'ora dopo; l'uscita
      si esegue se il massimo sale sopra il prezzo, altrimenti a mercato al close di `t+1` con la
      commissione taker. E' la regola di `pnl.maker_fills` (pazienza 1, `through=True`). Il ricavato
      di un'uscita ancora in corso non finanzia gli ingressi decisi alla stessa barra: si sa solo
      dopo. Un posto viene aperto con `min(contante, equity / k)`; sotto la meta' di `equity / k`
      si lascia vuoto invece di aprire una posizione a meta'.
    """
    asset = list(punti.columns)
    indice = punti.index
    n = len(indice)
    massimi = _matrice(candele, indice, "High", asset)
    minimi = _matrice(candele, indice, "Low", asset)
    chiusure = _matrice(candele, indice, "Close", asset)
    # Lo stop e' l'unico che legge l'ATR qui: spento lo stop, non lo si calcola.
    atr = (
        np.column_stack([_atr_allineato(candele[a], indice, p.struttura_atr) for a in asset])
        if p.stop_atr > 0
        else None
    )
    rango_v = rango.to_numpy(dtype=float)
    punti_v = punti.to_numpy(dtype=float)
    idonei_v = idonei.to_numpy(dtype=bool)
    acceso_v = acceso.reindex(indice).fillna(False).to_numpy(dtype=bool)
    fee_m, fee_t = p.fee / 100.0, p.fee_taker / 100.0

    contante = float(p.capitale)
    tenute: dict[int, Posizione] = {}
    ingressi_pendenti: dict[int, tuple[float, float, float, float]] = {}  # j -> (prezzo, quantita, rango, punteggio)
    uscite_pendenti: dict[int, tuple[float, str]] = {}  # j -> (prezzo, motivo)
    operazioni: list[dict] = []
    equity = np.full(n, np.nan)
    slot = np.zeros(n, dtype=int)
    conteggi = {"ingressi_maker": 0, "ingressi_mancati": 0, "uscite_maker": 0, "uscite_taker": 0, "ingressi_taker": 0}

    def _valore_tenute(t: int) -> float:
        """Le posizioni a mercato al close di `t`; un buco nei dati tiene l'ultimo close noto."""
        totale = 0.0
        for j, pos in tenute.items():
            prezzo = chiusure[t, j]
            if not np.isfinite(prezzo):
                passate = chiusure[: t + 1, j]
                passate = passate[np.isfinite(passate)]
                prezzo = passate[-1] if len(passate) else pos.prezzo
            totale += pos.quantita * prezzo
        return totale

    def _chiudi(j: int, t: int, prezzo: float, commissione_frazione: float, motivo: str, modo: str) -> None:
        nonlocal contante
        pos = tenute.pop(j)
        ricavo = pos.quantita * prezzo
        commissione = ricavo * commissione_frazione
        contante += ricavo - commissione
        netto = ricavo - commissione - pos.costo
        operazioni.append(
            {
                "asset": asset[j],
                "ingresso": indice[pos.barra_ingresso],
                "prezzo_ingresso": pos.prezzo,
                "quantita": pos.quantita,
                "uscita": indice[t],
                "prezzo_uscita": prezzo,
                "lordo_%": (prezzo / pos.prezzo - 1.0) * 100.0,
                "commissioni": pos.commissione + commissione,
                "netto": netto,
                "netto_%": netto / pos.costo * 100.0 if pos.costo else np.nan,
                "motivo": motivo,
                "rango_ingresso": pos.rango,
                "punteggio_ingresso": pos.punteggio,
                "ore": t - pos.barra_ingresso,
                "esecuzione_ingresso": pos.esecuzione,
                "esecuzione_uscita": modo,
            }
        )

    def _apri(j: int, t: int, prezzo: float, quantita: float, frazione: float, r: float, s: float, modo: str) -> None:
        nonlocal contante
        nozionale = quantita * prezzo
        commissione = nozionale * frazione
        contante -= nozionale + commissione
        tenute[j] = Posizione(asset[j], t, prezzo, quantita, nozionale + commissione, commissione, r, s, modo, prezzo)

    for t in range(n):
        # 1. Esecuzione degli ordini maker piazzati al close di t-1, dentro la barra t.
        for j, (prezzo, motivo) in list(uscite_pendenti.items()):
            if np.isfinite(massimi[t, j]) and massimi[t, j] > prezzo:
                _chiudi(j, t, prezzo, fee_m, motivo, "maker")
                conteggi["uscite_maker"] += 1
            else:
                _chiudi(j, t, chiusure[t, j] if np.isfinite(chiusure[t, j]) else prezzo, fee_t, motivo, "taker")
                conteggi["uscite_taker"] += 1
        uscite_pendenti.clear()
        for j, (prezzo, quantita, r, s) in list(ingressi_pendenti.items()):
            contante += prezzo * quantita * (1.0 + fee_m)  # restituisce la riserva, poi riapre se eseguito
            if np.isfinite(minimi[t, j]) and minimi[t, j] < prezzo:
                _apri(j, t, prezzo, quantita, fee_m, r, s, "maker")
                conteggi["ingressi_maker"] += 1
            else:
                conteggi["ingressi_mancati"] += 1
        ingressi_pendenti.clear()

        # 2. Decisione al close di t.
        for j, pos in tenute.items():
            if np.isfinite(chiusure[t, j]):
                pos.massimo_close = max(pos.massimo_close, chiusure[t, j])
        stop = {}
        if p.stop_atr > 0 and t > 0:
            for j, pos in tenute.items():
                # Livello noto prima di t: massimo dei close fino a t-1 e ATR di t-1.
                massimo_prima = pos.prezzo
                if t > pos.barra_ingresso:
                    massimo_prima = max(pos.prezzo, np.nanmax(chiusure[pos.barra_ingresso : t, j]))
                livello = massimo_prima - p.stop_atr * atr[t - 1, j]
                stop[asset[j]] = bool(np.isfinite(livello) and chiusure[t, j] < livello)
        rango_t = {asset[j]: rango_v[t, j] for j in range(len(asset))}
        idoneo_t = {asset[j]: bool(idonei_v[t, j]) for j in range(len(asset))}
        tenuti_ore = {asset[j]: t - pos.barra_ingresso for j, pos in tenute.items()}
        uscite, ingressi = decidi(tenuti_ore, rango_t, idoneo_t, bool(acceso_v[t]), stop, p)

        valore = contante + _valore_tenute(t)
        for nome, motivo in uscite.items():
            j = asset.index(nome)
            if p.esecuzione == "taker":
                _chiudi(j, t, chiusure[t, j], fee_t, motivo, "taker")
                conteggi["uscite_taker"] += 1
            elif t < n - 1:
                uscite_pendenti[j] = (chiusure[t, j], motivo)
            # All'ultima barra un'uscita maker non ha una barra dopo in cui eseguirsi: la posizione
            # resta aperta e segnata a mercato, invece di inventare un prezzo d'uscita.
        quota = valore / p.k
        frazione = fee_t if p.esecuzione == "taker" else fee_m
        for nome in ingressi:
            j = asset.index(nome)
            prezzo = chiusure[t, j]
            nozionale = min(contante / (1.0 + frazione), quota)
            if not np.isfinite(prezzo) or nozionale < 0.5 * quota:
                continue
            quantita = nozionale / prezzo
            if p.esecuzione == "taker":
                _apri(j, t, prezzo, quantita, frazione, rango_v[t, j], punti_v[t, j], "taker")
                conteggi["ingressi_taker"] += 1
            elif t < n - 1:
                contante -= nozionale * (1.0 + frazione)  # riservato fino all'esito dell'ordine
                ingressi_pendenti[j] = (prezzo, quantita, rango_v[t, j], punti_v[t, j])

        riservato = sum(pz * q * (1.0 + fee_m) for pz, q, _, _ in ingressi_pendenti.values())
        equity[t] = contante + riservato + _valore_tenute(t)
        slot[t] = len(tenute)

    # Le posizioni ancora aperte restano aperte: si segnano a mercato, senza inventare un'uscita.
    for j, pos in tenute.items():
        ultimo = chiusure[n - 1, j]
        operazioni.append(
            {
                "asset": asset[j],
                "ingresso": indice[pos.barra_ingresso],
                "prezzo_ingresso": pos.prezzo,
                "quantita": pos.quantita,
                "uscita": pd.NaT,
                "prezzo_uscita": np.nan,
                "lordo_%": (ultimo / pos.prezzo - 1.0) * 100.0,
                "commissioni": pos.commissione,
                "netto": np.nan,
                "netto_%": np.nan,
                "motivo": "open",
                "rango_ingresso": pos.rango,
                "punteggio_ingresso": pos.punteggio,
                "ore": n - 1 - pos.barra_ingresso,
                "esecuzione_ingresso": pos.esecuzione,
                "esecuzione_uscita": "",
            }
        )
    tabella = pd.DataFrame(operazioni, columns=COLONNE_OPERAZIONI)
    if len(tabella):
        tabella = tabella.sort_values("ingresso", kind="stable").reset_index(drop=True)
    return Esito(
        operazioni=tabella,
        equity=pd.Series(equity, index=indice, name="equity"),
        slot_usati=pd.Series(slot, index=indice, name="slot"),
        punteggio=punti,
        rango=rango,
        idoneita=idonei,
        regime=acceso.reindex(indice).fillna(False),
        conteggi=conteggi,
        parametri=p,
    )


# --- tutto in una chiamata ----------------------------------------------------------------------


def ruota(
    candele: dict[str, pd.DataFrame],
    giornaliere: dict[str, pd.DataFrame],
    p: Parametri = Parametri(),
    riferimento: pd.DataFrame | None = None,
) -> Esito:
    """Dalle candele orarie (per asset negoziato) e giornaliere (almeno BTC) all'esito.

    Gli asset negoziati sono le chiavi di `candele`. Se BTC non e' fra questi, le sue candele orarie
    si passano in `riferimento`: servono alla forza contro BTC (C2), non vengono mai comprate.
    """
    if not candele:
        raise ValueError("nessun asset")
    if p.regime_attivo and RIFERIMENTO not in giornaliere:
        raise ValueError("il regime legge le candele giornaliere di BTC, che mancano")
    if RIFERIMENTO in candele:
        btc_close = candele[RIFERIMENTO]["Close"]
    else:
        btc_close = riferimento["Close"] if riferimento is not None else None
    comp = componenti(candele, p, btc_close=btc_close)
    punti = punteggio(comp, p)
    rango = classifica(punti)
    idonei = idoneita(candele, comp, punti, p)
    acceso = regime(giornaliere, punti.index, p)
    esito = simula(candele, punti, rango, idonei, acceso, p)
    esito.ranghi_componenti = {nome: ranghi_percentili(comp[nome]) for nome in pesi(p)}
    return esito


# --- lettura ------------------------------------------------------------------------------------


def riferimenti(candele: dict[str, pd.DataFrame], capitale: float = 100.0) -> dict[str, pd.Series]:
    """Universo a peso uguale tenuto fermo (dagli asset che esistono alla prima ora) e BTC tenuto.

    Il primo e' quello che conta: ha la stessa distorsione da sopravvivenza della rotazione, quindi il
    confronto isola cio' che aggiunge la classifica.
    """
    indice = indice_comune(candele)
    chiusure = pd.DataFrame({a: f["Close"] for a, f in candele.items()}).reindex(indice).ffill()
    primi = chiusure.iloc[0]
    vivi = primi.notna()
    pesi_iniziali = vivi / vivi.sum()
    universo = capitale * (chiusure.loc[:, vivi] / primi[vivi]).mul(pesi_iniziali[vivi]).sum(axis=1)
    uscita = {"universo a peso uguale": universo.rename("universo")}
    if RIFERIMENTO in chiusure:
        btc = chiusure[RIFERIMENTO]
        uscita["BTC tenuto"] = (capitale * btc / btc.dropna().iloc[0]).rename("BTC")
    return uscita


def statistiche(esito: Esito) -> dict:
    """Le metriche del §1.8 sulle operazioni chiuse e sulla curva del capitale."""
    equity = esito.equity.dropna()
    chiuse = esito.operazioni[esito.operazioni["motivo"] != "open"]
    giorni = (equity.index[-1] - equity.index[0]).total_seconds() / 86400 if len(equity) > 1 else 0.0
    vinte = chiuse[chiuse["netto"] > 0]
    perse = chiuse[chiuse["netto"] <= 0]
    media_vinte = vinte["netto_%"].mean() if len(vinte) else np.nan
    media_perse = perse["netto_%"].mean() if len(perse) else np.nan
    c = esito.conteggi
    tentati = c.get("ingressi_maker", 0) + c.get("ingressi_mancati", 0)
    capitale = esito.parametri.capitale
    return {
        "rendimento_%": float((equity.iloc[-1] / capitale - 1.0) * 100.0) if len(equity) else np.nan,
        "pnl": float(equity.iloc[-1] - capitale) if len(equity) else np.nan,
        "drawdown_%": drawdown(equity.to_numpy()) if len(equity) else np.nan,
        "calmar": calmar(equity.to_numpy(), equity.index) if giorni >= 180 else np.nan,
        "operazioni": int(len(chiuse)),
        "aperte": int((esito.operazioni["motivo"] == "open").sum()),
        "operazioni_al_giorno": float(len(chiuse) / giorni) if giorni > 0 else np.nan,
        "ore_medie": float(chiuse["ore"].mean()) if len(chiuse) else np.nan,
        "esposizione_%": float((esito.slot_usati > 0).mean() * 100.0),
        "slot_medi": float(esito.slot_usati.mean()),
        "commissioni": float(esito.operazioni["commissioni"].sum()),
        "win_rate_%": float(len(vinte) / len(chiuse) * 100.0) if len(chiuse) else np.nan,
        "netto_medio_%": float(chiuse["netto_%"].mean()) if len(chiuse) else np.nan,
        "payoff": float(media_vinte / abs(media_perse)) if media_perse and np.isfinite(media_perse) else np.nan,
        "riempimento_maker_%": float(c.get("ingressi_maker", 0) / tentati * 100.0) if tentati else np.nan,
        "regime_acceso_%": float(esito.regime.mean() * 100.0),
        "motivi_uscita": chiuse["motivo"].value_counts().to_dict(),
    }
