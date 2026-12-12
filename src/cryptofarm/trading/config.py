"""Valori di partenza del simulatore, fuori dal codice della pagina.

La pagina Streamlit portava una sessantina di numeri scritti in mezzo alle chiamate ai widget:
per cambiare il default di una finestra bisognava cercarla dentro il layout. Qui ognuno ha un
nome, e `simulator.py` si limita a disporli.

I valori sono quelli di prima, invariati. L'unica eccezione e' `CSV_FILE`, che conteneva un
percorso Windows di un'altra macchina: ora si legge da `MARKET_DATA_CSV` e altrimenti resta vuoto.
"""

from __future__ import annotations

import os
from typing import NamedTuple


class Param(NamedTuple):
    """Un campo numerico della barra laterale: valore iniziale e limiti.

    `widget` si espande direttamente in `st.number_input`. I tipi contano: interi e decimali
    scritti come tali qui producono lo stesso widget di prima.
    """

    value: float
    minimum: float
    maximum: float
    step: float

    @property
    def widget(self) -> dict:
        return {"value": self.value, "min_value": self.minimum, "max_value": self.maximum, "step": self.step}


# Mercato
ASSET = "BTC"
CURRENCY = "USDC"
INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "1d"]
INTERVAL_INDEX = 3
TIME_HOURS = {"value": 240, "min_value": 0, "step": 24}
WALLET = {"value": 100, "min_value": 0, "step": 1}
# Commissione per gamba: copia letterale di `pnl.FEE_PERCENT` (maker futures Binance, 0,02%).
# Il test `test_fee_constants_agree` le tiene uguali.
FEE_PERCENT = Param(0.02, 0.0, 1.0, 0.01)

# Il nome sta in una costante perche' lo usano sia il menu sia il dispatch di
# `trading_analysis`, e perche' la pagina lo toglie dalle opzioni quando manca il modello.
AI_STRATEGY = "AI Model"

# La confluenza non e' una strategia come le altre: legge quattro piani temporali ricavati
# dall'intervallo scelto, e sotto una certa lunghezza di storia i piani lunghi non esistono. Il
# nome sta in una costante perche' lo usano il menu, il registro e la pagina, che la avvisa.
CONFLUENCE_STRATEGY = "Confluence"

# I segnali delle zone (`zone_signals`): marca le candele, non opera. Il nome serve al menu, al registro e alla
# pagina, che per questa voce mostra il selettore delle zone al posto delle operazioni.
ZONE_STRATEGY = "Zone Signals"

# Wyckoff's last point of support on the close's swing hierarchy (`swing_structure`). It needs the
# level above the one it trades built first, so a short history shows no trade: the page says so.
STRUCTURE_STRATEGY = "Swing Structure (Wyckoff LPS)"

# Long when the EMA of the close sits above the EMA of the open, i.e. the mean candle body is green
# (`strategies.open_close_ema_simulation`). It is the signal the defective «Trend Zones» measured
# before August 2026, back under its own name and with up to three lengths voting.
OPEN_CLOSE_STRATEGY = "Open/Close EMA"

# Il menu e' stato potato sulle misure di `.claude/docs/ricerca-quant-ml.md` §2: scelta della
# configurazione sul 2021-2023, resa sul 2024-2026, su BTC/ETH/SOL/XRP/BNB a 1d e 4h. Restano le
# voci che fuori campione hanno mediana positiva o almeno due celle su dieci sopra il possesso
# passivo. Le sette tolte -- Close Buy/Sell Limits, Close ATR, Close Bullish EMA, Green Candles,
# ATR Live Trade, Trend Pullback, Band Reversion -- restano in `strategies.py` e nel golden master:
# sono uscite dal menu, non dal repository, e la misura si rifa' con `scripts/strategy_sweep`.
STRATEGIES = [
    "-",
    "ATR Bands",
    "Trend Zones",
    OPEN_CLOSE_STRATEGY,
    "Close EMA Crossover",
    "Close RSI Reverse",
    "Supertrend",
    "TP/SL with ATR",
    AI_STRATEGY,
    "Ichimoku Trend",
    "Squeeze Breakout",
    "Donchian Breakout",
    CONFLUENCE_STRATEGY,
    ZONE_STRATEGY,
    STRUCTURE_STRATEGY,
]

# Indicatori
ATR_MULTIPLIER = Param(1.6, 0.1, 50.0, 0.1)
ATR_WINDOW = Param(5, 1, 100, 1)
RSI_SHORT = Param(12, 2, 500, 1)
RSI_MEDIUM = Param(24, 2, 500, 1)
RSI_LONG = Param(36, 2, 500, 1)
EMA_SHORT = Param(10, 1, 500, 1)
EMA_MEDIUM = Param(50, 1, 500, 1)
EMA_LONG = Param(200, 1, 500, 1)
KAMA_POW1 = Param(2, 1, 1000, 1)
KAMA_POW2 = Param(30, 1, 1000, 1)

# Strategia
RSI_BUY_LIMIT = Param(25, 0, 100, 1)
RSI_SELL_LIMIT = Param(75, 0, 100, 1)
STOP_LOSS_PERCENT = Param(99.0, 0.1, 100.0, 1.0)
NUM_CONDITIONS = Param(1, 1, 10, 1)
PIVOT_WINDOW = Param(100, 2, 500, 2)

# L'etichetta del modello a swing. La finestra e' quella con cui si cercano gli estremi locali:
# un massimo e' tale se e' il piu' alto fra le 50 barre prima e le 50 dopo. Non e' un parametro di
# strategia -- l'etichetta guarda avanti fino all'estremo successivo e non e' operabile -- ma il
# modo di guardare cosa il modello sta imparando.
SWING_TARGET_WINDOW = Param(50, 4, 2000, 2)
# Lo smoothing temporale: quanto del percorso fra due estremi lo dice il tempo e quanto il prezzo.
# A 0 e' solo prezzo, ed e' il difetto della versione a rango: l'etichetta insegue. A 1 e' solo
# tempo, e ignora che il prezzo possa tornare sui suoi passi.
#
# Il valore di partenza deve restare uguale a `ml.labeling.TIME_WEIGHT`, la costante con cui
# `swing_trainer` etichetta: un modello addestrato a 0,7 e un grafico disegnato a 0,5 mostrano due
# curve diverse chiamandole entrambe «l'etichetta», ed e' gia' successo. Qui e' ricopiato invece di
# importato perche' questo modulo non dipende da nulla di proposito; a tenerli agganciati c'e'
# `tests/test_swing_target.py::test_la_pagina_parte_dallo_smoothing_con_cui_si_addestra`.
SWING_TARGET_TEMPO = Param(0.7, 0.0, 1.0, 0.1)

# Le strategie nuove (`strategies_ls.py`), sempre solo lunghe nella pagina.
# I default sono quelli con cui sono state misurate in `.claude/docs/strategie-nuove.md`: dove due
# strategie usano lo stesso indicatore con un default diverso -- il moltiplicatore dell'ATR e' 3,0
# per la rottura di canale, 2,5 per la compressione, 2,0 per il rientro -- ognuna tiene il suo,
# invece di allinearle a un valore medio che non e' stato misurato per nessuna.
ADX_WINDOW = Param(14, 2, 100, 1)
ADX_MIN = Param(20.0, 0.0, 100.0, 1.0)
ADX_MAX = Param(20.0, 0.0, 100.0, 1.0)
REGIME_EMA = Param(200, 0, 500, 10)
TRAIL_ATR_WINDOW = Param(14, 2, 100, 1)

DONCHIAN_CHANNEL = Param(20, 5, 200, 1)
DONCHIAN_ATR_MULT = Param(3.0, 0.5, 10.0, 0.1)

BB_WINDOW = Param(20, 5, 200, 1)
BB_DEV = Param(2.0, 0.5, 5.0, 0.1)
KC_WINDOW = Param(20, 5, 200, 1)
KC_MULTIPLIER = Param(1.5, 0.5, 5.0, 0.1)
OBV_WINDOW = Param(20, 2, 200, 1)
SQUEEZE_ATR_MULT = Param(2.5, 0.5, 10.0, 0.1)

# Zone signals (`zone_signals`): the windows and the tail of the Top 10 in `reports/zones_study_project.html`, as
# measured. Changing them asks a question the studies did not price.
ZONE_TAIL = Param(1.0, 0.1, 10.0, 0.1)  # percent of the 2017-2020 history in the tail
ZONE_BB_WINDOW = Param(6, 2, 200, 1)
ZONE_HIGH_WINDOW = Param(6, 2, 200, 1)
ZONE_KAMA_FAST = Param(6, 2, 200, 1)
ZONE_KAMA_SLOW = Param(12, 2, 200, 1)
ZONE_RETURN_WINDOW = Param(6, 2, 200, 1)
ZONE_SLOPE_WINDOW = Param(12, 2, 200, 1)
ZONE_VWAP_WINDOW = Param(12, 2, 200, 1)

STOCHRSI_WINDOW = Param(14, 2, 100, 1)
STOCHRSI_SMOOTH = Param(3, 1, 20, 1)
STOCH_OVERSOLD = Param(0.2, 0.0, 1.0, 0.05)
STOCH_OVERBOUGHT = Param(0.8, 0.0, 1.0, 0.05)
PULLBACK_ATR_MULT = Param(2.0, 0.5, 10.0, 0.1)

# Confluenza. I parametri dei sei votanti **non** sono qui di proposito: sono congelati ai valori
# misurati (`tuned_defaults`) e ritararli dentro l'insieme porterebbe il conto dei parametri liberi
# da nove a oltre venticinque, dove niente e' piu' distinguibile dalla fortuna.
CONF_THETA_BASE = Param(0.35, 0.0, 1.0, 0.05)
CONF_THETA_MACRO = Param(0.15, 0.0, 0.5, 0.05)
CONF_ISTERESI = Param(0.10, 0.0, 0.5, 0.01)
# Il pavimento e il soffitto dell'isteresi. La banda da sola sbagliava in tutte e due le direzioni:
# si apriva e si chiudeva in due barre, e il punteggio che decade piano teneva aperto per ore oltre
# il primo segnale di uscita. Nessuno dei due limite tocca lo stop o il cancello, che sono regole
# di rischio e non di opinione.
CONF_BARRE_MINIME = Param(4, 0, 100, 1)
CONF_PAZIENZA = Param(24, 1, 500, 1)
CONF_EMIVITA = Param(6.0, 0.5, 50.0, 0.5)
CONF_W_MAX = Param(0.30, 0.15, 1.0, 0.05)
CONF_K_FAMIGLIE = Param(2, 1, 6, 1)
CONF_INNESCO = Param(0, 0, 50, 1)
CONF_ATR_WINDOW = Param(14, 2, 100, 1)
# Il minimo e' 0 e non 0,5: lo zero e' il valore con cui lo stop **si spegne** nella modalita' a
# inversione, dove ribalta invece di chiudere. Con il minimo a 0,5 la pagina diceva di metterlo a
# zero per spegnerlo e il campo non lo accettava -- un'istruzione che non si poteva eseguire.
CONF_ATR_MULT = Param(3.0, 0.0, 10.0, 0.1)
CONF_REGIME_EMA = Param(50, 5, 300, 5)
CONF_STRUTTURA_EMA = Param(50, 5, 300, 5)

# I parametri dei sei votanti della confluenza. Sono qui, e non riusano i nomi delle strategie
# omonime del menu, per una ragione precisa: un votante gira sul **suo** piano -- struttura o
# conferma -- non sull'intervallo scelto nella pagina, quindi il suo valore misurato e' quello di
# un altro intervallo. Riusare i nomi darebbe alla confluenza i default sbagliati in silenzio.
#
# I valori scritti qui sono i default delle funzioni in `strategies_ls`. Quelli **misurati** li
# sovrascrive `panels.valori_misurati` con i `tuned_defaults` dell'intervallo del piano, dove una
# misura c'e'; dove non c'e', restano questi.
CONF_ICHIMOKU_FAST = Param(9, 2, 100, 1)
CONF_ICHIMOKU_SLOW = Param(26, 2, 200, 1)
CONF_ICHIMOKU_SPAN = Param(52, 2, 400, 1)
CONF_ICHIMOKU_CLOUD = Param(1, 0, 1, 1)

CONF_DONCHIAN_CHANNEL = Param(20, 5, 300, 1)
CONF_DONCHIAN_ADX_WINDOW = Param(14, 2, 100, 1)
CONF_DONCHIAN_ADX_MIN = Param(20.0, 0.0, 100.0, 1.0)
CONF_DONCHIAN_ATR_WINDOW = Param(14, 2, 100, 1)
CONF_DONCHIAN_ATR_MULT = Param(3.0, 0.5, 12.0, 0.1)
CONF_DONCHIAN_REGIME_EMA = Param(200, 0, 500, 10)

CONF_FLOW_WINDOW = Param(20, 2, 200, 1)
CONF_FLOW_MFI_ALTO = Param(80.0, 50.0, 100.0, 1.0)
CONF_FLOW_MFI_BASSO = Param(20.0, 0.0, 50.0, 1.0)

CONF_SQUEEZE_BB_WINDOW = Param(20, 5, 200, 1)
CONF_SQUEEZE_BB_DEV = Param(2.0, 0.5, 5.0, 0.1)
CONF_SQUEEZE_KC_WINDOW = Param(20, 5, 200, 1)
CONF_SQUEEZE_KC_MULT = Param(1.5, 0.5, 5.0, 0.1)
CONF_SQUEEZE_ATR_WINDOW = Param(14, 2, 100, 1)
CONF_SQUEEZE_ATR_MULT = Param(2.5, 0.5, 12.0, 0.1)
CONF_SQUEEZE_VOLUME = Param(1, 0, 1, 1)
CONF_SQUEEZE_OBV_WINDOW = Param(20, 2, 200, 1)

CONF_PULLBACK_REGIME_EMA = Param(200, 0, 500, 10)
CONF_PULLBACK_STOCH_WINDOW = Param(14, 2, 100, 1)
CONF_PULLBACK_STOCH_SMOOTH = Param(3, 1, 30, 1)
CONF_PULLBACK_OVERSOLD = Param(0.2, 0.0, 0.5, 0.05)
CONF_PULLBACK_OVERBOUGHT = Param(0.8, 0.5, 1.0, 0.05)
CONF_PULLBACK_ATR_MULT = Param(2.0, 0.5, 12.0, 0.1)

CONF_REVERSION_KAMA = Param(10, 2, 100, 1)
CONF_REVERSION_BAND_MULT = Param(2.5, 0.5, 8.0, 0.1)
CONF_REVERSION_ADX_MAX = Param(20.0, 0.0, 100.0, 1.0)
CONF_REVERSION_STOP_MULT = Param(2.0, 0.5, 12.0, 0.1)

# Le bande ATR, senza il cancello di range che tiene zitto `reversione`. Registrate due volte su
# due piani con moltiplicatori diversi: la stessa domanda posta a due scale, che e' il motivo per
# cui la famiglia esiste come concetto separato dal votante.
CONF_BANDE_KAMA = Param(10, 2, 100, 1)
CONF_BANDE_BAND_MULT = Param(2.5, 0.5, 8.0, 0.1)
CONF_BANDE_STOP_MULT = Param(3.0, 0.5, 12.0, 0.1)
CONF_BANDE_KAMA_VELOCE = Param(6, 2, 100, 1)
CONF_BANDE_BAND_MULT_VELOCE = Param(1.8, 0.5, 8.0, 0.1)
CONF_BANDE_STOP_MULT_VELOCE = Param(2.5, 0.5, 12.0, 0.1)

# Le zone di trend: la macrostruttura come stato. Anche queste due volte, sul piano di regime e su
# quello di struttura, perche' «sopra o sotto» a un giorno e a quattro ore non sono la stessa cosa.
CONF_ZONE_FAST = Param(20, 2, 200, 1)
CONF_ZONE_SLOW = Param(100, 5, 400, 1)
CONF_ZONE_FAST_STRUTTURA = Param(12, 2, 200, 1)
CONF_ZONE_SLOW_STRUTTURA = Param(50, 5, 400, 1)

# Le due soglie del votante a modello, sulla stessa scala della previsione ([-1, 1] in valore
# assoluto). Sono i valori scelti sulla validazione in `ml/signals.SWING_ENTRA/SWING_ESCI`; qui
# sono manopole perche' §5.2 misura che la coppia buona cambia da una finestra all'altra, e
# tenerla nascosta in una costante farebbe credere che ne esista una giusta.
CONF_MODELLO_ENTRA = Param(0.35, 0.0, 1.0, 0.05)
CONF_MODELLO_ESCI = Param(0.25, 0.0, 1.0, 0.05)

ICHIMOKU_FAST = Param(9, 2, 100, 1)
ICHIMOKU_SLOW = Param(26, 2, 200, 1)
ICHIMOKU_SPAN = Param(52, 2, 400, 1)

REVERSION_KAMA_WINDOW = Param(10, 2, 200, 1)
REVERSION_BAND_MULT = Param(2.5, 0.5, 10.0, 0.1)
REVERSION_STOP_MULT = Param(2.0, 0.5, 10.0, 0.1)
# Il filtro di regime qui e' spento di default, come nella misura: la strategia lavora dentro un
# intervallo, e limitarla a un lato della media lunga le toglie meta' delle occasioni.
REVERSION_REGIME_EMA = Param(0, 0, 500, 10)

# «Open/Close EMA»: up to three lengths of the mean candle body, 0 switches one off, and how many
# must point up to enter and how few to exit. One length with 1/0 is the original rule.
OC_EMA_1 = Param(10, 0, 1000, 1)
OC_EMA_2 = Param(0, 0, 1000, 1)
OC_EMA_3 = Param(0, 0, 1000, 1)
OC_VOTES_IN = Param(1, 1, 3, 1)
OC_VOTES_OUT = Param(0, 0, 2, 1)

# Il PSAR non ha widget: questi erano i valori con cui la pagina lo calcolava, e restano tali.
# I default di `add_technical_indicator` sono diversi (0,02), quindi vanno passati per esteso.
PSAR_STEP = 0.01
PSAR_MAX_STEP = 0.4

# The swing structure strategy: the level of the hierarchy it trades, and its three switches. Level 4
# with both filters and both sides is the one cell that held on 2018-2022 and 2023-2026 (`swing_structure`).
SWING_LEVEL = Param(4, 1, 4, 1)
SWING_CHOCH = True
SWING_ALIGNED = True
SWING_SHORT = True

# Interruttori delle strategie nuove.
CONF_IN_FORMAZIONE = True

# La macchina di esecuzione (`confluence.MODALITA`). «cancello» e' quella misurata su quindici asset
# e sette anni e resta il default; «inversione» sta sempre a mercato e ribalta sugli attraversamenti
# di soglia. Sono due strategie, non due tarature -- si veda `.claude/docs/strategia-confluenza.md`.
CONF_MODALITA = "cancello"
# Il verso corto. In «inversione» e' obbligatorio, perche' una macchina sempre a mercato senza gamba
# corta sarebbe sempre lunga: la pagina lo accende da se' e non lo chiede.
CONF_ALLOW_SHORT = False
CONFIRM_VOLUME = True
REQUIRE_CLOUD = True
# «ATR Bands» execution (`strategies.atr_buy_sell_simulation`): at the close of the bar that reached the
# band, at the band recomputed live inside the bar, or at the previous bar's band as a resting limit.
# The default is the resting limit (user, 2026-12-04): it is the order a bot can actually place, it
# pays the maker fee, and it is the execution the batch backtest and the exit bench measure. The
# three are indistinguishable in the measurements (`.claude/docs/atr-bands-results.md` §2).
ATR_BANDS_STRATEGY = "ATR Bands"
ATR_BANDS_EXECUTIONS = {
    "chiusura": "Close of the signal bar",
    "banda": "Live band, recomputed inside the bar",
    "precedente": "Previous bar's band, resting limit",
}
ATR_BANDS_EXECUTION = "precedente"
# «ATR Bands» defensive stop (`strategies._StopDifensivo`), on by default (user, 2026-12-04): a close
# under KAMA − 6·ATR sells at the next open and disarms entries until a high reaches KAMA. Measured on
# BTC 2021-2023 with G: +57.0% → +68.3%, drawdown 37.8% → 25.3% (`.claude/docs/atr-ride-exit.md` §2 E).
# The fixed % under the entry is the alternative; none of 3-6% beat the ATR one, and 5% is the best.
ATR_BANDS_STOPS = {
    "nessuno": "Off",
    "atr": "Close under KAMA − k·ATR",
    "percentuale": "Close p% under the entry",
}
ATR_BANDS_STOP = "atr"
ATR_STOP_MULTIPLIER = Param(6.0, 1.0, 50.0, 0.5)
ATR_STOP_PERCENT = Param(5.0, 0.5, 50.0, 0.5)
# «ATR Bands» filters on BTC's daily bar, **on by default since 2026-12-06** (user): the strategy on the
# page is ATR + G + Turtle with the defensive stop; the switches turn either off to compare
# (`.claude/docs/atr-trend-capture.md`). G admits entries only while BTC closes above its 100-day mean;
# the Turtle hold suspends the upper-band sale while BTC's daily close is in a Turtle trend (on at the
# 20-day high, off at the 10-day low). On BTC 15m since 2017, 3-month batches, with the stop: ATR
# +59.5% DD 75.7%, + G +354% DD 57.1%, + Turtle +1,164% DD 71.7%, + both +2,892% DD 53.0%. A candidate:
# chosen on the same store. The daily candles of `ATR_FILTER_REFERENCE` are fetched only when one is on.
ATR_BANDS_G = True
ATR_BANDS_TURTLE = True
# «ATR Bands»' tested baseline: KAMA 24 h and ATR 8 h at 15m, frozen by the user on 2026-12-03 and the one
# every «ATR Bands» measurement since ran on (`.claude/docs/atr-bands-exits.md` §1). The page starts from
# it at 15m instead of `tuned_defaults` (user, 2026-12-07), and the batch backtest's defaults read it, so
# page and backtest cannot drift apart. No other interval was measured with it: they keep the tuned values.
ATR_BANDS_BASE = {"15m": {"EMA_SHORT": 96, "KAMA_POW1": 2, "KAMA_POW2": 30, "ATR_WINDOW": 32, "ATR_MULTIPLIER": 3.0}}
ATR_FILTER_REFERENCE = "BTCUSDT"
ATR_FILTER_WARMUP_DAYS = 150  # daily history before the first candle: G's 100-day mean, with margin

# --- Le due viste della pagina -------------------------------------------------------------------
# La seconda e' la rotazione oraria (`rotation_view`, `hourly_rotation`): i suoi valori iniziali
# stanno in `hourly_rotation.Parametri`, l'unico posto in cui sono scritti. Fino al 2026-12-02 qui
# c'erano quelli della rotazione settimanale, che la pagina non mostra piu'.
ROTATION_MODES = ["Single asset", "Hourly rotation"]

# Percorso del CSV storico, specifico della macchina: si passa da variabile d'ambiente.
CSV_FILE = os.environ.get("MARKET_DATA_CSV", "")
SHOW_GRAPHS = True
