"""Le strategie: da una tabella di candele con indicatori a due liste di segnali.

Estratte da `simulator.py` senza modifiche. Ognuna restituisce `(buy_signals, sell_signals)`,
liste di `(timestamp, prezzo)` che `pnl.py` trasforma in operazioni.

`buy_sell_limits_simulation` legge `MACD`, che resta commentata in `add_technical_indicator`, e
quindi solleva `KeyError` appena chiamata. Nessuna voce del menu la raggiunge: il dispatch di
`trading_analysis` la lega alla stringa "Buy/Sell Limits", che non e' in `config.STRATEGIES`.
Lo stesso vale per `close_rsi_buy_sell_limits_simulation`: la misura su nove anni la da' in
perdita totale in tutte le 25 configurazioni provate, quindi la voce non e' stata aggiunta."""

import numpy as np
import pandas as pd
import streamlit as st
from ta.trend import PSARIndicator

from cryptofarm.ml.signals import (
    barrier_signals,
    entry_signals,
    meta_signals,
    rl_signals,
    swing_signals,
)
from cryptofarm.ml.trainer import active_model_name, meta_parameters, stored_decision_threshold
from cryptofarm.trading.indicators import latest_bands


# Come sopra: la cardinalita' la decidono i widget, quindi il numero di voci va limitato.
@st.cache_data(max_entries=32)
def simulate_candles(
    raw_df,
    atr_window: int = 6,
    atr_multiplier: float = 2,
    step: float = 0.01,
    max_step: float = 0.4,
    stop_loss_percent: float = 99.0,
):
    """
    raw_df: DataFrame con colonne ['Open', 'High', 'Low', 'Close', 'Volume']
    Altre parametri: come nel tuo add_technical_indicator.
    stop_loss: % di stop loss
    strategia: stringa per la strategia
    """

    df = raw_df.copy()

    # Letture per riga: `df["Open"].iloc[i]` passa dal motore di indicizzazione di pandas a ogni
    # accesso. Le colonne servono per intero, quindi si estraggono una volta.
    opens, highs, lows, closes = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    # Il PSAR governa la condizione di stop-loss piu' sotto. Si calcola una volta sulle candele
    # reali: e' un indicatore ricorsivo, e ricalcolarlo sui prezzi simulati dentro la candela
    # darebbe un valore che nel mercato vero non esiste. `step` e `max_step`, dichiarati nella
    # firma e fin qui inutilizzati, sono i suoi parametri.
    psar = (
        PSARIndicator(high=df["High"], low=df["Low"], close=df["Close"], step=step, max_step=max_step).psar().to_numpy()
    )
    needed_bars = atr_window + 12

    # Inizializza strutture per salvare i segnali
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1  # inizialmente
    # variabili per lo Stop Loss
    stop_loss_price = None
    got_stop_loss = False
    stop_loss_decimal = stop_loss_percent / 100

    # Per evitare di ricalcolare da zero,
    # puoi calcolare UNA SOLA volta gli indicatori "storici" fino alla prima candela.
    # Tuttavia, nella logica semplificata, rifaremo "add_technical_indicator" in ogni step.

    # Loop sulle candele
    for i in range(len(df)):

        o = opens[i]
        h = highs[i]
        low = lows[i]
        c = closes[i]

        n_steps = 10
        is_green = c >= o

        # Verifichiamo se è candela verde o rossa
        # (puoi anche decidere con un'altra logica, es: "Close >= Open => verde" di default)
        # Definiamo i 3 segmenti e costruiamo i 30 step di prezzo
        # Candela verde: open -> low (10 step), low -> high (10 step), high -> close (10 step)
        # Candela rossa: open -> high (10 step), high -> low (10 step), low -> close (10 step)
        # Per comodità, uso una piccola funzione di supporto per generare "n" step dal prezzo A al prezzo B
        def linspace_steps(a, b, n=n_steps):
            return np.linspace(a, b, n, endpoint=False)[1:]  # escludiamo la "prima" perché corrisponde a a

        prices_sequence = []
        if is_green:
            # Segmento 1: open -> low
            segment1 = linspace_steps(o, low, n=int(n_steps / 2))
            # Segmento 2: low -> high
            segment2 = linspace_steps(low, h, n=int(n_steps * 2))
            # Segmento 3: high -> close
            segment3 = linspace_steps(h, c, n=int(n_steps / 2))
        else:
            # Segmento 1: open -> high
            segment1 = linspace_steps(o, h, n=int(n_steps / 2))
            # Segmento 2: high -> low
            segment2 = linspace_steps(h, low, n=int(n_steps * 2))
            # Segmento 3: low -> close
            segment3 = linspace_steps(low, c, n=int(n_steps / 2))
        prices_sequence = list(segment1) + list(segment2) + list(segment3)

        # A questo punto abbiamo 3*9 = 27 prezzi intermedi,
        # se vogliamo esattamente 30 step (includendo anche l'ultimo?),
        # possiamo aggiungere l'ultimo prezzo "Close" come step finale,
        # così da totalizzare 28 (oppure gestire diversamente).
        # Per semplicità, qui aggiungo manualmente l'ultimo step = c
        # (ma dipende da come preferisci gestire i conti).
        prices_sequence.append(c)
        # Inizializza i valori "in costruzione" della candela:
        step_high = o
        step_low = o
        step_close = o

        # Le bande dipendono solo dalle ultime `needed_bars` barre che finiscono in `i`, e di quelle
        # solo da High/Low/Close. Prima ogni sotto-passo copiava tutto il DataFrame e ricostruiva
        # gli indicatori con `ta`: qui la finestra si ritaglia una volta per candela e i sotto-passi
        # ne riscrivono solo l'ultima barra, che sovrascrivono comunque per intero.
        start = max(0, i - needed_bars + 1)
        window_high = highs[start : i + 1].copy()
        window_low = lows[start : i + 1].copy()
        window_close = closes[start : i + 1].copy()

        # Ora eseguiamo la simulazione step-by-step
        for price in prices_sequence:
            # Aggiorniamo SOLO l'ultima candela con un "Close" fittizio = price
            # e lasciamo invariati Open, High, Low "finali" della candela,
            # in modo che eventuali indicatori che usano 'High', 'Low'
            # vedano la candela 'per intero'.

            # Aggiorna i valori di High e Low dinamicamente
            if price > step_high:
                step_high = price
            if price < step_low:
                step_low = price
            # Aggiorna la chiusura
            step_close = price

            # Sovrascrivi sulla candela i-esima i valori dinamici. L'apertura non entra nel
            # calcolo: ATR ed EMA guardano solo High, Low e Close.
            window_high[-1] = step_high
            window_low[-1] = step_low
            window_close[-1] = step_close

            upper_band, lower_band = latest_bands(window_high, window_low, window_close, atr_window, atr_multiplier)

            # Condizione di BUY
            if (
                not holding
                and last_signal_candle_index != i
                and lower_band is not None
                and step_close <= lower_band
                and not (got_stop_loss and psar[i] is not None and psar[i] > step_close)
            ):
                buy_signals.append((df.index[i], float(step_close)))
                holding = True
                last_signal_candle_index = i
                got_stop_loss = False
                stop_loss_price = float(step_close) * (1 - stop_loss_decimal)
            # Condizione di SELL
            if holding and last_signal_candle_index != i and upper_band is not None and step_close >= upper_band:
                sell_signals.append((df.index[i], float(step_close)))
                holding = False
                last_signal_candle_index = i
                stop_loss_price = None
                got_stop_loss = False
            # Condizione STOP LOSS
            if holding and stop_loss_price is not None and step_close < stop_loss_price and psar[i] > step_close:
                sell_signals.append((df.index[i], float(step_close)))
                holding = False
                last_signal_candle_index = i
                got_stop_loss = True
                stop_loss_price = None

    return buy_signals, sell_signals


def buy_sell_limits_simulation(df, macd_buy_limit, macd_sell_limit, rsi_buy_limit, rsi_sell_limit, num_cond):
    buy_signals = []
    sell_signals = []
    holding = False

    index = df.index
    closes = df["Close"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    lower_band = df["Lower_Band"].to_numpy()
    macd = df["MACD"].to_numpy()
    rsi = df["RSI"].to_numpy()
    upper_band = df["Upper_Band"].to_numpy()
    for i in range(1, len(df)):
        # CONDIZIONI DI BUY
        cond_buy_macd = 1 if macd[i] <= macd_buy_limit else 0
        # cond_buy_macd2 = 1 if df['MACD'].iloc[i] > df['MACD'].tail(
        #     10).min() else 0  # il MACD ha invertito direzione
        cond_buy_rsi = 1 if rsi[i] <= rsi_buy_limit else 0
        # cond_buy_vi = 1 if df['VI'].iloc[i] <= vi_buy_limit else 0
        # cond_buy_psarvp = 1 if df['PSARVP'].iloc[i] >= psarvp_buy_limit else 0
        # cond_buy_atr = 1 if df['Low'].iloc[i] <= df['Lower_Band'].iloc[i] else 0
        # cond_buy_srsi = 1 if df['StochRSI'].iloc[i] <= srsi_buy_limit else 0
        # cond_buy_tsi = 1 if df['TSI'].iloc[i] <= tsi_buy_limit else 0
        # cond_buy_roc = 1 if df['ROC'].iloc[i] <= roc_buy_limit else 0
        # cond_buy_pvo = 1 if df['PVO'].iloc[i] <= pvo_buy_limit else 0
        # cond_buy_mfi = 1 if df['MFI'].iloc[i] <= mfi_buy_limit else 0
        sum_buy = cond_buy_macd + cond_buy_rsi
        # + cond_buy_vi + cond_buy_psarvp + cond_buy_atr + cond_buy_srsi +
        # cond_buy_tsi + cond_buy_roc + cond_buy_pvo + cond_buy_mfi)
        if not holding and sum_buy >= num_cond:
            if lows[i] < lower_band[i]:
                buy_signals.append((index[i], float(lower_band[i])))
            else:
                buy_signals.append((index[i], float(closes[i])))
            holding = True
        # CONDIZIONI DI SELL
        cond_sell_macd = 1 if macd[i] >= macd_sell_limit else 0
        # cond_sell_macd2 = 1 if df['MACD'].iloc[i] < df['MACD'].tail(
        #    10).max() else 0  # il MACD ha invertito direzione
        cond_sell_rsi = 1 if rsi[i] >= rsi_sell_limit else 0
        # cond_sell_vi = 1 if df['VI'].iloc[i] >= vi_sell_limit else 0
        # cond_sell_psavp = 1 if df['PSARVP'].iloc[i] <= psarvp_sell_limit else 0
        # cond_sell_atr = 1 if df['High'].iloc[i] >= df['Upper_Band'].iloc[i] else 0
        # cond_sell_srsi = 1 if df['StochRSI'].iloc[i] >= srsi_sell_limit else 0
        # cond_sell_tsi = 1 if df['TSI'].iloc[i] >= tsi_sell_limit else 0
        # cond_sell_roc = 1 if df['ROC'].iloc[i] >= roc_sell_limit else 0
        # cond_sell_pvo = 1 if df['PVO'].iloc[i] >= pvo_sell_limit else 0
        # cond_sell_mfi = 1 if df['MFI'].iloc[i] >= mfi_sell_limit else 0
        sum_sell = cond_sell_macd + cond_sell_rsi
        # + cond_sell_vi + cond_sell_psavp + cond_sell_atr +
        # cond_sell_srsi + cond_sell_tsi + cond_sell_roc + cond_sell_pvo + cond_sell_mfi)
        if holding and sum_sell >= num_cond:
            if highs[i] > upper_band[i]:
                sell_signals.append((index[i], float(upper_band[i])))
            else:
                sell_signals.append((index[i], float(closes[i])))
            holding = False

    return buy_signals, sell_signals


def buy_sell_limits_close_simulation(
    df,
    rsi_buy_limit: int = 25,
    rsi_sell_limit: int = 75,
    macd_buy_limit: float = -2.5,
    macd_sell_limit: float = 2.5,
    num_cond: int = 1,
    stop_loss_percent: float = 99.0,
):
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1
    # Lo stop loss era dichiarato e mai applicato: le tre righe che lo usavano erano commentate,
    # quindi il widget "Stop Loss %" per questa strategia non faceva nulla. Ora vale come in
    # `close_atr_buy_sell_simulation`: prezzo di stop fissato all'ingresso, uscita alla prima
    # chiusura sotto. Il default 99% lo lascia di fatto disattivato, come prima.
    stop_loss_price = None
    stop_loss_decimal = stop_loss_percent / 100

    index = df.index
    closes = df["Close"].to_numpy()
    lower_band = df["Lower_Band"].to_numpy()
    rsi = df["RSI"].to_numpy()
    upper_band = df["Upper_Band"].to_numpy()
    for i in range(1, len(df)):
        # CONDIZIONI DI BUY
        cond_buy_atr = 1 if closes[i] <= lower_band[i] else 0
        cond_buy_rsi = 1 if rsi[i] <= rsi_buy_limit else 0
        sum_buy = cond_buy_rsi + cond_buy_atr
        if not holding and last_signal_candle_index != i and sum_buy >= num_cond:
            buy_signals.append((index[i], float(closes[i])))
            holding = True
            last_signal_candle_index = i
            stop_loss_price = float(closes[i]) * (1 - stop_loss_decimal)
        # CONDIZIONI DI SELL
        cond_sell_rsi = 1 if rsi[i] >= rsi_sell_limit else 0
        cond_sell_atr = 1 if closes[i] >= upper_band[i] else 0
        sum_sell = cond_sell_rsi + cond_sell_atr
        if holding and last_signal_candle_index != i and sum_sell >= num_cond:
            sell_signals.append((index[i], float(closes[i])))
            holding = False
            last_signal_candle_index = i
            stop_loss_price = None
        # CONDIZIONE DI STOP LOSS
        if holding and stop_loss_price is not None and last_signal_candle_index != i and closes[i] < stop_loss_price:
            sell_signals.append((index[i], float(closes[i])))
            holding = False
            last_signal_candle_index = i
            stop_loss_price = None

    return buy_signals, sell_signals


def close_rsi_buy_sell_limits_simulation(df):
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1

    index = df.index
    closes = df["Close"].to_numpy()
    rsi = df["RSI"].to_numpy()
    rsi2 = df["RSI2"].to_numpy()
    for i in range(1, len(df)):
        # CONDIZIONI DI BUY
        # if (not holding and last_signal_candle_index != i and
        #         df['RSI'].iloc[i - 1] > df['RSI2'].iloc[i - 1] and
        #         df['RSI'].iloc[i] < df['RSI2'].iloc[i]):
        if not holding and last_signal_candle_index != i and rsi[i - 1] < rsi2[i - 1] and rsi[i] > rsi2[i]:
            buy_signals.append((index[i], float(closes[i])))
            holding = True
            last_signal_candle_index = i
        # CONDIZIONI DI SELL
        # if (holding and last_signal_candle_index != i and
        #         df['RSI'].iloc[i - 1] < df['RSI2'].iloc[i - 1] and
        #         df['RSI'].iloc[i] > df['RSI2'].iloc[i]):
        if holding and last_signal_candle_index != i and rsi[i - 1] > rsi2[i - 1] and rsi[i] < rsi2[i]:
            sell_signals.append((index[i], float(closes[i])))
            holding = False
            last_signal_candle_index = i

    return buy_signals, sell_signals


ATR_BANDS_EXECUTIONS = ("chiusura", "banda", "precedente")
# The defensive stop of «ATR Bands» (`.claude/docs/atr-ride-exit.md` §2 D-E): `None` is off.
ATR_BANDS_STOPS = ("atr", "percentuale")


class _StopDifensivo:
    """The defensive stop of «ATR Bands» and its disarm, read on closed bars only.

    - `"atr"`: a close under `KAMA − k·ATR` of the same bar. It sells an open trade and disarms
      whether or not a trade is open: a close that deep is a crash, and the base entry at the lower
      band is exactly the falling knife;
    - `"percentuale"`: a close under the entry price − p%. It exists only inside a trade.

    In both modes the stop is decided at the close and **filled at the next bar's open**, a market
    order (taker), so entry and exit never share a bar. After it no entry is taken until a bar's high
    reaches the last closed bar's KAMA: that re-arms entries from the following bar. The disarm is
    what carries the result. The same exit without it buys back at the next lower-band touch and is
    stopped again, worse than no stop at all (§2 D).
    """

    def __init__(self, df, modo: str, moltiplicatore: float = 6.0, percentuale: float = 4.0):
        if modo not in ATR_BANDS_STOPS:
            raise ValueError(f"stop must be None or one of {ATR_BANDS_STOPS}, not {modo!r}")
        self.modo = modo
        self.massimi = df["High"].to_numpy(dtype=float)
        self.chiusure = df["Close"].to_numpy(dtype=float)
        self.kama = df["KAMA"].to_numpy(dtype=float)
        atr = df["ATR"].to_numpy(dtype=float)
        # `ta` leaves the ATR at zero before its seed: there the level would be KAMA itself, and any
        # close under KAMA would read as a crash and disarm entries.
        self.livello_atr = np.where(atr > 0, self.kama - float(moltiplicatore) * atr, np.nan)
        self.fattore = 1 - float(percentuale) / 100
        self.armato = True

    def fine_barra(self, i: int, in_posizione: bool, prezzo_entrata: float) -> bool:
        """At the close of bar `i`: re-arm on a touch of KAMA[i−1], then test the stop. True when an
        open trade must be sold at the next bar's open."""
        if not self.armato and i > 0 and self.massimi[i] >= self.kama[i - 1]:
            self.armato = True
        if self.modo == "atr":
            scatta = bool(self.chiusure[i] < self.livello_atr[i])
        else:
            scatta = in_posizione and bool(self.chiusure[i] < prezzo_entrata * self.fattore)
        if scatta:
            self.armato = False
        return scatta and in_posizione


class _LiveBands:
    """The ATR bands on KAMA as they read *inside* bar `i`, with a hypothetical price as the close.

    `Upper_Band[i]`/`Lower_Band[i]` are computed with the bar's close. While the bar is forming
    the band moves with the price: a lower price lowers KAMA and, once it is a new low, raises the
    ATR. This rebuilds the two recursions one step at a time from the closed values of bar `i-1`,
    exactly as `ta` 0.11 does (`KAMAIndicator._run`, Wilder's `AverageTrueRange._run`), so that
    the band at a price `p` is the one a live bot would read with the last trade at `p`.

    Evaluated at the bar's real close, high and low it returns the frame's own bands; the
    constructor checks that, so parameters that do not match the frame raise instead of
    producing a different strategy in silence.
    """

    def __init__(self, df, kama_window: int, kama_pow1: int, kama_pow2: int, atr_window: int, atr_multiplier: float):
        self.opens, self.highs, self.lows, self.closes = (
            df[c].to_numpy(dtype=float) for c in ("Open", "High", "Low", "Close")
        )
        self.kama = df["KAMA"].to_numpy(dtype=float)
        self.atr = df["ATR"].to_numpy(dtype=float)
        self.n, self.w, self.k = int(kama_window), int(atr_window), float(atr_multiplier)
        self.fast, self.slow = 2.0 / (kama_pow1 + 1), 2.0 / (kama_pow2 + 1.0)
        # Sum of the n-1 absolute close changes *before* bar i: |C_j - C_{j-1}| for j = i-n+1 .. i-1.
        # The n-th term of `ta`'s denominator is the one that involves the hypothetical price.
        cumulative = np.cumsum(np.abs(np.diff(self.closes, prepend=self.closes[:1])))
        self.previous_changes = np.full(len(self.closes), np.nan)
        rows = np.arange(self.n, len(self.closes))
        self.previous_changes[rows] = cumulative[rows - 1] - cumulative[rows - self.n]
        # From here every term is genuine: `ta`'s `np.roll` wraps around before `n`, and the ATR is
        # zero before its seed and the bands are blanked before `atr_window`.
        self.first = max(self.n, self.w)
        self._check(df)

    def bands(self, i: int, price: float, high: float, low: float) -> tuple[float, float]:
        """(upper, lower) at bar `i` if the last trade were `price`, with `high`/`low` so far."""
        c = self.closes
        change = abs(price - c[i - self.n])
        volatility = self.previous_changes[i] + abs(price - c[i - 1])
        efficiency = change / volatility if volatility != 0 else 0.0
        smoothing = (efficiency * (self.fast - self.slow) + self.slow) ** 2
        kama = self.kama[i - 1] + smoothing * (price - self.kama[i - 1])
        true_range = max(high, price, c[i - 1]) - min(low, price, c[i - 1])
        atr = (self.atr[i - 1] * (self.w - 1) + true_range) / self.w
        return kama + self.k * atr, kama - self.k * atr

    def _check(self, df) -> None:
        rows = np.arange(self.first, len(self.closes))
        rows = rows[np.isfinite(df["Lower_Band"].to_numpy(dtype=float)[rows])][-50:]
        for i in rows:
            upper, lower = self.bands(i, self.closes[i], self.highs[i], self.lows[i])
            if not np.allclose(
                [upper, lower], [df["Upper_Band"].iloc[i], df["Lower_Band"].iloc[i]], rtol=1e-7, atol=1e-9
            ):
                raise ValueError(
                    "the live bands do not match the frame: the strategy was given parameters "
                    "different from the ones the indicators were computed with"
                )

    # The order of the extremes inside a bar is unknown. The convention is the one `simulate_candles`
    # already uses: a green bar goes open -> low -> high -> close, a red one open -> high -> low -> close.

    def buy_price(self, i: int) -> float | None:
        """Where a falling price first meets the lower band that moves with it, or None."""
        o, h, low = self.opens[i], self.highs[i], self.lows[i]
        if o <= self.bands(i, o, o, o)[1]:
            return o  # the bar opens already at or below the band: filled at the open
        start, high_so_far = (o, o) if self.closes[i] >= o else (h, h)
        return self._first_crossing(lambda p: p - self.bands(i, p, high_so_far, min(o, p))[1], start, low)

    def sell_price(self, i: int) -> float | None:
        """Where a rising price first meets the upper band that moves with it, or None."""
        o, h, low = self.opens[i], self.highs[i], self.lows[i]
        if o >= self.bands(i, o, o, o)[0]:
            return o
        start, low_so_far = (low, low) if self.closes[i] >= o else (o, o)
        return self._first_crossing(lambda p: self.bands(i, p, max(o, p), low_so_far)[0] - p, start, h)

    @staticmethod
    def _first_crossing(gap, start: float, end: float, steps: int = 16, iterations: int = 40) -> float | None:
        """First price from `start` towards `end` where `gap` drops to zero or below.

        `gap > 0` means the price has not reached the band yet. If it is still positive at the
        bar's extreme there is no fill — a band that only touches the path between two grid
        points and moves away again is not looked for. Otherwise a grid finds the first
        crossing and a bisection pins it, returning the side where the band is reached.
        """
        if gap(end) > 0:
            return None
        if gap(start) <= 0:
            return float(start)
        previous = start
        for price in np.linspace(start, end, steps + 1)[1:]:
            if gap(price) <= 0:
                outside, inside = previous, price
                for _ in range(iterations):
                    middle = (outside + inside) / 2
                    if gap(middle) <= 0:
                        inside = middle
                    else:
                        outside = middle
                return float(inside)
            previous = price
        return None


def atr_buy_sell_simulation(
    df,
    esecuzione: str = "precedente",
    kama_window: int = 10,
    kama_pow1: int = 2,
    kama_pow2: int = 30,
    atr_window: int = 6,
    atr_multiplier: float = 1.6,
    stop: str | None = None,
    stop_atr: float = 6.0,
    stop_percent: float = 4.0,
    ingresso: np.ndarray | None = None,
    tieni: np.ndarray | None = None,
):
    """«ATR Bands»: buy at the lower band `KAMA - k*ATR`, sell at the upper band `KAMA + k*ATR`.

    The bands are computed with the bar's close, so a fill *at the band* inside the bar used a
    level that did not exist yet when the price was there. Until 2026-12-03 the trades were
    recorded exactly like that, at `Lower_Band[i]`/`Upper_Band[i]`. Three executions replace it:

    - `"chiusura"`: the decision is taken on the closed bar — its low reached the lower
      band, or its high the upper one — and the trade is filled at that bar's **close**. Fully
      causal: everything it reads exists when it acts;
    - `"banda"`: a live order that follows the band. Inside the bar the band is recomputed with
      the running price as the close (`_LiveBands`), and the fill is the first price at which the
      price meets *that* band. It needs the indicator parameters, which must be the ones the
      frame was built with: a mismatch raises;
    - `"precedente"`: a limit order resting at the bands of the **previous** closed bar, which are
      known in full when bar `i` opens. Filled if the bar's low (high) reaches it, at that level, or
      at the open when the bar gaps through it. What the chart shows is exactly what a bot would
      have placed; the cost is a band one bar old.
      **The default since 2026-12-04** (user's decision): it is the order a bot can place and the
      execution the batch backtest (`batch_backtest.py`) measures. Until then the default was
      `"chiusura"`; the golden master and `scripts/strategy_sweep.py` name it explicitly.

    `stop` is the defensive stop with its disarm (`_StopDifensivo`): `"atr"` (a close under
    `KAMA − stop_atr·ATR`), `"percentuale"` (a close under the entry − `stop_percent`%) or `None`.
    Off here, so library callers and the golden master keep the plain rule; the page turns it on
    by default (`config.ATR_BANDS_STOP`, user, 2026-12-04). A plain stop without the disarm was
    measured worse than none (`.claude/docs/backtest-strategie.md` §4, and `atr-ride-exit.md`
    §2 D). Entry and exit never fall on the same bar: a stop decided at a close fills at the next
    open, and its sell signal carries the reason as a third element.

    Two filters, one boolean per bar each, computed by the caller on the daily bar
    (`exit_conditions.gate_orso`, `exit_conditions.bandiera_turtle`):

    - `ingresso` is the bear-market gate **G**: where it is False no new trade is opened. It does not
      touch exits: a trade already open runs on;
    - `tieni` is the **Turtle** trend flag: where it is True the upper band does not sell, so the trade
      rides the trend until the defensive stop or the first band touch after the flag turns off. It
      does not touch entries or the stop (`.claude/docs/atr-trend-capture.md`).

    `None` for either is the plain rule.
    """
    if esecuzione not in ATR_BANDS_EXECUTIONS:
        raise ValueError(f"esecuzione must be one of {ATR_BANDS_EXECUTIONS}, not {esecuzione!r}")
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1
    index = df.index
    guardia = None if stop is None else _StopDifensivo(df, stop, stop_atr, stop_percent)
    opens_all = df["Open"].to_numpy(dtype=float)
    pendente = False
    motivo = (
        ""
        if stop is None
        else (
            f"Defensive stop: close under KAMA − {stop_atr:g}·ATR"
            if stop == "atr"
            else f"Defensive stop: close {stop_percent:g}% under the entry"
        )
    )

    def _stop_in_apertura(i: int) -> bool:
        """Fills a stop decided at the previous close, at this bar's open."""
        nonlocal holding, last_signal_candle_index, pendente
        if not pendente:
            return False
        sell_signals.append((index[i], float(opens_all[i]), motivo))
        holding, pendente, last_signal_candle_index = False, False, i
        return True

    ammesso = None if ingresso is None else np.asarray(ingresso, dtype=bool)
    tenuto = None if tieni is None else np.asarray(tieni, dtype=bool)

    def _armato(i: int) -> bool:
        """Armed by the stop and admitted by G: the two conditions an entry needs beyond the band."""
        return (guardia is None or guardia.armato) and (ammesso is None or bool(ammesso[i]))

    def _vende(i: int) -> bool:
        return tenuto is None or not tenuto[i]

    def _fine_barra(i: int) -> None:
        nonlocal pendente
        if guardia is not None:
            pendente = guardia.fine_barra(i, holding, buy_signals[-1][1] if holding else 0.0)

    if esecuzione == "chiusura":
        closes = df["Close"].to_numpy()
        highs = df["High"].to_numpy()
        lows = df["Low"].to_numpy()
        lower_band = df["Lower_Band"].to_numpy(dtype=float)
        upper_band = df["Upper_Band"].to_numpy(dtype=float)
        for i in range(1, len(df)):
            _stop_in_apertura(i)
            if not holding and last_signal_candle_index != i and _armato(i) and lows[i] <= lower_band[i]:
                buy_signals.append((index[i], float(closes[i])))
                holding = True
                last_signal_candle_index = i
            if holding and last_signal_candle_index != i and _vende(i) and highs[i] >= upper_band[i]:
                sell_signals.append((index[i], float(closes[i])))
                holding = False
                last_signal_candle_index = i
            _fine_barra(i)
        return buy_signals, sell_signals

    if esecuzione == "precedente":
        opens = df["Open"].to_numpy(dtype=float)
        highs = df["High"].to_numpy(dtype=float)
        lows = df["Low"].to_numpy(dtype=float)
        lower_band = df["Lower_Band"].to_numpy(dtype=float)
        upper_band = df["Upper_Band"].to_numpy(dtype=float)
        for i in range(1, len(df)):
            _stop_in_apertura(i)
            lower, upper = lower_band[i - 1], upper_band[i - 1]
            if not holding and last_signal_candle_index != i and _armato(i) and lows[i] <= lower:
                buy_signals.append((index[i], float(min(opens[i], lower))))
                holding = True
                last_signal_candle_index = i
            if holding and last_signal_candle_index != i and _vende(i) and highs[i] >= upper:
                sell_signals.append((index[i], float(max(opens[i], upper))))
                holding = False
                last_signal_candle_index = i
            _fine_barra(i)
        return buy_signals, sell_signals

    live = _LiveBands(df, kama_window, kama_pow1, kama_pow2, atr_window, atr_multiplier)
    for i in range(1, live.first):  # no entry before the live bands exist, but the stop's state runs
        _fine_barra(i)
    for i in range(live.first, len(df)):
        _stop_in_apertura(i)
        if not holding and last_signal_candle_index != i and _armato(i):
            price = live.buy_price(i)
            if price is not None:
                buy_signals.append((index[i], price))
                holding = True
                last_signal_candle_index = i
        if holding and last_signal_candle_index != i and _vende(i):
            price = live.sell_price(i)
            if price is not None:
                sell_signals.append((index[i], price))
                holding = False
                last_signal_candle_index = i
        _fine_barra(i)
    return buy_signals, sell_signals


def close_atr_buy_sell_simulation(df, stop_loss_percent):
    # Identificazione dei segnali di acquisto e vendita
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1
    stop_loss_price = None
    got_stop_loss = False
    stop_loss_decimal = stop_loss_percent / 100

    index = df.index
    closes = df["Close"].to_numpy()
    psar = df["PSAR"].to_numpy()
    lower_band = df["Lower_Band"].to_numpy()
    upper_band = df["Upper_Band"].to_numpy()
    for i in range(1, len(df)):
        if (
            not holding
            and last_signal_candle_index != i
            and closes[i] <= lower_band[i]
            and not (got_stop_loss and psar[i] > closes[i])
        ):
            buy_signals.append((index[i], float(closes[i])))
            holding = True
            last_signal_candle_index = i
            got_stop_loss = False
            stop_loss_price = float(closes[i]) * (1 - stop_loss_decimal)
        if holding and last_signal_candle_index != i and closes[i] >= upper_band[i]:
            sell_signals.append((index[i], float(closes[i])))
            holding = False
            last_signal_candle_index = i
            stop_loss_price = None
            got_stop_loss = False
        if holding and stop_loss_price is not None and closes[i] < stop_loss_price and psar[i] > closes[i]:
            # devo vendere per STOP LOSS
            sell_signals.append((index[i], float(closes[i])))
            holding = False
            last_signal_candle_index = i
            got_stop_loss = True
            stop_loss_price = None

    return buy_signals, sell_signals


def close_ema_crossover_simulation(df):
    buy_signals = []
    sell_signals = []
    holding = False
    first_break = False
    second_break = False
    index = df.index
    close = df["Close"].to_numpy()
    ema20, ema50, ema100 = (df[c].to_numpy() for c in ("EMA20", "EMA50", "EMA100"))
    for i in range(1, len(df)):
        ema50ema100up = ema20[i - 1] <= ema50[i - 1] and ema20[i] > ema50[i]
        ema50ema200up = ema20[i - 1] <= ema100[i - 1] and ema20[i] > ema100[i]
        ema100ema200up = ema50[i - 1] <= ema100[i - 1] and ema50[i] > ema100[i]

        ema50ema100down = ema20[i - 1] >= ema50[i - 1] and ema20[i] < ema50[i]
        ema50ema200down = ema20[i - 1] >= ema100[i - 1] and ema20[i] < ema100[i]
        ema100ema200down = ema50[i - 1] >= ema100[i - 1] and ema50[i] < ema100[i]

        if not holding:
            # non si verifica le sequenza esatta
            if first_break and (ema100ema200up or ema50ema100down or ema50ema200down or ema100ema200down):
                first_break = False
            if second_break and (ema50ema100up or ema50ema100down or ema50ema200down or ema100ema200down):
                second_break = False
            # controllo la sequenza esatta
            if ema50ema100up:
                first_break = True
            if first_break and ema50ema200up:
                second_break = True
            if second_break and ema100ema200up:
                first_break = False
                second_break = False
                buy_signals.append((index[i], float(close[i])))
                holding = True

        if holding:
            # non si verifica le sequenza esatta
            if first_break and (ema100ema200down or ema50ema100up or ema50ema200up or ema100ema200up):
                first_break = False
            if second_break and (ema50ema100down or ema50ema100up or ema50ema200up or ema100ema200up):
                second_break = False
            # controllo la sequenza esatta
            if ema50ema100down:
                first_break = True
            if first_break and ema50ema200down:
                second_break = True
            if second_break and ema100ema200down:
                first_break = False
                second_break = False
                sell_signals.append((index[i], float(close[i])))
                holding = False

    return buy_signals, sell_signals


def close_bullish_ema_simulation(df, rsi_buy_limit: int = 50, rsi_sell_limit: int = 70):
    buy_signals = []
    sell_signals = []
    holding = False
    n = 30
    # Le fette `[i - n : i]` restano tali e quali: per i primi `i` l'inizio e' negativo e taglia
    # dalla coda, e `.all()` su una fetta vuota vale True. numpy segue le stesse regole di pandas.
    index = df.index
    close, low = df["Close"].to_numpy(), df["Low"].to_numpy()
    ema20, ema50, ema100 = (df[c].to_numpy() for c in ("EMA20", "EMA50", "EMA100"))
    rsi = df["RSI"].to_numpy()
    for i in range(1, len(df)):
        cond_ema = ((ema20[i - n : i] > ema50[i - n : i]) & (ema50[i - n : i] > ema100[i - n : i])).all()
        if (
            not holding
            and cond_ema
            and (ema20[i] > ema50[i] > ema100[i])  # trend rialzista nel breve termine
            # and df['ADX'].iloc[i] > 30  # conferma della forza del trend
            # and df['EMA50'].iloc[i] < df['Upper_Band3'].iloc[i]  # il prezzo oscilla attorno alla media lunga
            and close[i] > ema100[i]  # il prezzo sta sopra alla media lunga
            and rsi_buy_limit <= rsi[i] < rsi_sell_limit  # RSI compreso in una fascia che conferma il trend
            # controlli sulle candele precedenti
            and ((low[i - 1] < ema50[i - 1] < close[i - 1]) or (low[i - 1] < ema100[i - 1] < close[i - 1]))
            and ((ema50[i - 2] < low[i - 2] < close[i - 2]) or (ema100[i - 2] < low[i - 2] < close[i - 2]))
        ):
            buy_signals.append((index[i], float(close[i])))
            holding = True
        if holding and rsi[i] > rsi_sell_limit:
            sell_signals.append((index[i], float(close[i])))
            holding = False

    return buy_signals, sell_signals


def tp_sl_simulation(df):
    # Identificazione dei segnali di acquisto e vendita
    buy_signals = []
    sell_signals = []
    holding = False
    last_signal_candle_index = -1
    take_profit_price = None
    stop_loss_price = None

    index = df.index
    closes = df["Close"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    lower_band = df["Lower_Band"].to_numpy()
    upper_band = df["Upper_Band"].to_numpy()
    for i in range(1, len(df)):
        if not holding and last_signal_candle_index != i and closes[i] >= upper_band[i]:
            buy_signals.append((index[i], float(closes[i])))
            holding = True
            last_signal_candle_index = i
            stop_loss_price = float(lower_band[i])
            take_profit_price = closes[i] + (closes[i] - stop_loss_price)
        if (
            holding
            and take_profit_price is not None
            and last_signal_candle_index != i
            and highs[i] >= take_profit_price
        ):
            # vengo per TAKE PROFIT
            sell_signals.append((index[i], take_profit_price))
            holding = False
            last_signal_candle_index = i
            stop_loss_price = None
            take_profit_price = None
        if holding and stop_loss_price is not None and last_signal_candle_index != i and lows[i] <= stop_loss_price:
            # devo vendere per STOP LOSS
            sell_signals.append((index[i], stop_loss_price))
            holding = False
            last_signal_candle_index = i
            stop_loss_price = None
            take_profit_price = None

    return buy_signals, sell_signals


def green_candles_simulation(df):
    buy_signals = []
    sell_signals = []
    holding = False

    index = df.index
    closes = df["Close"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    opens = df["Open"].to_numpy()
    for i in range(1, len(df)):
        if not holding and closes[i - 1] < opens[i - 1] and closes[i] > highs[i - 1]:
            buy_signals.append((index[i], float(closes[i])))
            holding = True
        if holding and closes[i - 1] > opens[i - 1] and closes[i] < lows[i - 1]:
            sell_signals.append((index[i], float(closes[i])))
            holding = False

    return buy_signals, sell_signals


def bullish_condition(df, i) -> bool:
    # cond_bullish = (df['EMA20'].iloc[i] > df['EMA2'].iloc[i] > df['EMA3'].iloc[i] and
    #                 df['RSI'].iloc[i] > df['RSI2'].iloc[i] > df['RSI3'].iloc[i] and
    #                 df['STOCH'].iloc[i] > df['STOCH_S'].iloc[i])

    # cond_bullish = df['Close'].iloc[i] >= df['Upper_Band'].iloc[i]
    cond_bullish = df["EMA20"].iloc[i] >= df["EMA100"].iloc[i]

    return cond_bullish


def bearish_condition(df, i) -> bool:
    # cond_bearish = (df['EMA20'].iloc[i] < df['EMA2'].iloc[i] < df['EMA3'].iloc[i] and
    #                 df['RSI'].iloc[i] < df['RSI2'].iloc[i] < df['RSI3'].iloc[i] and
    #                 df['STOCH'].iloc[i] < df['STOCH_S'].iloc[i])
    #
    # cond_bearish = df['Close'].iloc[i] <= df['Lower_Band'].iloc[i]
    cond_bearish = df["EMA20"].iloc[i] < df["EMA100"].iloc[i]

    return cond_bearish


def identify_trend_zones(df: pd.DataFrame) -> list:
    """
    Identifica intervalli di trend rialzista e ribassista basandosi su parametri di input,
    e restituisce una lista di dizionari "shapes" Plotly.

    Parametri
    ---------
    df : pd.DataFrame
        Il DataFrame con le colonne richieste (RSI, EMA, etc.)

    Ritorna
    -------
    list
        Lista di shapes (rettangoli) da passare successivamente a fig.update_layout(shapes=...).
        Ogni shape è un dict con parametri per disegnare la zona colorata su Plotly.
    """

    shapes = []
    current_trend = None  # Possibili valori: 'bullish', 'bearish', oppure None
    zone_start_index = None
    # cond_bullish = False
    # cond_bearish = False

    for i in range(len(df)):
        # Valuta le condizioni per bullish e bearish

        cond_bullish = bullish_condition(df, i)
        cond_bearish = bearish_condition(df, i)

        # if current_trend != "bearish" and cond_bearish:
        #     new_trend = "bearish"
        # elif current_trend != "bullish" and cond_bullish:
        #     new_trend = "bullish"
        # else:
        #     new_trend = None

        if cond_bullish:
            new_trend = "bullish"
        elif cond_bearish:
            new_trend = "bearish"
        else:
            new_trend = None

        if new_trend is not None and new_trend != current_trend:
            # Se stiamo cambiando "trend" rispetto al bar/candela precedente,
            # chiudiamo eventuale zona precedente e ne apriamo un'altra se necessario.
            if current_trend is not None and zone_start_index is not None:
                # Costruisci shape per la zona precedente [zone_start_index ... i-1]
                x0 = df.index[zone_start_index]
                # i potrebbe essersi spostato di 1 troppo in avanti, usiamo df.index[i-1] se i>0
                x1 = df.index[i - 1] if i > 0 else x0

                if current_trend == "bullish":
                    fillcolor = "green"
                    opacity_val = 0.15
                else:
                    fillcolor = "red"
                    opacity_val = 0.15

                shapes.append(
                    dict(
                        type="rect",
                        xref="x",
                        yref="paper",
                        x0=x0,
                        x1=x1,
                        y0=0,  # intera altezza del grafico
                        y1=1,
                        fillcolor=fillcolor,
                        opacity=opacity_val,
                        layer="below",  # la zona resta sotto le candele
                        line_width=0,  # niente contorno
                    )
                )

            # Apertura della nuova zona, se c'è un nuovo trend
            if new_trend is not None:
                zone_start_index = i
            else:
                zone_start_index = None

            current_trend = new_trend

    # Chiudi eventuale ultima zona rimasta aperta
    if current_trend is not None and zone_start_index is not None:
        x0 = df.index[zone_start_index]
        x1 = df.index[-1]  # fino alla fine
        if current_trend == "bullish":
            fillcolor = "green"
            opacity_val = 0.15
        else:
            fillcolor = "red"
            opacity_val = 0.15

        shapes.append(
            dict(
                type="rect",
                xref="x",
                yref="paper",
                x0=x0,
                x1=x1,
                y0=0,
                y1=1,
                fillcolor=fillcolor,
                opacity=opacity_val,
                layer="below",
                line_width=0,
            )
        )

    return shapes


def supertrend_simulation(df):
    buy_signals = []
    sell_signals = []
    holding = False

    current_trend = None  # Possibili valori: 'bullish', 'bearish', oppure None

    take_profit_price = None
    stop_loss_price = None

    index = df.index
    closes = df["Close"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    lower_band = df["Lower_Band"].to_numpy()
    upper_band = df["Upper_Band"].to_numpy()
    for i in range(1, len(df)):
        # cond_bullish = bullish_condition(df, i)
        cond_bullish = closes[i] >= upper_band[i]
        # cond_bearish = bearish_condition(df, i)
        cond_bearish = closes[i] <= lower_band[i]
        if cond_bullish:
            new_trend = "bullish"
        elif cond_bearish:
            new_trend = "bearish"
        else:
            new_trend = None

        if new_trend is not None and new_trend != current_trend:
            if not holding and new_trend == "bullish":
                buy_signals.append((index[i], float(closes[i])))
                holding = True
                stop_loss_price = lower_band[i]
                take_profit_price = closes[i] + (closes[i] - stop_loss_price) * 1.618

            if holding and new_trend == "bearish":
                sell_signals.append((index[i], float(closes[i])))
                holding = False

        if holding and take_profit_price is not None and highs[i] >= take_profit_price:
            # vengo per TAKE PROFIT
            sell_signals.append((index[i], take_profit_price))
            holding = False
            stop_loss_price = None
            take_profit_price = None

        if holding and stop_loss_price is not None and lows[i] <= stop_loss_price:
            # devo vendere per STOP LOSS
            sell_signals.append((index[i], stop_loss_price))
            holding = False
            stop_loss_price = None
            take_profit_price = None

            current_trend = new_trend

        # if not bearish_condition(df, i) and bearish_condition(df, i - 1):
        #     buy_signals.append((index[i], float(df['Close'].iloc[i])))
        #     holding = True
        #
        # if holding and not bullish_condition(df, i) and bullish_condition(df, i - 1):
        #     sell_signals.append((index[i], float(df['Close'].iloc[i])))
        #     holding = False

    return buy_signals, sell_signals


def trend_zone_simulation(df):
    buy_signals = []
    sell_signals = []
    holding = False
    index = df.index
    closes = df["Close"].to_numpy()
    ema20 = df["EMA20"].to_numpy()
    ema_long = df["EMA100"].to_numpy()
    for i in range(1, len(df)):
        if not holding and ema20[i] > ema_long[i]:
            buy_signals.append((index[i], float(closes[i])))
            holding = True

        if holding and ema20[i] <= ema_long[i]:
            sell_signals.append((index[i], float(closes[i])))
            holding = False

    return buy_signals, sell_signals


def corpo_medio(df: pd.DataFrame, lunghezza: int) -> np.ndarray:
    """La media esponenziale del corpo della candela (close - open), in punti base del close.

    E' la stessa cosa di `EMA(close, n) - EMA(open, n)`: la media esponenziale e' lineare, quindi la
    differenza delle due medie e' la media della differenza. Positiva quando, pesando di piu' le
    candele recenti, i corpi verdi prevalgono su quelli rossi. Divisa per il close per poter
    confrontare asset e anni con prezzi diversi; le prime `lunghezza - 1` barre sono NaN, come
    nell'`EMAIndicator` di `ta` con cui la versione originale la calcolava.
    """
    corpo = (df["Close"] - df["Open"]).ewm(span=int(lunghezza), adjust=False, min_periods=int(lunghezza)).mean()
    return (corpo / df["Close"] * 1e4).to_numpy(dtype=float)


def open_close_ema_simulation(
    df: pd.DataFrame,
    lunghezze: tuple[int, ...] = (10,),
    voti_ingresso: int | None = None,
    voti_uscita: int | None = None,
) -> tuple[list, list]:
    """«Open/Close EMA»: long quando la media del close sta sopra la media dell'open.

    Nasce da un difetto: fino ad agosto 2026 «Trend Zones» confrontava `EMA20` con una colonna
    `EMA200` che era in realta' l'EMA dell'**open** sulla stessa finestra. Corretta quella, il segnale
    originale e' sparito dal menu, ma misurava qualcosa: su BTC 15m 2017-2026 senza commissioni
    faceva +10.672% (`.claude/docs/backtest-strategie.md` §6), e perdeva tutto per la frequenza --
    circa 0,07% lordo a operazione contro lo 0,2% di commissioni di allora. Qui torna come
    strategia a se', con il nome di quello che fa.

    Ogni lunghezza in `lunghezze` vota rialzo quando `corpo_medio > 0`. Si entra quando i voti al
    rialzo sono almeno `voti_ingresso` (default: tutte le lunghezze d'accordo) e si esce quando
    scendono a `voti_uscita` o meno (default: `voti_ingresso - 1`, cioe' appena una cambia idea).
    Un `voti_uscita` piu' basso e' un'isteresi: si resta dentro finche' non sono in tanti a dire
    di uscire, e la frequenza cala. Con una sola lunghezza e i default la regola e' esattamente la
    vecchia: dentro sopra, fuori a parita' o sotto. Una lunghezza a 0 o negativa e' spenta.

    Legge solo barre chiuse fino a `i` compresa ed esegue al close di `i`, come le altre `close_*`.
    """
    attive = tuple(int(n) for n in lunghezze if int(n) > 0)
    if not attive:
        return [], []
    voti_ingresso = len(attive) if voti_ingresso is None else int(voti_ingresso)
    voti_ingresso = min(max(voti_ingresso, 1), len(attive))
    voti_uscita = voti_ingresso - 1 if voti_uscita is None else int(voti_uscita)
    voti_uscita = min(max(voti_uscita, 0), voti_ingresso - 1)

    # NaN > 0 e' False: una media non ancora formata non vota.
    corpi = [corpo_medio(df, n) for n in attive]
    voti = np.sum([c > 0 for c in corpi], axis=0)
    pronta = np.all([np.isfinite(c) for c in corpi], axis=0)
    index = df.index
    closes = df["Close"].to_numpy()
    buy_signals, sell_signals = [], []
    holding = False
    for i in range(1, len(df)):
        if not pronta[i]:
            continue
        if not holding and voti[i] >= voti_ingresso:
            buy_signals.append((index[i], float(closes[i])))
            holding = True
        elif holding and voti[i] <= voti_uscita:
            sell_signals.append((index[i], float(closes[i])))
            holding = False
    return buy_signals, sell_signals


def get_green_red_percentage(df: pd.DataFrame):
    # calcola la percentuale di candele verdi dopo una candela verde e dopo una candela rossa
    green = 0
    green_after_green = 0
    for i in range(1, len(df)):
        if df["Close"].iloc[i] > df["Open"].iloc[i]:
            # candela verde
            green += 1
            if df["Close"].iloc[i - 1] > df["Open"].iloc[i - 1]:
                # candela verde precedente
                green_after_green += 1

    return green_after_green / green


def ai_model_simulation(df, model, threshold: float = None, symbol: str = "", famiglia: str = ""):
    """Strategia "AI Model": ingresso sul punteggio del modello, uscita sulle barriere.

    Il modello produce solo segnali di ingresso; l'uscita e' il take-profit, lo stop-loss o il
    limite temporale con cui sono state costruite le etichette. Rispettare quella corrispondenza
    e' cio' che rende il P&L qui sotto la traduzione diretta del win rate misurato in validation.

    I segnali risultano alternati per costruzione, che e' anche l'unico caso in cui
    l'accoppiamento per indice di `simulate_trading_with_commisions` ha senso.

    `famiglia` sceglie **quale** artefatto: senza, quello in testa a `MODEL_PRECEDENCE`. La pagina
    la passa perche' i due modelli d'ingresso sono due strategie diverse -- il veloce opera, il
    lento fa da cancello e da solo tiene la posizione dodici volte piu' a lungo -- e confrontarle
    sullo stesso grafico e' il motivo per cui esistono entrambi. Chi la passa deve passare anche
    il `model` corrispondente: qui non si carica niente da disco.
    """
    threshold = threshold if threshold is not None else stored_decision_threshold()
    family = famiglia or active_model_name()
    if family in ("entry_model_veloce", "entry_model"):
        # Soglia e tenuta stanno nei metadata dell'artefatto: sono il modello, non due manopole.
        # Il `threshold` della barra laterale non entra qui, e non e' una dimenticanza -- muoverlo
        # cambierebbe la popolazione di barre segnalata, cioe' la sola cosa da cui viene il
        # vantaggio misurato.
        return entry_signals(df, model, symbol=symbol, nome=family)
    if family == "rl_model":
        # La politica RL emette direttamente la posizione, e il costo di cambiarla e' gia' dentro
        # l'obiettivo con cui e' stata addestrata: soglia e barriere qui non hanno posto.
        return rl_signals(model, df, symbol=symbol)
    if family == "swing_model":
        # Il modello a swing non emette una direzione: emette la prossimita' a un estremo locale,
        # e la forma misurata di quel segnale e' a U. L'uscita e' la stessa condizione
        # dell'ingresso letta al contrario, quindi qui non entrano ne' barriere ne' soglia.
        return swing_signals(df, model, symbol=symbol)
    if family == "meta_model":
        return meta_signals(df, model, threshold=threshold, **meta_parameters())
    return barrier_signals(df, model, threshold=threshold)
