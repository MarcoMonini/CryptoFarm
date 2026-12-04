"""Golden master di `trading/simulator.py`: fissa il comportamento prima di riorganizzarlo.

Il simulatore non aveva alcun test. Queste funzioni vanno spostate in moduli separati e i loro
cicli riscritti per farli girare piu' in fretta, e l'unico modo di dimostrare che il risultato non
cambia e' registrare l'output attuale su dati sintetici deterministici e confrontarlo a ogni passo.

Lo snapshot sta in `tests/data/simulator_golden.json` e si rigenera con:

    SIMULATOR_GOLDEN_REGEN=1 pytest tests/test_simulator_golden.py

Rigenerarlo *accetta* qualunque differenza di comportamento: farlo solo dopo aver verificato a mano
che la differenza sia voluta.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import indicators, market_data, pnl, strategies

# I moduli in cui `simulator.py` e' stato spezzato. `simulator.py` resta la pagina Streamlit e
# non espone piu' nulla da fissare qui.
MODULES = (market_data, indicators, strategies, pnl)

SNAPSHOT = Path(__file__).parent / "data" / "simulator_golden.json"
REGEN = os.environ.get("SIMULATOR_GOLDEN_REGEN") == "1"


def _ohlcv(rows: int, seed: int, drifts: tuple[float, ...], vol: float) -> pd.DataFrame:
    """Random walk riproducibile con la forma OHLCV che il simulatore si aspetta.

    `drifts` sono i regimi che si susseguono in parti uguali: servono a far scattare le strategie
    che pretendono una sequenza precisa di incroci, non del rumore.
    """
    rng = np.random.default_rng(seed)
    drift = np.repeat(np.array(drifts), rows // len(drifts))
    drift = np.r_[drift, np.full(rows - len(drift), drifts[-1])]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, vol, rows)))
    spread = np.abs(rng.normal(0, vol * 0.8, rows)) * close
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + spread,
            "Low": np.minimum(open_, close) - spread,
            "Close": close,
            "Volume": rng.uniform(10, 1000, rows),
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="15min", name="Open time"),
    )


# Nessuno scenario da solo copre tutte le strategie: `close_ema_crossover_simulation` pretende tre
# incroci EMA nell'ordine giusto e scatta solo quando il trend si inverte davvero, mentre
# `close_bullish_ema_simulation` scatta solo in laterale. Servono entrambi.
SCENARIOS = {
    "regimi": dict(rows=2000, seed=101, drifts=(-0.002, 0.002, -0.002, 0.002), vol=0.0025),
    "laterale": dict(rows=600, seed=31, drifts=(0.0,), vol=0.010),
    "calmo": dict(rows=600, seed=47, drifts=(0.0002,), vol=0.002),
    # Regimi che si ribaltano in fretta: producono incroci EMA fuori sequenza, che e' l'unico
    # modo di distinguere la macchina a stati di `close_ema_crossover_simulation` da un singolo
    # incrocio non condizionato.
    "sbandate": dict(
        rows=1600, seed=77, drifts=(0.004, -0.004, 0.004, -0.004, 0.004, -0.004, 0.004, -0.004), vol=0.003
    ),
}


def scenario_frame(name: str) -> pd.DataFrame:
    return _ohlcv(**SCENARIOS[name])


def _signals(pair) -> dict:
    """Coppia (buy, sell) di liste di (timestamp, prezzo) in forma confrontabile."""
    buy, sell = pair
    return {
        "buy": [[str(t), round(float(p), 8)] for t, p in buy],
        "sell": [[str(t), round(float(p), 8)] for t, p in sell],
    }


def _frame(df: pd.DataFrame) -> dict:
    """Impronta di un DataFrame: colonne, e per ognuna somma e conteggio dei NaN."""
    out = {"columns": list(df.columns), "rows": len(df)}
    for column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        out[column] = [round(float(np.nansum(values.to_numpy())), 6), int(values.isna().sum())]
    return out


def _capture(call) -> dict:
    """Esegue `call` registrando anche l'eccezione: alcune strategie oggi sollevano KeyError.

    `buy_sell_limits_simulation` legge `MACD` e solleva sempre; `atr_buy_sell_simulation` e
    `close_atr_buy_sell_simulation` leggono `PSAR` dietro un corto circuito e sollevano solo in
    alcuni scenari, in altri restituiscono segnali. Nessuna delle due colonne viene piu' prodotta
    da `add_technical_indicator`. Sono rotte *prima* di questa riorganizzazione, e lo snapshot
    registra per ogni scenario quale dei due esiti si verifica, cosi' il refactoring resta fedele
    invece di nascondere il difetto.
    """
    try:
        return {"value": call()}
    except Exception as error:  # noqa: BLE001 - registrare il tipo e' esattamente lo scopo
        return {"raises": f"{type(error).__name__}: {error}"}


STRATEGIES = {
    "buy_sell_limits_simulation": lambda f: strategies.buy_sell_limits_simulation(f, 0.0, 0.0, 30, 70, 2),
    "buy_sell_limits_close_simulation": strategies.buy_sell_limits_close_simulation,
    "close_rsi_buy_sell_limits_simulation": strategies.close_rsi_buy_sell_limits_simulation,
    # The key keeps its name and its behaviour: the function's default moved to "precedente" on
    # 2026-12-04, so the close execution this entry always pinned is now named explicitly.
    "atr_buy_sell_simulation": lambda f: strategies.atr_buy_sell_simulation(f, "chiusura"),
    # The live band: the frame is built with `add_technical_indicator`'s defaults, which are the
    # strategy's, so the parameter check in `_LiveBands` passes.
    "atr_buy_sell_simulation_banda": lambda f: strategies.atr_buy_sell_simulation(f, "banda"),
    "atr_buy_sell_simulation_precedente": lambda f: strategies.atr_buy_sell_simulation(f, "precedente"),
    "close_atr_buy_sell_simulation": lambda f: strategies.close_atr_buy_sell_simulation(f, 2.0),
    "close_ema_crossover_simulation": strategies.close_ema_crossover_simulation,
    "close_bullish_ema_simulation": strategies.close_bullish_ema_simulation,
    "tp_sl_simulation": strategies.tp_sl_simulation,
    "green_candles_simulation": strategies.green_candles_simulation,
    "supertrend_simulation": strategies.supertrend_simulation,
    "trend_zone_simulation": strategies.trend_zone_simulation,
    # Tre lunghezze con isteresi: copre il conteggio dei voti, che con una lunghezza sola non esiste.
    "open_close_ema_simulation": lambda f: strategies.open_close_ema_simulation(f, (5, 20, 50), 2, 0),
}

KEYS = [
    "interval_to_minutes",
    "solo_chiuse",
    "drawdown",
    "annualised",
    "calculate_latest_indicators",
    "simulate_candles",
    "simulate_trading_with_commisions",
    "simulate_trading_with_commisions_multiple_buy",
    "simulate_positions",
    "calmar",
    "finestre_contro_buy_hold",
    "sintesi_contro_buy_hold",
    "maker_fills",
    *(
        f"{scenario}/{name}"
        for scenario in SCENARIOS
        for name in (
            "add_technical_indicator",
            "get_green_red_percentage",
            "identify_trend_zones",
            "bullish_condition",
            "bearish_condition",
            "corpo_medio",
            *STRATEGIES,
        )
    ),
]


def build_snapshot() -> dict:
    snapshot: dict = {
        "interval_to_minutes": {i: market_data.interval_to_minutes(i) for i in ("1m", "5m", "15m", "1h", "4h", "1d")},
    }
    # La barra corrente non e' chiusa: alle 10:30 l'ultima oraria tenuta e' quella delle 09:00.
    ore = pd.DataFrame({"Close": range(12)}, index=pd.date_range("2024-01-01", periods=12, freq="1h"))
    snapshot["solo_chiuse"] = [
        str(t) for t in market_data.solo_chiuse(ore, "1h", pd.Timestamp("2024-01-01 10:30")).index[-2:]
    ]

    for scenario in SCENARIOS:
        raw = scenario_frame(scenario)
        table = indicators.add_technical_indicator(raw)
        snapshot[f"{scenario}/add_technical_indicator"] = _frame(table)
        snapshot[f"{scenario}/get_green_red_percentage"] = round(float(strategies.get_green_red_percentage(table)), 8)
        snapshot[f"{scenario}/identify_trend_zones"] = _capture(lambda f=table: len(strategies.identify_trend_zones(f)))
        probes = [i for i in (210, 250, 300, 350, 500) if i < len(table)]
        snapshot[f"{scenario}/bullish_condition"] = [bool(strategies.bullish_condition(table, i)) for i in probes]
        snapshot[f"{scenario}/bearish_condition"] = [bool(strategies.bearish_condition(table, i)) for i in probes]
        snapshot[f"{scenario}/corpo_medio"] = [round(float(strategies.corpo_medio(table, 20)[i]), 8) for i in probes]
        # `latest_bands` e' il nucleo numpy su cui gira `simulate_candles`: va fissato anche lui.
        closes = table["Close"].to_numpy()
        snapshot[f"{scenario}/latest_bands"] = [
            [None if b is None else round(float(b), 8) for b in latest]
            for latest in (
                indicators.latest_bands(
                    table["High"].to_numpy()[:end], table["Low"].to_numpy()[:end], closes[:end], window, 2.0
                )
                for window in (3, 6, 14)
                for end in (2, 5, 20, len(closes))
            )
        ]
        for name, call in STRATEGIES.items():
            snapshot[f"{scenario}/{name}"] = _capture(lambda c=call, f=table: _signals(c(f)))

    # Le due misure della curva del capitale. Sono salite in `pnl` da `scripts/strategy_sweep`, e
    # da li' le legge ogni tabella di ogni sweep: una divergenza silenziosa qui sposta lo Sharpe e
    # il drawdown di ogni misura del progetto senza rompere niente.
    # Due anni di barre giornaliere, non sei: su una finestra corta il CAGR annualizzato esplode a
    # 1e16 e lo snapshot fisserebbe un numero che non dice niente sul comportamento.
    passi = np.random.default_rng(20260826).normal(0.0006, 0.02, 730)
    curva = 100.0 * np.exp(np.cumsum(passi))
    indice = pd.date_range("2024-01-01", periods=len(curva), freq="1D", name="Open time")
    snapshot["drawdown"] = round(float(pnl.drawdown(curva)), 8)
    snapshot["annualised"] = [round(float(v), 8) for v in pnl.annualised(curva, indice)]
    snapshot["calmar"] = round(float(pnl.calmar(curva, indice)), 8)
    asset = 100.0 * np.exp(np.cumsum(np.random.default_rng(7).normal(0.0004, 0.03, len(curva))))
    finestre = pnl.finestre_contro_buy_hold(curva, asset, indice, "MS")
    snapshot["finestre_contro_buy_hold"] = [[round(float(v), 8) for v in riga] for riga in finestre.to_numpy()]
    snapshot["sintesi_contro_buy_hold"] = {
        k: round(float(v), 8) for k, v in pnl.sintesi_contro_buy_hold(finestre).items()
    }

    # `simulate_candles` ricalcola gli indicatori a ogni candela: e' troppo lento per girare su
    # tutti gli scenari, quindi resta su una finestra corta.
    short = scenario_frame("laterale").iloc[:300]
    snapshot["calculate_latest_indicators"] = _frame(indicators.calculate_latest_indicators(short, 120))
    snapshot["simulate_candles"] = _capture(lambda: _signals(strategies.simulate_candles(short)))

    # P&L sui segnali di una strategia che produce parecchie operazioni in entrambi i versi.
    # Entrambe restituiscono la lista delle operazioni: vanno registrati i valori, non la lunghezza.
    buy, sell = strategies.green_candles_simulation(indicators.add_technical_indicator(scenario_frame("regimi")))
    for name in ("simulate_trading_with_commisions", "simulate_trading_with_commisions_multiple_buy"):
        operations = getattr(pnl, name)(buy, sell, wallet=100, fee_percent=0.1)
        snapshot[name] = [
            {k: (round(float(v), 8) if isinstance(v, (int, float)) else str(v)) for k, v in operation.items()}
            for operation in operations
        ]

    # Il motore a due versi: gli stessi segnali riscritti come cambi di posizione, piu'
    # un'inversione diretta da lungo a corto, che nel formato a due liste non e' esprimibile.
    # Gli stessi segnali passati dall'esecuzione maker: quali ordini limite sarebbero stati eseguiti.
    regimi = scenario_frame("regimi")
    acquisti, vendite, conteggi = pnl.maker_fills(regimi, buy, sell)
    snapshot["maker_fills"] = {
        "segnali": _signals((acquisti, vendite)),
        "conteggi": conteggi,
    }

    events = [(time, price, 1) for time, price in buy[:20]]
    events += [(time, price, 0) for time, price in sell[:20]]
    events.sort(key=lambda event: event[0])
    if len(events) > 4:
        events[3] = (events[3][0], events[3][1], -1)
    snapshot["simulate_positions"] = [
        {k: (round(float(v), 8) if isinstance(v, (int, float)) else str(v)) for k, v in operation.items()}
        for operation in pnl.simulate_positions(events, wallet=100, fee_percent=0.05)
    ]

    return snapshot


@pytest.fixture(scope="module")
def golden() -> dict:
    if REGEN or not SNAPSHOT.exists():
        SNAPSHOT.write_text(json.dumps(build_snapshot(), indent=2, sort_keys=True) + "\n")
    return json.loads(SNAPSHOT.read_text())


@pytest.fixture(scope="module")
def current() -> dict:
    return json.loads(json.dumps(build_snapshot(), sort_keys=True))


def test_snapshot_covers_every_public_function(golden):
    """Lo snapshot non deve perdere pezzi ora che il simulatore e' spezzato in piu' moduli."""
    public = {
        name
        for module in MODULES
        for name in dir(module)
        if not name.startswith("_")
        and callable(getattr(module, name))
        and getattr(getattr(module, name), "__module__", None) == module.__name__
    }
    covered = {key.split("/")[-1] for key in golden}
    # Escluse: I/O di rete (`get_market_data*`, `download_market_data`) e `ai_model_simulation`,
    # che richiede un modello addestrato.
    uncovered = (
        public
        - covered
        - {
            "get_market_data",
            "get_market_data_between_dates",
            "download_market_data",
            "get_universe_data",
            "get_universe_data_between",
            # Un'eccezione, non un comportamento: la coprono i test del caricatore in test_hourly_rotation.
            "LimiteRichieste",
            "ai_model_simulation",
            # The batch windows of the standard comparison: pinned rule by rule in test_batch_backtest.
            "batch_estesi",
            "etichetta_batch",
        }
    )
    assert not uncovered, f"funzioni non coperte dal golden master: {sorted(uncovered)}"


@pytest.mark.parametrize("key", KEYS)
def test_behaviour_unchanged(golden, current, key):
    assert current[key] == golden[key]


# -------------------------------------------------------------------------------------------------
# Lo stop loss di `buy_sell_limits_close_simulation`, che il golden master non esercita
# -------------------------------------------------------------------------------------------------
# Il ramo e' stato ripristinato da codice commentato, ma al default `stop_loss_percent=99` e'
# inerte: la voce del golden per questa funzione non e' cambiata quando e' stato riacceso, che e'
# la prova che nessuno scenario lo esegue. Qui si guarda proprio quel ramo, a una soglia operativa.


def _limits_frame(closes: list[float], rsi: list[float]) -> pd.DataFrame:
    """Le sole quattro colonne che la strategia legge. Le bande stanno larghe di proposito, cosi'
    l'unico ingresso possibile e' l'RSI e l'unica uscita possibile lo stop."""
    return pd.DataFrame(
        {
            "Close": closes,
            "RSI": rsi,
            "Lower_Band": [close * 0.5 for close in closes],
            "Upper_Band": [close * 2.0 for close in closes],
        },
        index=pd.date_range("2024-01-01", periods=len(closes), freq="1h", name="Open time"),
    )


def test_stop_loss_esce_alla_prima_chiusura_sotto_la_soglia():
    frame = _limits_frame([100.0, 100.0, 98.0, 94.0, 90.0], [50.0, 20.0, 50.0, 50.0, 50.0])
    buys, sells = strategies.buy_sell_limits_close_simulation(frame, stop_loss_percent=5.0)

    assert buys == [(frame.index[1], 100.0)]
    # Stop a 95: la barra a 98 non basta, quella a 94 si', e dopo l'uscita non se ne aggiungono altre.
    assert sells == [(frame.index[3], 94.0)]


def test_stop_loss_al_default_resta_inerte():
    """Il default 99% mette lo stop a un centesimo del prezzo: la strategia si comporta come prima
    del ripristino. E' cio' che rende il golden master invariato, e va tenuto fermo."""
    frame = _limits_frame([100.0, 100.0, 98.0, 94.0, 90.0], [50.0, 20.0, 50.0, 50.0, 50.0])
    buys, sells = strategies.buy_sell_limits_close_simulation(frame)

    assert buys == [(frame.index[1], 100.0)]
    assert sells == []
