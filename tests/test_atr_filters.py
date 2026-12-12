"""«ATR Bands»' two daily filters: the gate G and the Turtle trend hold (`.claude/docs/atr-trend-capture.md`).

G admits entries only while BTC's daily close is above its 100-day mean; the Turtle hold suspends the
upper-band sale while BTC's daily close is in a Turtle trend. Both reach the strategy as one boolean
per bar. Three places carry them: the page's strategy, the trade book the batch backtest reads, and
the lab that measured them. The tests keep the three equal and pin the flag itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.data.klines import resample_klines
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import config, panels, strategies, trade_book
from cryptofarm.trading.exit_conditions import bandiera_turtle, gate_orso, turtle_giornaliero
from cryptofarm.trading.simulator import filtri_atr, trading_analysis
from scripts.atr_trend_lab import Regola, percorso
from tests.test_atr_stop import _a_mano
from tests.test_atr_trend_lab import SALITA
from tests.test_batch_backtest import _candele as _candele_lunghe
from tests.test_trade_book import CONFIGURAZIONI, _argomenti, _frame


def _blocchi(n: int, seme: int, lunghezza: int = 200) -> np.ndarray:
    """On and off in runs of about `lunghezza` bars, as a daily flag looks on 15m bars."""
    rng = np.random.default_rng(seme)
    return np.repeat(rng.random(n // lunghezza + 1) < 0.5, lunghezza)[:n]


@pytest.mark.parametrize("stop", [None, dict(stop="atr", stop_atr=3.0)])
@pytest.mark.parametrize("esecuzione", ["chiusura", "banda", "precedente"])
@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_strategy_and_book_agree_with_both_filters(cfg: dict, esecuzione: str, stop: dict | None) -> None:
    frame = _frame(cfg)
    filtri = dict(ingresso=_blocchi(len(frame), 1), tieni=_blocchi(len(frame), 2))
    buys, sells = strategies.atr_buy_sell_simulation(
        frame, esecuzione=esecuzione, **_argomenti(cfg), **(stop or {}), **filtri
    )
    t = trade_book.costruisci(
        frame,
        regime=filtri["ingresso"],
        tieni=filtri["tieni"],
        esecuzione=esecuzione,
        **_argomenti(cfg),
        **(stop or {}),
    ).trades
    assert list(t["tempo_entrata"]) == [b[0] for b in buys]
    chiuse = t[t["motivo_uscita"] != "aperta_alla_fine"]
    assert list(chiuse["tempo_uscita"]) == [s[0] for s in sells]
    assert np.allclose(chiuse["prezzo_uscita"], [s[1] for s in sells])


def test_the_filters_do_what_they_say() -> None:
    """No entry where G is closed; no target exit where the Turtle is on; and both change the trades."""
    frame = _frame(CONFIGURAZIONI[0])
    g, turtle = _blocchi(len(frame), 1), _blocchi(len(frame), 2)
    kw = dict(esecuzione="precedente", **_argomenti(CONFIGURAZIONI[0]))
    base = trade_book.costruisci(frame, **kw).trades
    t = trade_book.costruisci(frame, regime=g, tieni=turtle, **kw).trades
    assert g[t["barra_entrata"]].all()
    obiettivi = t[t["motivo_uscita"] == "obiettivo"]
    assert not turtle[obiettivi["barra_uscita"]].any()
    assert len(t) < len(base)


def test_the_ride_holds_past_the_band_while_on() -> None:
    frame = _a_mano(SALITA)
    acceso = np.r_[True, True, True, True, False]
    buys, sells = strategies.atr_buy_sell_simulation(frame, "precedente", tieni=acceso)
    assert [frame.index.get_loc(b[0]) for b in buys] == [1]
    assert [frame.index.get_loc(s[0]) for s in sells] == [4]


def test_the_turtle_flag_on_daily_closes() -> None:
    """On at the highest close of 20 days, held through a dip, off at the lowest close of 10."""
    chiuse = np.r_[np.linspace(100, 90, 25), np.linspace(91, 120, 15), [118, 116, 119], np.linspace(115, 100, 10)]
    serie = pd.Series(chiuse, index=pd.date_range("2024-01-01", periods=len(chiuse), freq="1D"))
    acceso = turtle_giornaliero(serie)
    primo = int(np.argmax(acceso.to_numpy()))
    assert chiuse[primo] == serie.rolling(20).max().iloc[primo] and not acceso.iloc[:primo].any()
    assert acceso.iloc[40:43].all()  # the dip to 116 is not the lowest close of 10 days
    spento = primo + int(np.argmin(acceso.to_numpy()[primo:]))
    assert chiuse[spento] == serie.rolling(10).min().iloc[spento]
    assert not turtle_giornaliero(serie.iloc[:19]).any()  # before 20 closes it is off


def test_the_turtle_flag_reads_the_closed_day() -> None:
    """A day's flag is visible from the next day's first bar, never on the day it is decided."""
    chiuse = pd.Series(np.r_[np.full(25, 100.0), [130.0]], index=pd.date_range("2024-01-01", periods=26, freq="1D"))
    giornaliere = pd.DataFrame({"Close": chiuse})
    indice = pd.date_range("2024-01-26", periods=4 * 24 * 2, freq="15min")
    letto = bandiera_turtle(indice, giornaliere)
    assert not letto[: 4 * 24].any() and letto[4 * 24 :].all()


def test_the_batch_backtest_turtle_is_the_labs_ride() -> None:
    candele = _candele_lunghe(giorni=400)
    giornaliere = resample_klines(candele, "1d")
    cfg = bb.Configurazione(controlli=0, turtle=True)
    ris = bb.esegui(cfg, candele, giornaliere)

    def libro(frame, seg, regime):
        flag = bandiera_turtle(frame.index, giornaliere)
        assert flag.any() and not flag.all()
        return percorso(frame, seg, regime, Regola(stop_k=cfg.stop_atr, flag="turtle", ride=True), flag)

    lab = bb.esegui(cfg, candele, giornaliere, libro=libro)
    colonne = ["variante", "durata_mesi", "strategia_composta_%", "dd_max_%", "n_trade"]
    assert ris.sintesi[colonne].equals(lab.sintesi[colonne])
    assert not ris.sintesi.equals(bb.esegui(bb.Configurazione(controlli=0, turtle=False), candele, giornaliere).sintesi)


def test_on_by_default_on_the_page_and_in_the_batch_off_in_the_library() -> None:
    """The user's decision of 2026-12-06: «ATR Bands» is ATR + G + Turtle with the stop. The library keeps
    the plain rule, so the golden master and the sweeps are unchanged."""
    import inspect

    from cryptofarm.trading import panels

    assert config.ATR_BANDS_G is True and config.ATR_BANDS_TURTLE is True
    assert panels.valori_predefiniti()["ATR_BANDS_G"] and panels.valori_predefiniti()["ATR_BANDS_TURTLE"]
    assert bb.Configurazione().turtle is True
    assert bb.Configurazione.da_dict({"simbolo": "BTCUSDT"}).turtle is False  # runs saved before it
    firma = inspect.signature(strategies.atr_buy_sell_simulation).parameters
    assert firma["ingresso"].default is None and firma["tieni"].default is None


def _quindici_minuti(giorni: int = 60) -> pd.DataFrame:
    candele = _candele_lunghe(inizio="2024-03-01", giorni=giorni)
    return candele


def test_the_page_reads_the_daily_candles_it_is_given() -> None:
    candele = _quindici_minuti()
    giornaliere = resample_klines(_candele_lunghe(inizio="2023-09-01", giorni=240), "1d")
    valori = {"ATR_BANDS_G": True, "ATR_BANDS_TURTLE": True, "GIORNALIERE_FILTRI": giornaliere}
    assert filtri_atr(candele, valori) == ""
    assert np.array_equal(valori["ATR_INGRESSO"], gate_orso(candele.index, giornaliere, media=100))
    assert np.array_equal(valori["ATR_TIENI"], bandiera_turtle(candele.index, giornaliere))
    spenti = {"ATR_BANDS_G": False, "ATR_BANDS_TURTLE": False}
    assert filtri_atr(candele, spenti) == "" and spenti["ATR_INGRESSO"] is None and spenti["ATR_TIENI"] is None


def test_without_daily_candles_g_is_closed_and_the_page_says_so(monkeypatch) -> None:
    from cryptofarm.trading import simulator

    monkeypatch.setattr(simulator, "giornaliere_filtri", lambda indice: None)
    valori = {"ATR_BANDS_G": True, "ATR_BANDS_TURTLE": True}
    avviso = filtri_atr(_quindici_minuti(), valori)
    assert "G stays closed" in avviso and "Turtle hold stays off" in avviso
    _, operazioni, _ = trading_analysis(
        "BTCUSDT",
        "15m",
        100,
        {"ATR_BANDS_G": True},
        strategia=config.ATR_BANDS_STRATEGY,
        market_data=_quindici_minuti(),
        show=False,
    )
    assert operazioni.empty


def test_the_chart_shows_the_filters_only_when_switched_on() -> None:
    giornaliere = resample_klines(_candele_lunghe(inizio="2023-09-01", giorni=240), "1d")
    nomi = {}
    for acceso in (False, True):
        valori = {"ATR_BANDS_G": acceso, "ATR_BANDS_TURTLE": acceso, "GIORNALIERE_FILTRI": giornaliere}
        fig, _, _ = trading_analysis(
            "BTCUSDT", "15m", 100, valori, strategia=config.ATR_BANDS_STRATEGY, market_data=_quindici_minuti()
        )
        nomi[acceso] = {traccia.name for traccia in fig.data}
    filtri = {"G open: entries admitted", "Turtle on: no sale at the band"}
    assert filtri <= nomi[True] and not filtri & nomi[False]


@pytest.mark.parametrize("tipo", ["sma", "ema"])
def test_the_crossover_gate_reads_the_closed_day(tipo: str) -> None:
    """G as a crossover (atr-regimes.md §3): fast mean above slow, by hand, visible the next day."""
    rng = np.random.default_rng(3)
    chiuse = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.03, 300))), index=pd.date_range("2024-01-01", periods=300, freq="1D")
    )
    giornaliere = pd.DataFrame({"Close": chiuse})

    def media(w: int) -> pd.Series:
        return chiuse.rolling(w).mean() if tipo == "sma" else chiuse.ewm(span=w, adjust=False).mean()

    atteso = ((media(20) > media(50)) & (np.arange(300) >= 49)).to_numpy()
    indice = pd.date_range("2024-01-01", periods=300 * 24, freq="1h")
    letto = gate_orso(indice, giornaliere, media=50, veloce=20, tipo=tipo).reshape(300, 24)
    assert (letto == letto[:, :1]).all()  # one value per day
    assert np.array_equal(letto[1:, 0], atteso[:-1]) and not letto[0].any()
    assert atteso.any() and not atteso[49:].all()


def test_entries_only_in_the_turtle_are_a_subset() -> None:
    candele = _candele_lunghe(giorni=400)
    giornaliere = resample_klines(candele, "1d")
    for verso in bb.VERSI:
        tutti = bb.esegui(bb.Configurazione(controlli=0, verso=verso), candele, giornaliere)
        solo = bb.esegui(bb.Configurazione(controlli=0, verso=verso, solo_in_turtle=True), candele, giornaliere)
        t = solo.trade[solo.trade["variante"] == "atr_g"]
        assert len(t) and solo.curve["turtle"].to_numpy()[t["barra_entrata"]].all()
        assert len(t) < (tutti.trade["variante"] == "atr_g").sum()
    with pytest.raises(ValueError):
        bb.Configurazione(solo_in_turtle=True, turtle=False)
    with pytest.raises(ValueError):
        bb.Configurazione(gate_veloce=200, gate_media=100)


def test_the_page_starts_atr_bands_from_the_tested_baseline_at_15m() -> None:
    """User, 2026-12-07: the page shows the strategy the batch backtest measures, not the tuned values."""
    v, cfg = panels.valori_predefiniti(config.ATR_BANDS_STRATEGY, "15m"), bb.Configurazione()
    assert (
        (v["EMA_SHORT"], v["KAMA_POW1"], v["KAMA_POW2"], v["ATR_WINDOW"], v["ATR_MULTIPLIER"])
        == (
            cfg.kama_window,
            cfg.kama_pow1,
            cfg.kama_pow2,
            cfg.atr_window,
            cfg.atr_multiplier,
        )
        == (96, 2, 30, 32, 3.0)
    )
    assert panels.valori_predefiniti(config.ATR_BANDS_STRATEGY, "1h")["EMA_SHORT"] != 96  # untested: tuned values
