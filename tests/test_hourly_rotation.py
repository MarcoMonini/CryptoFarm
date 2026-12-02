"""`trading/hourly_rotation`: the rules of the hourly rotation, bar by bar, and no look-ahead.

Specification: `.claude/docs/hourly-rotation.md`."""

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import hourly_rotation as hr


def _universo(giorni: int = 200, seme: int = 5, derive: dict | None = None) -> dict[str, pd.DataFrame]:
    """Eight hourly random walks with different drifts, so the ranking has something to rank."""
    rng = np.random.default_rng(seme)
    n = giorni * 24
    indice = pd.date_range("2024-01-01", periods=n, freq="1h", name="Open time")
    derive = derive or {a: 0.00002 * (i - 3) for i, a in enumerate(hr.UNIVERSO_PREDEFINITO)}
    candele = {}
    for asset in hr.UNIVERSO_PREDEFINITO:
        close = 100 * np.exp(np.cumsum(derive[asset] + rng.normal(0, 0.006, n)))
        open_ = np.r_[close[0], close[:-1]]
        spread = np.abs(rng.normal(0, 0.003, n)) * close
        candele[asset] = pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) + spread,
                "Low": np.minimum(open_, close) - spread,
                "Close": close,
                "Volume": rng.uniform(100, 1000, n),
            },
            index=indice,
        )
    return candele


def _giornaliere(candele: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    regola = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return {a: f.resample("1D").agg(regola).dropna() for a, f in candele.items()}


# --- universe and parameters ---------------------------------------------------------------------


def test_the_default_universe_is_the_agreed_one():
    assert hr.UNIVERSO_PREDEFINITO == ("BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "LINK", "UNI")
    assert "AVAX" in hr.CANDIDATI and "AVAX" not in hr.UNIVERSO_PREDEFINITO
    assert hr.simboli(("BTC", "UNI")) == ["BTCUSDT", "UNIUSDT"]


def test_the_universe_rules():
    with pytest.raises(ValueError, match="meme"):
        hr.valida_universo(("BTC", "DOGE"))
    with pytest.raises(ValueError, match="candidati"):
        hr.valida_universo(("BTC", "PEPE"))
    with pytest.raises(ValueError, match="al massimo"):
        hr.valida_universo(hr.CANDIDATI[:11])
    assert hr.valida_universo(("BTC", "ETH", "BTC")) == ("BTC", "ETH")


def test_parameters_defaults_and_guards():
    p = hr.Parametri()
    assert (p.k, p.m, p.regime_sma, p.fee) == (3, 5, 100, 0.02)
    assert p.tenuta_minima_attiva is False  # the user's choice: a checkbox, off by default
    with pytest.raises(ValueError):
        hr.Parametri(k=3, m=2)
    with pytest.raises(ValueError):
        hr.Parametri(esecuzione="limit")
    assert set(hr.pesi(p)) == set(hr.COMPONENTI)
    assert set(hr.pesi(p.con(peso_volume=0))) == set(hr.COMPONENTI) - {"volume"}


# --- ranking ----------------------------------------------------------------------------------------


def test_percentile_ranks_ignore_scale_and_missing_assets():
    valori = pd.DataFrame({"A": [1.0, 3.0], "B": [2.0, np.nan], "C": [3.0, 1.0]})
    ranghi = hr.ranghi_percentili(valori)
    pd.testing.assert_frame_equal(ranghi, hr.ranghi_percentili(valori * 1000 - 7))
    assert ranghi.loc[0].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert np.isnan(ranghi.loc[1, "B"]) and ranghi.loc[1].max() == 1.0


def test_the_score_is_the_weighted_mean_of_ranks_and_needs_every_component():
    comp = {nome: pd.DataFrame({"A": [1.0, 1.0], "B": [2.0, np.nan]}) for nome in hr.COMPONENTI}
    p = hr.Parametri()
    punti = hr.punteggio(comp, p)
    assert punti.loc[0, "B"] == pytest.approx(1.0) and punti.loc[0, "A"] == pytest.approx(0.5)
    assert np.isnan(punti.loc[1, "B"])  # one component missing: not ranked
    with pytest.raises(ValueError):
        hr.punteggio(comp, p.con(**{c.campo_peso: 0.0 for c in hr.COMPONENTI.values()}))


# --- one bar's decision -------------------------------------------------------------------------------


def _decidi(tenuti, rango, idoneo=None, regime=True, stop=None, **kw):
    idoneo = idoneo if idoneo is not None else {a: True for a in rango}
    return hr.decidi(tenuti, rango, idoneo, regime, stop or {}, hr.Parametri(**kw))


def test_the_buffer_keeps_ranks_between_k_and_m():
    rango = {"A": 1, "B": 4, "C": 6, "D": 2, "E": 3}
    uscite, ingressi = _decidi({"B": 10, "C": 10}, rango)
    assert uscite == {"C": "rank"}  # B at rank 4 stays (k=3 < 4 <= m=5)
    assert ingressi == ["A", "D"]  # two free slots once C leaves, filled in rank order, E (rank 3) waits


def test_the_minimum_hold_applies_only_when_switched_on():
    rango = {"A": 1, "C": 6}
    assert _decidi({"C": 1}, rango)[0] == {"C": "rank"}
    assert _decidi({"C": 1}, rango, tenuta_minima_attiva=True, tenuta_minima=3)[0] == {}
    assert _decidi({"C": 3}, rango, tenuta_minima_attiva=True, tenuta_minima=3)[0] == {"C": "rank"}
    # Ineligibility is a risk rule: it exits even inside the minimum hold.
    uscite, _ = _decidi({"C": 1}, rango, idoneo={"A": True, "C": False}, tenuta_minima_attiva=True)
    assert uscite == {"C": "ineligible"}


def test_regime_off_exits_everything_and_enters_nothing():
    uscite, ingressi = _decidi({"A": 5, "B": 5}, {"A": 1, "B": 2, "C": 3}, regime=False)
    assert uscite == {"A": "regime", "B": "regime"} and ingressi == []


def test_entries_need_rank_within_k_and_eligibility():
    rango = {"A": 1, "B": 2, "C": 3, "D": 4}
    _, ingressi = _decidi({}, rango, idoneo={"A": False, "B": True, "C": True, "D": True})
    assert ingressi == ["B", "C"]  # A not eligible, D outside k even with a free slot


def test_stop_exits_with_its_reason():
    uscite, _ = _decidi({"A": 5}, {"A": 1}, stop={"A": True})
    assert uscite == {"A": "stop"}


# --- regime --------------------------------------------------------------------------------------------


def test_regime_reads_only_closed_daily_bars():
    giorni = pd.date_range("2024-01-01", periods=120, freq="1D")
    close = np.r_[np.linspace(100, 200, 110), np.linspace(200, 50, 10)]
    giornaliere = {"BTC": pd.DataFrame({"Close": close}, index=giorni)}
    ore = pd.date_range("2024-01-01", periods=120 * 24, freq="1h")
    acceso = hr.regime(giornaliere, ore, hr.Parametri(regime_sma=100))
    assert not acceso.loc[:"2024-04-09 22:00"].any()  # the 100-day mean does not exist yet
    # Day 100 (index 99) closes at 00:00 of day 101: the decision at the close of 23:00 sees it.
    assert acceso.loc["2024-04-09 23:00"]
    assert not acceso.loc["2024-04-09 22:00"]
    assert hr.regime(giornaliere, ore, hr.Parametri(regime_attivo=False)).all()


# --- the whole pipeline -----------------------------------------------------------------------------------


VARIANTI = {
    "default": {},
    "stop": {"stop_atr": 2.0},
    "taker": {"esecuzione": "taker"},
    "breadth": {"ampiezza_attiva": True},
    "min_hold": {"tenuta_minima_attiva": True},
}


@pytest.mark.parametrize("variante", sorted(VARIANTI))
def test_no_decision_reads_a_later_bar(variante):
    """Cut the candles at an hour inside a day: everything up to that hour must be unchanged."""
    p = hr.Parametri(**VARIANTI[variante])
    candele = _universo()
    giornaliere = _giornaliere(candele)
    intero = hr.ruota(candele, giornaliere, p)
    taglio = pd.Timestamp("2024-06-10 13:00")
    corte = {a: f.loc[:taglio] for a, f in candele.items()}
    # The live daily view at 13:00 includes today's unfinished bar: alignment must not use it.
    corto = hr.ruota(corte, _giornaliere(corte), p)
    comune = corto.punteggio.index
    pd.testing.assert_frame_equal(intero.punteggio.loc[comune], corto.punteggio)
    pd.testing.assert_frame_equal(intero.rango.loc[comune], corto.rango)
    pd.testing.assert_frame_equal(intero.idoneita.loc[comune], corto.idoneita)
    pd.testing.assert_series_equal(intero.regime.loc[comune], corto.regime)
    fine = comune[-2]  # the last bar's maker orders cannot execute in the cut run
    chiuse = lambda e: e.operazioni[(e.operazioni["motivo"] != "open") & (e.operazioni["uscita"] < fine)]  # noqa: E731
    pd.testing.assert_frame_equal(chiuse(intero).reset_index(drop=True), chiuse(corto).reset_index(drop=True))
    pd.testing.assert_series_equal(intero.equity.loc[: comune[-3]], corto.equity.loc[: comune[-3]])


def test_capital_accounting_reconciles():
    candele = _universo()
    for esecuzione in ("taker", "maker"):
        esito = hr.ruota(candele, _giornaliere(candele), hr.Parametri(esecuzione=esecuzione))
        assert (esito.slot_usati <= 3).all()
        ops = esito.operazioni
        chiuse, aperte = ops[ops["motivo"] != "open"], ops[ops["motivo"] == "open"]
        assert len(chiuse) > 0, esecuzione
        ultimo = {a: f["Close"].iloc[-1] for a, f in candele.items()}
        valore_aperte = sum(
            r.quantita * ultimo[r.asset] - (r.quantita * r.prezzo_ingresso + r.commissioni) for r in aperte.itertuples()
        )
        assert esito.equity.iloc[-1] == pytest.approx(100.0 + chiuse["netto"].sum() + valore_aperte, rel=1e-9)
        assert set(chiuse["motivo"]) <= {"rank", "ineligible", "regime", "stop"}


def test_a_bear_market_never_trades():
    derive = {a: -0.001 for a in hr.UNIVERSO_PREDEFINITO}  # about -2.4% a day, well beyond the noise
    candele = _universo(derive=derive)
    esito = hr.ruota(candele, _giornaliere(candele))
    assert len(esito.operazioni) == 0
    assert (esito.equity == 100.0).all()


def test_maker_entries_fill_only_when_the_next_bar_trades_through():
    indice = pd.date_range("2024-01-01", periods=4, freq="1h")
    frame = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": [99.0, 100.5, 99.0, 99.0], "Close": 100.0, "Volume": 1.0}, index=indice
    )
    candele = {"BTC": frame}
    punti = pd.DataFrame({"BTC": [1.0, 1.0, 1.0, 1.0]}, index=indice)
    rango = pd.DataFrame({"BTC": [1.0, 1.0, 1.0, 1.0]}, index=indice)
    idonei = pd.DataFrame({"BTC": [True, True, True, True]}, index=indice)
    acceso = pd.Series(True, index=indice)
    p = hr.Parametri(k=1, m=1)
    esito = hr.simula(candele, punti, rango, idonei, acceso, p)
    # Decided at bar 0, bar 1's low 100.5 does not trade through 100: missed. Decided again at
    # bar 1, bar 2's low 99 does: filled at bar 2 at 100.
    assert esito.conteggi["ingressi_mancati"] == 1 and esito.conteggi["ingressi_maker"] == 1
    assert esito.operazioni["ingresso"].tolist() == [indice[2]]
    assert esito.operazioni["prezzo_ingresso"].tolist() == [100.0]


def test_statistics_and_references():
    candele = _universo()
    esito = hr.ruota(candele, _giornaliere(candele))
    stats = hr.statistiche(esito)
    assert stats["operazioni"] == int((esito.operazioni["motivo"] != "open").sum())
    assert 0 <= stats["esposizione_%"] <= 100 and 0 <= stats["win_rate_%"] <= 100
    assert stats["rendimento_%"] == pytest.approx(esito.equity.iloc[-1] - 100.0)
    rif = hr.riferimenti(candele)
    assert set(rif) == {"universo a peso uguale", "BTC tenuto"}
    assert rif["universo a peso uguale"].iloc[0] == pytest.approx(100.0)


def test_the_stop_fires_on_its_own_rule():
    candele = _universo()
    esito = hr.ruota(candele, _giornaliere(candele), hr.Parametri(stop_atr=1.0, esecuzione="taker"))
    stop = esito.operazioni[esito.operazioni["motivo"] == "stop"]
    assert len(stop) > 0
    # Each stop exit closed below the level known one bar earlier: the highest close since entry
    # (up to the bar before) minus one ATR of the bar before.
    for r in stop.itertuples():
        f = candele[r.asset]
        t = f.index.get_loc(r.uscita)
        entrata = f.index.get_loc(r.ingresso)
        atr = hr._atr_allineato(f, f.index, 14)
        massimo = max(r.prezzo_ingresso, f["Close"].iloc[entrata:t].max())
        assert f["Close"].iloc[t] < massimo - 1.0 * atr[t - 1]


def test_btc_as_a_reference_only_is_never_bought():
    candele = _universo()
    giornaliere = _giornaliere(candele)
    senza_btc = {a: f for a, f in candele.items() if a != "BTC"}
    esito = hr.ruota(senza_btc, giornaliere, riferimento=candele["BTC"])
    assert "BTC" not in set(esito.operazioni["asset"]) and "BTC" not in esito.punteggio.columns
    assert esito.punteggio.notna().any().any()  # C2 still has its reference


def test_the_warm_up_covers_every_component():
    candele = _universo(giorni=60)
    p = hr.Parametri()
    punti = hr.punteggio(hr.componenti(candele, p), p)
    primo = punti.notna().any(axis=1).idxmax()
    assert candele["BTC"].index.get_loc(primo) <= hr.riscaldamento(p)


def test_the_component_ranks_explain_the_score():
    candele = _universo()
    esito = hr.ruota(candele, _giornaliere(candele))
    assert set(esito.ranghi_componenti) == set(hr.COMPONENTI)
    media = sum(esito.ranghi_componenti.values()) / len(hr.COMPONENTI)
    pd.testing.assert_frame_equal(media, esito.punteggio, check_names=False)


def test_the_view_window_by_hours_or_by_dates():
    from cryptofarm.trading.rotation_view import Finestra

    adesso = pd.Timestamp("2026-12-02 10:30")
    assert Finestra(ore=48).limiti(adesso) == (adesso - pd.Timedelta(hours=48), adesso)
    per_date = Finestra(ore=None, inizio=pd.Timestamp("2025-01-01"), fine=pd.Timestamp("2025-03-31"))
    assert per_date.per_date and per_date.limiti(adesso) == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"))
    # A period ending today stops now, not at tomorrow's midnight.
    oggi = Finestra(ore=None, inizio=pd.Timestamp("2026-11-01"), fine=pd.Timestamp("2026-12-02"))
    assert oggi.limiti(adesso)[1] == adesso


def test_the_store_loader_slices_by_dates(monkeypatch):
    from cryptofarm.data import klines
    from cryptofarm.trading import rotation_view

    candele = _universo(giorni=30)
    monkeypatch.setattr(klines, "load_klines", lambda simbolo, interval: candele[simbolo.replace("USDT", "")])
    per_date, errori = rotation_view._dallo_store.__wrapped__(
        ("BTCUSDT", "ETHUSDT"), "1h", 0, "2024-01-10 00:00:00", "2024-01-12 00:00:00"
    )
    assert not errori
    assert per_date["BTCUSDT"].index[0] == pd.Timestamp("2024-01-10")
    assert per_date["BTCUSDT"].index[-1] == pd.Timestamp("2024-01-11 23:00")
    fuori, errori = rotation_view._dallo_store.__wrapped__(("BTCUSDT",), "1h", 0, "2030-01-01", "2030-02-01")
    assert not fuori and "BTCUSDT" in errori


def test_the_universe_loader_stops_at_the_first_ban(monkeypatch):
    """Binance lengthens a ban at every request made during it: one refusal stops the whole batch,
    and the exception (unlike a returned error) is not kept by `st.cache_data`."""
    from cryptofarm.trading import market_data

    class Rifiuto(Exception):
        code = -1003

    chiesti = []

    class Finto:
        @staticmethod
        def __wrapped__(simbolo, interval, ore):
            chiesti.append(simbolo)
            raise Rifiuto("Way too much request weight used; IP banned until 1796219698234.")

    monkeypatch.setattr(market_data, "get_market_data", Finto)
    with pytest.raises(market_data.LimiteRichieste) as blocco:
        market_data.get_universe_data.__wrapped__(("BTCUSDT", "ETHUSDT", "SOLUSDT"), "1h", 24)
    assert chiesti == ["BTCUSDT"]
    assert blocco.value.fino_a == pd.Timestamp(1796219698234, unit="ms", tz="UTC")


def test_a_symbol_error_that_is_not_a_ban_is_collected(monkeypatch):
    from cryptofarm.trading import market_data

    class Finto:
        @staticmethod
        def __wrapped__(simbolo, interval, ore):
            if simbolo == "XXXUSDC":
                raise ValueError("Invalid symbol")
            return _universo(giorni=2)["BTC"], 48

    monkeypatch.setattr(market_data, "get_market_data", Finto)
    candele, errori = market_data.get_universe_data.__wrapped__(("BTCUSDC", "XXXUSDC"), "1h", 48)
    assert set(candele) == {"BTCUSDC"} and "Invalid symbol" in errori["XXXUSDC"]
