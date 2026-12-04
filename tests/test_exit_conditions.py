"""The candidate defensive exits: are they causal, and do they fire where they claim to?

The test that matters here is the first one. A condition read during a trade must give the same
answer on candles truncated inside that trade as it does on the whole history, and the cut has to
fall **inside** a trade: a cut between trades passes even with a look-ahead, which is how the same
mistake was first written for `mtf` (`.claude/docs/atr-bands-exits.md` §5.3, and `mtf.py`'s own
docstring). The rest pin each condition to the sentence that describes it, because a condition that
fires a bar late is not the condition that was screened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import exit_conditions as ec
from cryptofarm.trading import trade_book
from cryptofarm.trading.indicators import add_technical_indicator

BASE = dict(ema_window=96, atr_window=32, atr_multiplier=3.0)
ARGOMENTI = dict(kama_window=96, kama_pow1=2, kama_pow2=30, atr_window=32, atr_multiplier=3.0)


def _candele(rows: int = 4000, seed: int = 7, vol: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    path = 100 * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(12), rows * 12))).reshape(rows, 12)
    open_ = np.r_[100.0, path[:-1, -1]]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(path.max(axis=1), open_),
            "Low": np.minimum(path.min(axis=1), open_),
            "Close": path[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="15min", name="Open time"),
    )


def _libro(candele: pd.DataFrame) -> trade_book.TradeBook:
    frame = add_technical_indicator(candele, con_psar=False, **BASE)
    return trade_book.costruisci(frame, esecuzione="precedente", **ARGOMENTI)


def _contesto(libro: trade_book.TradeBook) -> ec.Contesto:
    return ec.Contesto(rif=libro.rif, atr_multiplier=BASE["atr_multiplier"])


CELLE = [(c, p) for c in ec.CONDIZIONI for p in c.celle()]
NOMI = [f"{c.nome}-{p}" for c, p in CELLE]


# ---------------------------------------------------------------------------------------------
# Causality, cutting inside a trade
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("cond", "parametri"), CELLE, ids=NOMI)
def test_a_condition_cut_inside_a_trade_says_the_same_thing(cond: ec.Condizione, parametri: dict) -> None:
    candele = _candele()
    intero = _libro(candele)
    # A trade long enough that cutting in the middle of it leaves bars on both sides.
    lunghi = intero.trades[intero.trades["barre"] >= 60]
    assert len(lunghi), "no trade long enough: the test would prove nothing"
    riga = lunghi.iloc[len(lunghi) // 2]
    b, x = int(riga["barra_entrata"]), int(riga["barra_uscita"])
    taglio = b + (x - b) // 2

    gamba = trade_book.Gamba(b, float(riga["prezzo_entrata"]), float(riga["atr0"]), x)
    pieno = np.asarray(cond.valuta(_contesto(intero), gamba, **parametri), dtype=bool)
    troncato_libro = _libro(candele.iloc[: taglio + 1])
    aperta = troncato_libro.trades[troncato_libro.trades["barra_entrata"] == b]
    assert len(aperta) == 1, "the truncated history must still hold the same trade, still open"
    riga_t = aperta.iloc[0]
    assert int(riga_t["barra_uscita"]) == taglio, "the open trade must end at the cut"
    parziale = np.asarray(
        cond.valuta(
            _contesto(troncato_libro),
            trade_book.Gamba(b, float(riga_t["prezzo_entrata"]), float(riga_t["atr0"]), taglio),
            **parametri,
        ),
        dtype=bool,
    )
    assert np.array_equal(parziale, pieno[: len(parziale)]), f"{cond.nome} reads past the cut"


def test_the_cut_really_falls_inside_a_trade() -> None:
    """Guard on the guard above: a cut between trades passes even with a look-ahead."""
    intero = _libro(_candele())
    lunghi = intero.trades[intero.trades["barre"] >= 60]
    riga = lunghi.iloc[len(lunghi) // 2]
    b, x = int(riga["barra_entrata"]), int(riga["barra_uscita"])
    assert b < b + (x - b) // 2 < x


# ---------------------------------------------------------------------------------------------
# Each condition against its own sentence
# ---------------------------------------------------------------------------------------------


def _finta(n: int = 40) -> tuple[ec.Contesto, trade_book.Gamba]:
    """A hand-built frame, so a condition's firing bar can be asserted exactly."""
    indice = pd.date_range("2024-01-01", periods=n, freq="15min", name="Open time")
    chiusura = np.full(n, 100.0)
    rif = trade_book.Riferimenti(
        apertura=chiusura.copy(),
        massimo=chiusura.copy(),
        minimo=chiusura.copy(),
        chiusura=chiusura,
        kama=np.full(n, 100.0),
        atr=np.full(n, 1.0),
        inferiore=np.full(n, 97.0),
        superiore=np.full(n, 103.0),
        indice=indice,
    )
    return ec.Contesto(rif=rif, atr_multiplier=3.0), trade_book.Gamba(entrata=5, prezzo=100.0, atr0=1.0, ultima=n - 1)


def test_c1_fires_on_the_nth_consecutive_close_under_the_band() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[10:16] = 96.0  # six closes under the lower band of 97
    acceso = ec.c1(ctx, gamba, n=4)
    barre = gamba.barre
    assert list(barre[acceso]) == [13, 14, 15], "fires on the 4th of the run and stays while it lasts"
    assert not ec.c1(ctx, gamba, n=7).any()


def test_c1b_counts_closes_in_a_window_instead_of_a_run() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[[10, 12, 14, 16]] = 96.0  # four, never two in a row
    assert not ec.c1(ctx, gamba, n=2).any()
    assert ec.c1b(ctx, gamba, n=3, m=8).any()


def test_c2b_fires_at_the_depth_it_was_given_in_atr0_units() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[20] = 96.5  # 3.5 ATR0 below the entry of 100
    assert list(gamba.barre[ec.c2b(ctx, gamba, profondita=3.0)]) == [20]
    assert not ec.c2b(ctx, gamba, profondita=4.0).any()


def test_c3_fires_when_the_upper_band_drops_below_the_entry_plus_the_round_trip() -> None:
    ctx, gamba = _finta()
    ctx.rif.superiore[25:] = 100.02  # the entry is 100 and the maker round trip is 0.04%
    assert list(gamba.barre[ec.c3(ctx, gamba, margine_bp=0.0)]) == list(range(25, 40))
    ctx.rif.superiore[25:] = 100.06
    assert not ec.c3(ctx, gamba, margine_bp=0.0).any()


def test_c4_fires_at_the_bar_limit_or_never() -> None:
    ctx, gamba = _finta()
    # Flat at the entry: KAMA is never touched from below and nothing is gained.
    ctx.rif.massimo[:] = 99.0
    ctx.rif.kama[:] = 100.0
    acceso = ec.c4(ctx, gamba, bar_limite=10, guadagno_atr=1.0)
    assert gamba.barre[acceso][0] == gamba.entrata + 10
    # Touch KAMA before the limit and it never fires.
    ctx.rif.massimo[8] = 101.0
    assert not ec.c4(ctx, gamba, bar_limite=10, guadagno_atr=1.0).any()


def test_c7_needs_both_the_volatility_and_being_under_water() -> None:
    ctx, gamba = _finta()
    ctx.rif.atr[20] = 3.0  # three times ATR0, but the price is at the entry
    assert not ec.c7(ctx, gamba, rapporto=2.0).any()
    ctx.rif.chiusura[20] = 99.0
    assert list(gamba.barre[ec.c7(ctx, gamba, rapporto=2.0)]) == [20]


def test_c9_arms_on_closed_bars_only_and_then_rests_at_the_entry() -> None:
    # The entry sits below the flat price, which is the only case C9 is about: the trade went up
    # and came back. With the entry *at* the flat price its stop would be touched on every bar.
    ctx, _ = _finta()
    gamba = trade_book.Gamba(entrata=5, prezzo=99.0, atr0=1.0, ultima=39)
    ctx.rif.massimo[15] = 101.5  # +2.5 ATR0 over the entry
    ctx.rif.minimo[15] = 98.0  # the same bar dips under the entry: it must NOT count, it is not closed
    assert not ec.c9(ctx, gamba, guadagno_atr=2.0)[gamba.barre == 15][0]
    ctx.rif.minimo[16] = 98.0
    assert list(gamba.barre[ec.c9(ctx, gamba, guadagno_atr=2.0)]) == [16]
    livelli = ec.c9_livello(ctx, gamba, guadagno_atr=2.0)
    assert (livelli == gamba.prezzo).all()


def test_c9b_lowers_the_target_to_the_previous_bars_kama() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[6:] = 99.0  # under water from the bar after the entry (the entry is 100)
    ctx.rif.massimo[6:] = 99.0
    ctx.rif.massimo[20] = 100.5  # a bounce that reaches KAMA
    acceso = ec.c9b(ctx, gamba, bar_limite=10)
    assert list(gamba.barre[acceso]) == [20]
    assert ec.c9b_livello(ctx, gamba, bar_limite=10)[gamba.barre == 20][0] == ctx.rif.kama[19]


def test_c9b_does_not_fire_on_a_trade_that_was_never_under_water() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[6:] = 101.0
    ctx.rif.massimo[6:] = 101.0
    assert not ec.c9b(ctx, gamba, bar_limite=10).any()


# ---------------------------------------------------------------------------------------------
# The exit windows and the fee each order kind pays
# ---------------------------------------------------------------------------------------------


def test_a_market_exit_leaves_at_the_next_open_and_pays_the_taker_fee() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[20] = 96.5
    ctx.rif.apertura[21] = 96.2
    acc = ec.prima_accensione(ec.PER_NOME["C2b"], ctx, gamba, profondita=3.0)
    assert (acc.barra_segnale, acc.barra_uscita, acc.prezzo) == (20, 21, 96.2)
    assert acc.commissione == ctx.commissione_taker


def test_a_stop_fills_at_its_level_or_at_the_open_when_the_bar_gaps_through_it() -> None:
    ctx, gamba = _finta()
    ctx.rif.massimo[15] = 103.0
    ctx.rif.minimo[16] = 99.0
    acc = ec.prima_accensione(ec.PER_NOME["C9"], ctx, gamba, guadagno_atr=2.0)
    assert (acc.barra_uscita, acc.prezzo) == (16, 100.0)
    assert acc.commissione == pytest.approx(ctx.commissione_taker + ctx.slippaggio)
    ctx.rif.apertura[16] = 98.0  # opens already below the stop
    acc = ec.prima_accensione(ec.PER_NOME["C9"], ctx, gamba, guadagno_atr=2.0)
    assert acc.prezzo == 98.0


def test_a_lowered_target_is_a_limit_order_and_pays_the_maker_fee() -> None:
    ctx, gamba = _finta()
    ctx.rif.chiusura[6:] = 99.0
    ctx.rif.massimo[6:] = 99.0
    ctx.rif.massimo[20] = 100.5
    acc = ec.prima_accensione(ec.PER_NOME["C9b"], ctx, gamba, bar_limite=10)
    assert acc.barra_uscita == 20
    assert acc.commissione == ctx.commissione_maker


def test_a_market_or_stop_exit_never_pre_empts_the_target_on_its_own_bar() -> None:
    """Inside the baseline's exit bar both the stop below and the target above are reachable, and
    their order is unknown: letting the stop win there would record a coin flip as a saving."""
    ctx, _ = _finta()
    gamba = trade_book.Gamba(entrata=5, prezzo=99.0, atr0=1.0, ultima=20)
    ctx.rif.chiusura[20] = 90.0  # the condition is true exactly on the baseline's exit bar
    ctx.rif.massimo[15] = 101.5  # +2.5 ATR0 over the entry: arms the break-even stop
    ctx.rif.minimo[20] = 90.0
    assert ec.prima_accensione(ec.PER_NOME["C2b"], ctx, gamba, profondita=3.0) is None
    assert ec.prima_accensione(ec.PER_NOME["C9"], ctx, gamba, guadagno_atr=2.0) is None
    # A limit below the upper band does fill first on the way up, so it is allowed there.
    ctx.rif.chiusura[6:21] = 98.0  # under water against the entry of 99
    ctx.rif.massimo[6:21] = 98.0
    ctx.rif.massimo[20] = 100.5
    assert ec.prima_accensione(ec.PER_NOME["C9b"], ctx, gamba, bar_limite=10).barra_uscita == 20


def test_an_exit_always_leaves_no_later_than_the_baseline_would() -> None:
    libro = _libro(_candele())
    ctx = _contesto(libro)
    for cond, parametri in CELLE:
        for j in range(0, len(libro.trades), 7):
            gamba = libro.gamba(j)
            acc = ec.prima_accensione(cond, ctx, gamba, **parametri)
            if acc is not None:
                assert gamba.entrata < acc.barra_uscita <= gamba.ultima, f"{cond.nome} {parametri}"


def test_a_level_exit_must_declare_a_level() -> None:
    with pytest.raises(ValueError, match="level exit"):
        ec.Condizione("X", {}, lambda ctx, gamba: np.zeros(0, dtype=bool), uscita="stop")
    with pytest.raises(ValueError, match="level exit"):
        ec.Condizione("X", {}, lambda ctx, gamba: np.zeros(0, dtype=bool), livello=lambda ctx, gamba: np.zeros(0))


# ---------------------------------------------------------------------------------------------
# G, the gate
# ---------------------------------------------------------------------------------------------


def _giornaliere(n: int = 400, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.03, n)))
    return pd.DataFrame({"Close": close}, index=pd.date_range("2024-01-01", periods=n, freq="1D", name="Open time"))


def test_the_gate_is_off_before_its_mean_exists() -> None:
    giorni = _giornaliere()
    quarti = pd.date_range("2024-01-01", periods=120 * 96, freq="15min")
    acceso = ec.gate_orso(quarti, giorni, media=100)
    # The 100-day mean's first value closes at the end of day 100, available from day 101.
    assert not acceso[: 100 * 96].any()
    assert acceso[100 * 96 :].any()


def test_the_gate_never_reads_a_daily_bar_that_is_still_forming() -> None:
    """The `mtf` test, on the gate: cut inside a day and the answers up to the cut must not move."""
    giorni = _giornaliere()
    quarti = pd.date_range("2024-01-01", periods=300 * 96, freq="15min")
    pieno = ec.gate_orso(quarti, giorni, media=100)
    # Drop the second half of day 200 onwards: every decision before it must be unchanged.
    taglio = 200 * 96 + 50
    troncate = giorni.iloc[:200]  # day 200's own bar does not exist yet
    parziale = ec.gate_orso(quarti[:taglio], troncate, media=100)
    assert np.array_equal(parziale, pieno[:taglio])


def test_an_intrabar_entry_on_the_days_last_bar_does_not_see_that_days_close() -> None:
    """The band executions fill inside the bar: at 23:45 the daily close is still the future."""
    giorni = _giornaliere()
    giorni.iloc[198, 0] = 1e-3  # day 198 closes far under its mean: closed
    giorni.iloc[199, 0] = 1e9  # day 199 closes far above it: open
    quarti = pd.date_range("2024-01-01", periods=201 * 96, freq="15min")
    acceso = ec.gate_orso(quarti, giorni, media=100)
    ultima_del_199 = 200 * 96 - 1  # opens at 23:45 of day 199, before day 199 has closed
    assert not acceso[ultima_del_199]
    assert acceso[ultima_del_199 + 1]


def test_the_hysteresis_asks_for_consecutive_closes_above_the_mean() -> None:
    giorni = _giornaliere()
    quarti = pd.date_range("2024-01-01", periods=300 * 96, freq="15min")
    piano = ec.gate_orso(quarti, giorni, media=100, isteresi=1)
    severo = ec.gate_orso(quarti, giorni, media=100, isteresi=3)
    assert severo.sum() < piano.sum()
    assert not (severo & ~piano).any()
