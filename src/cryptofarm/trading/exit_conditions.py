"""The candidate defensive exits of «ATR Bands», as a registry that can be screened.

`.claude/docs/atr-bands-exits.md` §3 lists eleven conditions and a gate; this module is them, in
the shape §5.3 asked for. The question each answers is the same: the strategy has no stop, so every
trade eventually exits at the upper band, and a loser is a trade whose band came down below the
entry before the price reached it. A condition has to see that **earlier than the band would**, and
almost never on a winner.

Three things hold for all of them.

- **Causal, read on closed bars, from the bar after the entry.** A condition evaluated on candles
  truncated at bar `t` must give the same answers up to `t` as on the whole history: that is the
  test that matters, and it is parameterised over every condition here.
- **ATR₀ is frozen at entry.** A condition that normalises by the *current* ATR goes blind exactly
  in a crash, where the ATR explodes and brings a far-away price back "inside" the bands (§1,
  shape 1). Both readings are in the registry — C2a moving, C2b frozen — so the comparison is
  measured instead of argued.
- **How it leaves decides what it pays.** Three kinds, because the fee follows the order type
  (§4.1, §8 item 3): a condition read on a close exits with a market order at the next open
  (`prossima_apertura`, taker); a level known in advance rests as a stop below the price
  (`stop`, taker plus slippage); and a *lowered target* rests as a limit above it (`limite`,
  maker). The design had only the first two and called C9b a stop; selling at KAMA on a bounce is
  a limit order and pays the maker fee, which is the difference between a saving and a cost on a
  rule that fires hundreds of times.

The window of bars on which each kind may fire is in `prima_accensione`, and it is the one place
where this module touches the baseline's own exit: a defensive exit only counts if it gets the
trade out *earlier* than the upper band would have.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cryptofarm.data.klines import load_klines
from cryptofarm.trading.mtf import align_to_lower
from cryptofarm.trading.pnl import FEE_PERCENT, TAKER_FEE_PERCENT
from cryptofarm.trading.trade_book import SLIPPAGGIO_PERCENT, Gamba, Riferimenti

USCITE = ("prossima_apertura", "stop", "limite")


@dataclass
class Contesto:
    """What a condition may read besides the frame: the strategy's multiplier and the derived series.

    The derived columns (the efficiency ratio, KAMA's slope) are cached per window because the grids
    move one parameter at a time, the same reason `_ColumnCache` exists in `scripts/strategy_sweep`.
    They are **not** put into the frame: the frame is what `add_technical_indicator` produces and the
    page shares it.
    """

    rif: Riferimenti
    atr_multiplier: float
    commissione_maker: float = FEE_PERCENT
    commissione_taker: float = TAKER_FEE_PERCENT
    slippaggio: float = SLIPPAGGIO_PERCENT
    _cache: dict = field(default_factory=dict, repr=False)

    def er(self, n: int) -> np.ndarray:
        """Kaufman's efficiency ratio over `n` bars: |net move| / sum of the bar-by-bar moves.

        Zero in a perfectly choppy market, one in a straight line. It is the same quantity inside
        KAMA, so reading it during a trade costs nothing and says whether the "mean" the trade is
        reverting to is itself sliding away (§3, C6).
        """
        chiave = ("er", n)
        if chiave not in self._cache:
            c = self.rif.chiusura
            passi = np.abs(np.diff(c, prepend=c[:1]))
            somma = pd.Series(passi).rolling(n).sum().to_numpy()
            netto = np.full(len(c), np.nan)
            netto[n:] = np.abs(c[n:] - c[:-n])
            with np.errstate(invalid="ignore", divide="ignore"):
                self._cache[chiave] = np.where(somma > 0, netto / somma, 0.0)
        return self._cache[chiave]

    def pendenza_kama(self, s: int) -> np.ndarray:
        """KAMA's change over `s` bars, in price. Normalised by the ATR where it is used."""
        chiave = ("pendenza", s)
        if chiave not in self._cache:
            k = self.rif.kama
            pendenza = np.full(len(k), np.nan)
            pendenza[s:] = k[s:] - k[:-s]
            self._cache[chiave] = pendenza
        return self._cache[chiave]


@dataclass(frozen=True)
class Condizione:
    """One candidate exit: how it is evaluated over a leg's bars, and how it leaves the market."""

    nome: str
    griglia: dict[str, list]
    valuta: Callable[..., np.ndarray]
    uscita: str = "prossima_apertura"
    livello: Callable[..., np.ndarray] | None = None
    descrizione: str = ""

    def __post_init__(self) -> None:
        if self.uscita not in USCITE:
            raise ValueError(f"uscita must be one of {USCITE}, not {self.uscita!r}")
        if (self.uscita != "prossima_apertura") != (self.livello is not None):
            raise ValueError(f"{self.nome}: a level exit needs `livello`, and only a level exit does")

    def celle(self) -> list[dict]:
        """Every combination of the grid, as keyword dictionaries. One empty dict when there is none."""
        if not self.griglia:
            return [{}]
        chiavi = list(self.griglia)
        out = [{}]
        for chiave in chiavi:
            out = [{**d, chiave: v} for d in out for v in self.griglia[chiave]]
        return out


# ---------------------------------------------------------------------------------------------
# The conditions themselves. Each gets (ctx, gamba) and returns a boolean over `gamba.barre`.
# ---------------------------------------------------------------------------------------------


def _sotto_banda(ctx: Contesto, t: np.ndarray) -> np.ndarray:
    """The close of bar `t` under the lower band of `t-1`: the user's "outside the band"."""
    return ctx.rif.chiusura[t] < ctx.rif.inferiore[t - 1]


def _corse(maschera: np.ndarray) -> np.ndarray:
    """Length of the run of `True` ending at each position. The consecutive counter of C1."""
    corsa = np.zeros(len(maschera), dtype=np.int64)
    for i, acceso in enumerate(maschera):
        corsa[i] = corsa[i - 1] + 1 if acceso and i else int(acceso)
    return corsa


def c1(ctx: Contesto, gamba: Gamba, n: int) -> np.ndarray:
    """C1 — the close has been under the lower band for `n` consecutive bars.

    The shape it is built for is the grinding decline (§1, shape 2): at a low efficiency ratio KAMA
    moves ~0.004 per bar, a time constant of about 250 bars, so the upper band stays far above while
    the price grinds lower. A crash instead widens the band and can bring the price back "inside",
    which resets the counter — that is what C1b exists for.
    """
    return _corse(_sotto_banda(ctx, gamba.barre)) >= n


def c1b(ctx: Contesto, gamba: Gamba, n: int, m: int) -> np.ndarray:
    """C1b — the close has been under the lower band on `n` of the last `m` bars. Crash-proof C1."""
    sotto = _sotto_banda(ctx, gamba.barre).astype(float)
    return pd.Series(sotto).rolling(m, min_periods=1).sum().to_numpy() >= n


def c2a(ctx: Contesto, gamba: Gamba, moltiplicatore: float) -> np.ndarray:
    """C2a — the close under a *moving* deep band, `KAMA − M·k·ATR` with today's ATR.

    It runs away from a falling price at `M·k ≥ ATR_WINDOW`, which at the old page setting (ATR 6,
    k 3, M 2) made it unable to fire in the crashes it targets. At the frozen ATR 32 the deep band
    follows a new low by 0.19 Δ at M = 2 and only runs away past M ≈ 10.7, so it is viable (§3, C2).
    """
    t = gamba.barre
    rif = ctx.rif
    return rif.chiusura[t] < rif.kama[t] - moltiplicatore * ctx.atr_multiplier * rif.atr[t]


def c2b(ctx: Contesto, gamba: Gamba, profondita: float) -> np.ndarray:
    """C2b — the close under `entry − D·ATR₀`: the percentage stop the user rejected, volatility-scaled.

    Frozen at entry, so it cannot run away. Whether it can help at all is decided by the MAE
    distribution of the **winners** in ATR₀ units: with no gap in it, no level spares them.
    """
    return ctx.rif.chiusura[gamba.barre] < gamba.prezzo - profondita * gamba.atr0


def c3(ctx: Contesto, gamba: Gamba, margine_bp: float) -> np.ndarray:
    """C3 — the target is under water: reaching the upper band would now close at a loss.

    Specific to this strategy and the only condition that fires by construction on trades whose
    plan can no longer win. A winner cannot meet it at its exit — it exits above its entry — but it
    can mid-trade, if KAMA dips and comes back, so the share of winners it crosses is measured.
    """
    costo = 2 * ctx.commissione_maker / 100 + margine_bp / 1e4
    return ctx.rif.superiore[gamba.barre] < gamba.prezzo * (1 + costo)


def c4(ctx: Contesto, gamba: Gamba, bar_limite: int, guadagno_atr: float) -> np.ndarray:
    """C4 — no progress: after `bar_limite` bars the trade has neither touched KAMA nor gained enough.

    Mean reversion is fast or it does not happen. Both clauses are monotone in the bar count — a
    running maximum only grows, "has touched KAMA" only turns on — so the condition can fire at
    `bar_limite` or never, which is what a time stop should do. The clause spares slow winners that
    are already on their way.
    """
    t = gamba.barre
    rif = ctx.rif
    toccato = np.maximum.accumulate(rif.massimo[t] >= rif.kama[t])
    mfe = np.maximum.accumulate(rif.massimo[t]) - gamba.prezzo
    k = np.arange(1, len(t) + 1)
    return (k >= bar_limite) & ~toccato & (mfe < guadagno_atr * gamba.atr0)


def c5(ctx: Contesto, gamba: Gamba) -> np.ndarray:
    """C5 — failed bounce and a new low: the change of structure of §1, shape 3.

    Running extremes, not `swing_structure.climb`: pivots there are dated from their `confirmed`
    bar and the lag at levels 2-4 is 19 / 63 / 199 bars, longer than most trades here, while using
    the pivot's own bar instead would be look-ahead (`pivot-study.md`).

    `L*` is the lowest low among the bars already **closed**, `H*` the highest high since that low.
    The condition fires when the bounce died under the mean (`H* < KAMA`) and a close goes under
    `L*`. Both must exist: before the first low there is nothing to break, and before at least one
    bar has passed since it there has been no bounce to fail. The first version used `inf` and
    `-inf` as the empty state, which made both clauses vacuously true and fired the rule on the
    first bar of 99.4% of the trades.
    """
    t = gamba.barre
    rif = ctx.rif
    acceso = np.zeros(len(t), dtype=bool)
    minimo, massimo_dal_minimo = np.inf, -np.inf
    for i, barra in enumerate(t):
        if np.isfinite(minimo) and np.isfinite(massimo_dal_minimo):
            acceso[i] = massimo_dal_minimo < rif.kama[barra] and rif.chiusura[barra] < minimo
        if rif.minimo[barra] < minimo:  # a new low resets the bounce that has to fail
            minimo, massimo_dal_minimo = rif.minimo[barra], -np.inf
        else:
            massimo_dal_minimo = max(massimo_dal_minimo, rif.massimo[barra])
    return acceso


def c6(ctx: Contesto, gamba: Gamba, finestra: int, efficienza: float, passo: int, sigma: float) -> np.ndarray:
    """C6 — efficient downtrend: the market is trending, so there is no mean to revert to."""
    t = gamba.barre
    pendenza = ctx.pendenza_kama(passo)[t]
    return (ctx.er(finestra)[t] >= efficienza) & (pendenza <= -sigma * ctx.rif.atr[t])


def c7(ctx: Contesto, gamba: Gamba, rapporto: float) -> np.ndarray:
    """C7 — the volatility regime changed while under water: the ATR is `rapporto` times its entry value."""
    t = gamba.barre
    return (ctx.rif.atr[t] >= rapporto * gamba.atr0) & (ctx.rif.chiusura[t] < gamba.prezzo)


def c9(ctx: Contesto, gamba: Gamba, guadagno_atr: float) -> np.ndarray:
    """C9 — break-even after MFE: a trade that already gained `y·ATR₀` may not become a loss.

    Armed by the **closed** bars before this one, then it is a stop resting at the entry price. It
    touches a winner only if that winner comes back to its entry before reaching the target.
    """
    t = gamba.barre
    mfe_prima = np.r_[-np.inf, np.maximum.accumulate(ctx.rif.massimo[t])[:-1]] - gamba.prezzo
    armato = mfe_prima >= guadagno_atr * gamba.atr0
    return armato & (ctx.rif.minimo[t] <= gamba.prezzo)


def c9_livello(ctx: Contesto, gamba: Gamba, guadagno_atr: float) -> np.ndarray:
    return np.full(len(gamba.barre), gamba.prezzo)


def c9b(ctx: Contesto, gamba: Gamba, bar_limite: int) -> np.ndarray:
    """C9b — decaying target: after `bar_limite` bars under water, sell at KAMA instead of the band.

    It does not cut the trade, it lowers the ambition: the first decent bounce ends it. That makes
    it a **limit** order above the price, so it pays the maker fee, not the taker fee — the design
    filed it with the stops.
    """
    t = gamba.barre
    k = np.arange(1, len(t) + 1)
    sotto = np.maximum.accumulate(ctx.rif.chiusura[t] < gamba.prezzo)
    return (k > bar_limite) & sotto & (ctx.rif.massimo[t] >= ctx.rif.kama[t - 1])


def c9b_livello(ctx: Contesto, gamba: Gamba, bar_limite: int) -> np.ndarray:
    return ctx.rif.kama[gamba.barre - 1]


CONDIZIONI: tuple[Condizione, ...] = (
    Condizione("C1", {"n": [16, 32, 64, 96]}, c1, descrizione="N consecutive closes under the lower band"),
    # C1b's grid is explicit (n, m) pairs and not a free product: most of a product would ask for n > m.
    Condizione(
        "C1b",
        {"nm": [(8, 16), (16, 32), (24, 48), (48, 96)]},
        lambda ctx, gamba, nm: c1b(ctx, gamba, nm[0], nm[1]),
        descrizione="N of the last m closes under the lower band",
    ),
    Condizione("C2a", {"moltiplicatore": [2.0, 3.0, 5.0]}, c2a, descrizione="close under KAMA - M*k*ATR (moving)"),
    # C2b's grid was written as 2-8 before the winners' MAE distribution was measured, and that
    # distribution is what §3 says must choose the level: "if 95% of winners never go below
    # entry - 6*ATR0, a stop at 6 costs at most 5% of the winners". Measured on BTC 15m discovery
    # the winners' MAE has p5 = -8.7 and p1 = -15.4 ATR0, so the declared range stopped exactly
    # before the only levels that can spare them. Extended by percentile of the winners' MAE, which
    # is the design's own procedure, and not by which cell returned most.
    Condizione(
        "C2b",
        {"profondita": [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]},
        c2b,
        descrizione="close under entry - D*ATR0",
    ),
    Condizione("C3", {"margine_bp": [0.0, 25.0]}, c3, descrizione="the upper band is below the entry plus costs"),
    Condizione(
        "C4",
        {"bar_limite": [48, 96, 144, 192], "guadagno_atr": [0.5, 1.0]},
        c4,
        descrizione="after T bars neither KAMA touched nor x*ATR0 gained",
    ),
    Condizione("C5", {}, c5, descrizione="the bounce died under KAMA and a close went under the low"),
    Condizione(
        "C6",
        {"finestra": [32], "efficienza": [0.3, 0.5], "passo": [32], "sigma": [0.25, 0.5]},
        c6,
        descrizione="efficient downtrend: ER high and KAMA falling",
    ),
    Condizione("C7", {"rapporto": [1.5, 2.0, 3.0]}, c7, descrizione="ATR/ATR0 above R while under water"),
    Condizione(
        "C9",
        {"guadagno_atr": [1.0, 2.0, 3.0]},
        c9,
        uscita="stop",
        livello=c9_livello,
        descrizione="break-even stop once MFE reached y*ATR0",
    ),
    Condizione(
        "C9b",
        {"bar_limite": [48, 96, 192]},
        c9b,
        uscita="limite",
        livello=c9b_livello,
        descrizione="after T bars under water the target drops to KAMA",
    ),
)
PER_NOME = {c.nome: c for c in CONDIZIONI}


# ---------------------------------------------------------------------------------------------
# From a condition to the exit of a leg
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Accensione:
    """Where a condition fired on a leg and at what price the trade would have left."""

    barra_segnale: int
    barra_uscita: int
    prezzo: float
    commissione: float


def prima_accensione(cond: Condizione, ctx: Contesto, gamba: Gamba, **parametri) -> Accensione | None:
    """The first bar on which `cond` fires on this leg, and the fill its order kind implies.

    The windows are what keeps the comparison honest: a defensive exit only counts when it gets the
    trade out **earlier** than the upper band would have.

    - `prossima_apertura` may fire on `entrata+1 .. ultima-1` and exits at the open of the next bar.
      Firing on `ultima-1` still exits at the open of the baseline's own exit bar, which is before
      its fill at the band inside that bar, so it counts;
    - `stop` may fire on the same bars. The baseline's exit bar is excluded on purpose: inside it
      both the stop below and the target above are reachable and their order is unknown, so letting
      the stop win there would be a coin flip recorded as a saving;
    - `limite` may also fire on `ultima`, because its level is KAMA, strictly below the upper band:
      on the way up a limit there fills first.
    """
    barre = gamba.barre
    if not len(barre):
        return None
    acceso = np.asarray(cond.valuta(ctx, gamba, **parametri), dtype=bool)
    ammesse = barre < gamba.ultima if cond.uscita != "limite" else barre <= gamba.ultima
    acceso &= ammesse
    dove = np.flatnonzero(acceso)
    if not len(dove):
        return None
    i = int(dove[0])
    t = int(barre[i])
    rif = ctx.rif
    if cond.uscita == "prossima_apertura":
        costo = ctx.commissione_taker
        return Accensione(t, t + 1, float(rif.apertura[t + 1]), costo)
    livelli = np.asarray(cond.livello(ctx, gamba, **parametri), dtype=float)
    livello = float(livelli[i])
    if cond.uscita == "stop":
        prezzo = min(float(rif.apertura[t]), livello)
        return Accensione(t, t, prezzo, ctx.commissione_taker + ctx.slippaggio)
    prezzo = max(float(rif.apertura[t]), livello)
    return Accensione(t, t, prezzo, ctx.commissione_maker)


# ---------------------------------------------------------------------------------------------
# G, the bear-market gate of §3.1 — an entry block, not an exit
# ---------------------------------------------------------------------------------------------


def gate_orso(
    indice: pd.DatetimeIndex,
    giornaliere: pd.DataFrame,
    media: int = 100,
    isteresi: int = 1,
    veloce: int | None = None,
    tipo: str = "sma",
) -> np.ndarray:
    """True where a new position may be opened: BTC's daily close above its `media`-day mean.

    With `veloce` it is a crossover instead: the `veloce`-day mean above the `media`-day one, both SMA
    or both EMA (`tipo`, `ewm(span, adjust=False)`), closed until `media` closes exist
    (`.claude/docs/atr-regimes.md` §3).

    The bear switch of `hourly_rotation.regime`, read at each bar's open on the **last closed** daily bar through
    `mtf.align_to_lower`, which is the only place that arithmetic is allowed to be written. Its own
    `regime` could not be reused: it adds the daily bar's duration to an index assumed hourly, which
    on 15m bars would read a bar an hour before it closes.

    Before the mean exists the gate is **off**, not optimistic: the macro picture is unknown and the
    rule is to abstain. `isteresi` asks for that many consecutive daily closes above the mean, which
    is the flap guard of §3.1 — at 1 it is the plain rule.
    """
    chiuse = giornaliere["Close"]
    if veloce is None:
        sma = chiuse.rolling(media).mean()
        sopra = (chiuse > sma) & sma.notna()
    else:
        if tipo not in ("sma", "ema"):
            raise ValueError(f"tipo must be 'sma' or 'ema', not {tipo!r}")

        def mean(w: int) -> pd.Series:
            return chiuse.rolling(w).mean() if tipo == "sma" else chiuse.ewm(span=w, adjust=False).mean()

        sopra = (mean(veloce) > mean(media)) & (chiuse.rolling(media).count() >= media)
    if isteresi > 1:
        sopra = sopra.rolling(isteresi).sum() >= isteresi
    # Read at the short bar's **open**. The band executions fill inside the bar, before its close
    # exists, and on the day's last bar that close is the daily close the gate would read: deciding
    # at the close let an intrabar entry see it (one bar of look-ahead a day, found on 2026-12-04).
    # For the close execution the open is one bar conservative, which is the cheaper error.
    acceso = align_to_lower(sopra.astype(float), chiuse.index, "1d", pd.DatetimeIndex(indice))
    return np.nan_to_num(acceso, nan=0.0) > 0.5


def turtle_giornaliero(chiuse: pd.Series, alto: int = 20, basso: int = 10) -> pd.Series:
    """The Turtle trend flag on daily closes: on at the highest close of `alto` days (today's
    included), off at the lowest close of `basso` days, unchanged in between.

    The two windows are the flag's hysteresis: one bad day does not switch it off, it takes the
    lowest close in ten. Before `alto` closes exist it is off. `.claude/docs/atr-trend-capture.md`.
    """
    valori = chiuse.to_numpy(dtype=float)
    massimo = chiuse.rolling(alto).max().to_numpy()
    minimo = chiuse.rolling(basso).min().to_numpy()
    acceso = np.zeros(len(valori), dtype=bool)
    stato = False
    for i, x in enumerate(valori):
        if not stato and x >= massimo[i]:
            stato = True
        elif stato and x <= minimo[i]:
            stato = False
        acceso[i] = stato
    return pd.Series(acceso, index=chiuse.index)


def bandiera_turtle(indice: pd.DatetimeIndex, giornaliere: pd.DataFrame, alto: int = 20, basso: int = 10) -> np.ndarray:
    """The Turtle flag of `turtle_giornaliero`, read at each bar's open on the last closed daily bar.

    The same route as `gate_orso`. While it is on, «ATR Bands» does not sell at the upper band: the
    trade is held until the defensive stop or the first band touch after the flag turns off.
    """
    acceso = turtle_giornaliero(giornaliere["Close"], alto, basso)
    letto = align_to_lower(acceso.astype(float), giornaliere.index, "1d", pd.DatetimeIndex(indice))
    return np.nan_to_num(letto, nan=0.0) > 0.5


def giornaliere_di_riferimento(simbolo: str = "BTCUSDT") -> pd.DataFrame:
    """BTC's daily candles from the store, the reference the gate reads. On BTC it is the asset itself."""
    return load_klines(simbolo, "1d")
