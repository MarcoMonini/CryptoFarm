"""The candles in memory, and their checks (§3.2 step 1 and the candle checks of step 3).

Memory is a cache, never a source of truth. Each series holds the confirmed candles (`confirm = 1`) and
the row still forming, which is kept for the last price and the log and never decides a signal:

- **normal cycle**: ask for the last two rows. The forming row replaces the one in memory; a confirmed
  row exactly one candle newer than the last one held is appended and the oldest drops out;
- **empty, stale or holed**: the series is **reloaded whole**, the same path as the first start
  (1,440 rows of 15m in pages of 300, or 300 daily rows in one request). There is no second path that
  stitches a missing stretch in;
- a failed check **empties** the series, so the next cycle reloads it.

Checks: consecutive confirmed rows exactly one candle apart; the last confirmed row is the candle that
closed most recently by the clock; enough rows (1,200 of 15m, 100 daily); `Low ≤ Open, Close ≤ High`
and positive prices.

One allowance the specification does not spell out: OKX confirms a candle a moment after it closes, so
for `GRAZIA_MS` after a close the previous candle is still accepted as the last one. The new close is
then simply not decided yet; without it every close would read as stale and reload the series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from okxbot.registro import kv, logger

QUINDICI_MS = 15 * 60 * 1000
GIORNO_MS = 24 * 60 * 60 * 1000
GRAZIA_MS = 30_000
PAGINA = 300


class ErroreCandele(Exception):
    """A check failed: the series was emptied and is reloaded at the next cycle."""


class Serie:
    def __init__(self, inst_id: str, bar: str, durata_ms: int, righe: int, minimo: int):
        self.inst_id, self.bar, self.durata_ms = inst_id, bar, durata_ms
        self.righe, self.minimo = righe, minimo
        self.confermate = pd.DataFrame(columns=["Open", "High", "Low", "Close"], dtype=float)
        self.in_formazione: pd.Series | None = None
        self.ricariche = 0  # how many times the series was loaded whole
        self._log = logger(f"asset.{inst_id}")

    @classmethod
    def quindici(cls, inst_id: str) -> Serie:
        return cls(inst_id, "15m", QUINDICI_MS, 1440, 1200)

    @classmethod
    def giornaliera(cls, inst_id: str = "BTC-USDT") -> Serie:
        # `1Dutc`, not `1D`: OKX's plain daily closes at UTC+8 and would move every G and Turtle switch.
        return cls(inst_id, "1Dutc", GIORNO_MS, 300, 100)

    # ------------------------------------------------------------------ reading

    @property
    def ultima_ms(self) -> int | None:
        """Open time of the last confirmed candle, in ms."""
        return None if self.confermate.empty else int(self.confermate.index[-1].value // 1_000_000)

    @property
    def ultimo_prezzo(self) -> float:
        if self.in_formazione is not None:
            return float(self.in_formazione["Close"])
        return float(self.confermate["Close"].iloc[-1]) if not self.confermate.empty else float("nan")

    def svuota(self) -> None:
        self.confermate = self.confermate.iloc[0:0]
        self.in_formazione = None

    # ------------------------------------------------------------------ updating

    def aggiorna(self, client, ora_ms: int) -> bool:
        """Bring the series up to date and check it. True when a new confirmed candle arrived (or a reload)."""
        prima = self.ultima_ms
        if self.confermate.empty:
            self._ricarica(client)
        else:
            confermate, formazione = _righe(client.candele(self.inst_id, self.bar, 2))
            if formazione is not None and formazione.name > self.confermate.index[-1]:
                self.in_formazione = formazione
            nuove = confermate[confermate.index > self.confermate.index[-1]]
            if len(nuove):
                passo = pd.Timedelta(milliseconds=self.durata_ms)
                attese = self.confermate.index[-1] + passo * np.arange(1, len(nuove) + 1)
                if not nuove.index.equals(pd.DatetimeIndex(attese)):
                    self._log.info(
                        kv("candele_buco", bar=self.bar, ultima=self.confermate.index[-1], arrivata=nuove.index[0])
                    )
                    self._ricarica(client)
                else:
                    self.confermate = pd.concat([self.confermate, nuove]).iloc[-(self.righe - 1) :]
                    self._log.debug(
                        kv("candela_aggiunta", bar=self.bar, apertura=nuove.index[-1], chiusura=nuove["Close"].iloc[-1])
                    )
        try:
            self.controlla(ora_ms)
        except ErroreCandele:
            self.svuota()
            raise
        return self.ultima_ms != prima

    def _ricarica(self, client) -> None:
        pagine, after = [], None
        while sum(len(p) for p in pagine) < self.righe:
            righe = client.candele(self.inst_id, self.bar, min(PAGINA, self.righe), after=after)
            if not righe:
                break
            pagine.append(righe)
            after = righe[-1][0]  # the oldest row of the page: the next page is older
            if len(righe) < min(PAGINA, self.righe):
                break
        confermate, formazione = _righe([r for p in pagine for r in p])
        self.ricariche += 1
        self.confermate = confermate.iloc[-(self.righe - 1) :]
        self.in_formazione = formazione
        if not self.confermate.empty:
            self._log.debug(
                kv(
                    "candele_ricaricate",
                    bar=self.bar,
                    righe=len(self.confermate),
                    da=self.confermate.index[0],
                    a=self.confermate.index[-1],
                    richieste=len(pagine),
                )
            )

    # ------------------------------------------------------------------ checks

    def in_attesa(self, ora_ms: int) -> bool:
        """True inside the grace period: a candle closed but OKX has not confirmed it yet."""
        atteso = (ora_ms // self.durata_ms) * self.durata_ms - self.durata_ms
        return self.ultima_ms == atteso - self.durata_ms

    def controlla(self, ora_ms: int) -> None:
        c = self.confermate
        if len(c) < self.minimo:
            raise ErroreCandele(f"{self.bar}: {len(c)} confirmed candles, at least {self.minimo} needed")
        passi = np.diff(c.index.asi8) // 1_000_000
        if (passi != self.durata_ms).any():
            dove = c.index[1:][passi != self.durata_ms][0]
            raise ErroreCandele(f"{self.bar}: a hole or a duplicate before {dove}")
        atteso = (ora_ms // self.durata_ms) * self.durata_ms - self.durata_ms
        ultima = self.ultima_ms
        dentro_la_grazia = ultima == atteso - self.durata_ms and ora_ms - (atteso + self.durata_ms) < GRAZIA_MS
        if ultima != atteso and not dentro_la_grazia:
            raise ErroreCandele(
                f"{self.bar}: the last confirmed candle opens at {c.index[-1]}, expected "
                f"{pd.Timestamp(atteso, unit='ms')} by the clock"
            )
        o, h, lo, ch = (c[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        sane = (lo > 0) & (lo <= o) & (lo <= ch) & (h >= o) & (h >= ch)
        if not sane.all():
            raise ErroreCandele(f"{self.bar}: an impossible candle at {c.index[~sane][0]}")


def _righe(righe: list[list[str]]) -> tuple[pd.DataFrame, pd.Series | None]:
    """OKX rows (newest first) as confirmed candles in time order, plus the forming row if any."""
    confermate, formazione = [], None
    for r in righe:
        riga = (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]))
        if str(r[8]) == "1":
            confermate.append(riga)
        elif formazione is None or riga[0] > formazione[0]:
            formazione = riga
    df = pd.DataFrame(confermate, columns=["ts", "Open", "High", "Low", "Close"]).drop_duplicates("ts")
    df.index = pd.to_datetime(df.pop("ts"), unit="ms")
    df.index.name = "Open time"
    df = df.sort_index()
    serie = None
    if formazione is not None:
        serie = pd.Series(
            dict(zip(["Open", "High", "Low", "Close"], formazione[1:])), name=pd.Timestamp(formazione[0], unit="ms")
        )
    return df, serie
