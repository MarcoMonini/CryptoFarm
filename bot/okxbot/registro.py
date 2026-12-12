"""The bot's log: three levels, one line per event, `key=value` so a line can be read back (§3.5).

`LOG_LEVEL` picks how much it says:

- **WARNING** — only what needs a person: a failed check, a refused user, an asset down, a rejected
  order, a permanent error, a value that fell back to its default, the action cap, an exception;
- **INFO** (default) — what the bot does, once per event: the start-up summary; per 15m close one line
  per asset (candle, KAMA, bands, stop level, G, Turtle, arm, decision) and one per user (wallet,
  position, the orders it wants, what it changed); every order placed, amended, cancelled or that
  would be (dry run); every fill and every stop; every switch of G, the Turtle or the arm; the daily
  replay line and the funding payments. A trade can be rebuilt from INFO alone;
- **DEBUG** — every cycle in full: each request with its timing, the candles appended, the account
  snapshot, each check passed, the desired orders against the resting ones even when nothing changes.

Loggers are named by what they speak for: `okxbot.ciclo`, `okxbot.asset.<instId>`,
`okxbot.utente.USER<n>`, `okxbot.okx`, `okxbot.telegram`. Render keeps stdout.
"""

from __future__ import annotations

import logging
import math
import sys
import time

LIVELLI = ("DEBUG", "INFO", "WARNING")


class _FormatoUtc(logging.Formatter):
    converter = time.gmtime

    def formatTime(self, record, datefmt=None):  # noqa: N802 - logging's own name
        return time.strftime("%Y-%m-%dT%H:%M:%S", self.converter(record.created)) + f".{int(record.msecs):03d}Z"


def configura(livello: str = "INFO") -> None:
    """One stdout handler on the `okxbot` logger. Safe to call twice."""
    radice = logging.getLogger("okxbot")
    radice.setLevel(livello if livello in LIVELLI else "INFO")
    radice.propagate = False
    for h in list(radice.handlers):
        radice.removeHandler(h)
    gestore = logging.StreamHandler(sys.stdout)
    gestore.setFormatter(_FormatoUtc("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
    radice.addHandler(gestore)
    # python-okx logs through loguru only with debug=True, which the bot never sets.


def logger(nome: str) -> logging.Logger:
    return logging.getLogger(f"okxbot.{nome}")


def _valore(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.10g}"
    s = str(v)
    return f'"{s}"' if (" " in s or not s) else s


def kv(evento: str, **campi) -> str:
    """`evento key=value ...`, fields with a None value left out."""
    return " ".join([evento, *(f"{k}={_valore(v)}" for k, v in campi.items() if v is not None)])


def leggi_kv(riga: str) -> tuple[str, dict[str, str]]:
    """The inverse of `kv` on the message part of a line: what the daily replay and the tests read back."""
    messaggio = riga.split(" | ", 1)[-1]
    evento, _, resto = messaggio.partition(" ")
    campi: dict[str, str] = {}
    i = 0
    while i < len(resto):
        if resto[i] == " ":
            i += 1
            continue
        chiave_fine = resto.index("=", i)
        chiave = resto[i:chiave_fine]
        j = chiave_fine + 1
        if j < len(resto) and resto[j] == '"':
            fine = resto.index('"', j + 1)
            campi[chiave] = resto[j + 1 : fine]
            i = fine + 1
        else:
            fine = resto.find(" ", j)
            fine = len(resto) if fine < 0 else fine
            campi[chiave] = resto[j:fine]
            i = fine
    return evento, campi
