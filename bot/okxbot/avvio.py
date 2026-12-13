"""The checks before a user or an asset may trade (§3.4 "at every start", §3.8).

An **asset** is checked at start and again whenever its series is reloaded: the `instId` exists and is
`live`, it is a linear FUTURES or SWAP settled in a USD coin (what the sizing and the cap in USD
assume), and its specification is read from the API, never written in the code.

A **user** is checked at start, and again at every new bar until it passes (a refusal is usually a
setting to fix on the website, and a network failure at start must not refuse it until a redeploy):
the account in Futures mode and net position mode, KYC level 2 where OKX reports it, the isolated
leverage on its instrument equal to `USER<n>_LEVERAGE`, the instrument in the account's own list, no
position on any other instrument, and its account not shared with another user (the caller compares
the `uid`s). A refusal says what to set by hand.

The **clock** must be within `SCARTO_MAX_MS` of OKX's, at start and every hour; OKX rejects a request
more than 30 seconds off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from okxbot.config import Ripiego, Utente
from okxbot.okx import tipo_strumento

VALUTE_USD = {"USDC", "USDT", "USDG", "USD"}
SCARTO_MAX_MS = 5_000


class Rifiuto(Exception):
    """A check that refuses a user or takes an asset down, with what to fix."""


@dataclass(frozen=True)
class Strumento:
    inst_id: str
    inst_type: str
    ct_val: float  # contract value, in the base coin
    lot_sz: float
    min_sz: float
    tick_sz: float
    leva_max: int
    valuta: str  # the settlement (margin) coin


def verifica_asset(client, inst_id: str) -> Strumento:
    d = client.strumento(inst_id)
    if not d:
        raise Rifiuto(f"{inst_id} does not exist on OKX")
    if d.get("state") != "live":
        raise Rifiuto(f"{inst_id} is not live (state {d.get('state')!r})")
    tipo = tipo_strumento(inst_id)
    if tipo not in ("FUTURES", "SWAP") or d.get("ctType") != "linear":
        raise Rifiuto(f"{inst_id} is not a linear FUTURES or SWAP contract")
    valuta = str(d.get("settleCcy", ""))
    if valuta not in VALUTE_USD:
        raise Rifiuto(f"{inst_id} settles in {valuta!r}, not a USD coin: the sizing and the cap assume USD")
    try:
        s = Strumento(
            inst_id=inst_id,
            inst_type=tipo,
            ct_val=float(d["ctVal"]),
            lot_sz=float(d["lotSz"]),
            min_sz=float(d["minSz"]),
            tick_sz=float(d["tickSz"]),
            leva_max=int(float(d.get("lever") or 1)),
            valuta=valuta,
        )
    except (KeyError, ValueError, OverflowError) as e:
        raise Rifiuto(f"{inst_id}: an incomplete specification ({e})") from e
    # Sizes and prices are divided by these: a zero, a NaN or an infinity must take the asset down, not
    # reach the rounding of an order.
    if not all(math.isfinite(x) and x > 0 for x in (s.ct_val, s.lot_sz, s.min_sz, s.tick_sz)) or s.leva_max < 1:
        raise Rifiuto(
            f"{inst_id}: an implausible specification (ctVal {s.ct_val}, lotSz {s.lot_sz}, minSz {s.min_sz}, "
            f"tickSz {s.tick_sz}, lever {s.leva_max})"
        )
    return s


def leva_da_usare(utente: Utente, strumento: Strumento) -> tuple[int, Ripiego | None]:
    """`USER<n>_LEVERAGE`, or 1 when it exceeds the instrument's maximum (said aloud by the caller)."""
    if utente.leva > strumento.leva_max:
        return 1, Ripiego(f"USER{utente.n}_LEVERAGE", str(utente.leva), "1")
    return utente.leva, None


def verifica_utente(client, utente: Utente, strumento: Strumento, leva: int) -> tuple[str, str]:
    """The user's account checks. Returns the account's `uid` and the coin its margin is held in; raises
    `Rifiuto` with what to fix.

    A USD-margined contract (the X-Perp: instrument `settleCcy` "USD") is not margined in a coin called
    USD: "USD" there names the class (USD, USDC, USDG), and the account's own `settleCcy` picks the coin.
    """
    cfg = client.config_conto()
    if str(cfg.get("acctLv")) != "2":
        raise Rifiuto(
            f"the account mode is acctLv {cfg.get('acctLv')!r}: set it to Futures mode on OKX's website (acctLv 2)"
        )
    if cfg.get("posMode") != "net_mode":
        raise Rifiuto(f"the position mode is {cfg.get('posMode')!r}: set it to net mode on OKX's website")
    kyc = cfg.get("kycLv")
    if kyc not in (None, "") and int(kyc) < 2:
        raise Rifiuto(f"KYC level {kyc}: OKX requires level 2 to place orders through the API")
    valuta = strumento.valuta
    if valuta == "USD":
        valuta = str(cfg.get("settleCcy") or "")
        if valuta not in VALUTE_USD:
            raise Rifiuto(
                f"the account's settle currency for USD-margined contracts is {valuta or 'unset'!r}: "
                f"choose one of {cfg.get('settleCcyList') or 'USDC, USDG'} on OKX's website"
            )

    righe = client.leva(strumento.inst_id)
    letta = {float(r.get("lever") or 0) for r in righe if r.get("mgnMode", "isolated") == "isolated"}
    if letta != {float(leva)}:
        raise Rifiuto(
            f"the isolated leverage on {strumento.inst_id} is {sorted(letta) or 'unset'}: "
            f"set it to {leva} on OKX's website"
        )

    if not client.strumenti_conto(strumento.inst_id):
        raise Rifiuto(f"{strumento.inst_id} is not among the instruments this account may trade")

    altre = [
        (p.get("instId"), p.get("pos"))
        for p in client.posizioni()
        if p.get("instId") != strumento.inst_id and float(p.get("pos") or 0)
    ]
    if altre:
        inst, pos = altre[0]
        raise Rifiuto(
            f"the account holds {pos} contracts of {inst}: close that position by hand, "
            f"the bot trades only {strumento.inst_id}"
        )
    return str(cfg.get("uid", "")), valuta


def scarto_orologio_ms(client, ora_ms: int) -> int:
    return client.ora_server_ms() - ora_ms
