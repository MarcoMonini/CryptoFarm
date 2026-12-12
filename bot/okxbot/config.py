"""The bot's configuration, read once from the environment at start (§3.6, §3.8).

A pure function of a mapping: `leggi(os.environ)`. It returns the assets that at least one user links
to, the users found by scanning `USER<n>_OKX_API_KEY` for any `<n>` (gaps allowed: removing USER2 must
not drop USER3), and two lists the entry point says aloud: the values that **fell back** to their
default (variable, value read, value used) and the users that cannot run at all and why.

Changing any of it is a redeploy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SLOT = ("ASSET1", "ASSET2", "ASSET3")
URL_EEA = "https://eea.okx.com"  # EEA accounts are served here, not on www.okx.com (§6.1)


@dataclass(frozen=True)
class Ripiego:
    """A value that was not valid and fell back to its default."""

    variabile: str
    letto: str
    usato: str


@dataclass(frozen=True)
class Utente:
    n: int
    slot: str
    inst_id: str
    max_notional: float
    wallet: float = 100.0
    leva: int = 1
    telegram_chat_id: str | None = None
    api_key: str = field(default="", repr=False)
    segreto: str = field(default="", repr=False)
    frase: str = field(default="", repr=False)

    @property
    def nome(self) -> str:
        return f"USER{self.n}"


@dataclass(frozen=True)
class Config:
    asset: dict[str, str]  # slot -> instId, only the slots some user links to
    utenti: tuple[Utente, ...]
    trading_abilitato: bool = False
    ciclo_secondi: int = 10
    livello_log: str = "INFO"
    url_base: str = URL_EEA
    telegram_token: str | None = field(default=None, repr=False)
    telegram_chat_id: str | None = None
    ripieghi: tuple[Ripiego, ...] = ()
    esclusi: tuple[tuple[str, str], ...] = ()  # (USER<n>, why it cannot run)


def _intero(env, nome: str, default: int, minimo: int, massimo: int | None, ripieghi: list) -> int:
    letto = env.get(nome)
    if letto is None or letto.strip() == "":
        return default
    try:
        valore = int(letto.strip())
    except ValueError:
        valore = None
    if valore is None or valore < minimo or (massimo is not None and valore > massimo):
        ripieghi.append(Ripiego(nome, letto, str(default)))
        return default
    return valore


def _percento(env, nome: str, ripieghi: list) -> float:
    letto = env.get(nome)
    if letto is None or letto.strip() == "":
        return 100.0
    try:
        valore = float(letto.strip())
    except ValueError:
        valore = float("nan")
    if not 1.0 <= valore <= 100.0:  # NaN fails it too
        ripieghi.append(Ripiego(nome, letto, "100"))
        return 100.0
    return valore


def _vero(letto: str | None) -> bool:
    return (letto or "").strip().lower() in ("1", "true", "yes", "on")


def leggi(env) -> Config:
    ripieghi: list[Ripiego] = []
    esclusi: list[tuple[str, str]] = []
    slot_definiti = {s: env[s].strip() for s in SLOT if env.get(s, "").strip()}

    numeri = sorted(
        int(m.group(1)) for k in env if (m := re.fullmatch(r"USER(\d+)_OKX_API_KEY", k)) and int(m.group(1)) > 0
    )
    utenti: list[Utente] = []
    for n in numeri:
        p = f"USER{n}_"
        nome = f"USER{n}"
        chiavi = [env.get(p + s, "").strip() for s in ("OKX_API_KEY", "OKX_SECRET_KEY", "OKX_PASSPHRASE")]
        slot = env.get(p + "ASSET", "").strip()
        if not all(chiavi):
            esclusi.append((nome, "the key, secret and passphrase must all be set"))
            continue
        if slot not in SLOT:
            esclusi.append((nome, f"{p}ASSET must be ASSET1, ASSET2 or ASSET3, not {slot!r}"))
            continue
        if slot not in slot_definiti:
            esclusi.append((nome, f"{p}ASSET names {slot}, which is not set"))
            continue
        try:
            cap = float(env.get(p + "MAX_NOTIONAL", "").strip())
        except ValueError:
            cap = float("nan")
        if not cap > 0:  # the hard cap has no default: without it the user does not trade
            esclusi.append((nome, f"{p}MAX_NOTIONAL must be a positive number of USD"))
            continue
        utenti.append(
            Utente(
                n=n,
                slot=slot,
                inst_id=slot_definiti[slot],
                max_notional=cap,
                wallet=_percento(env, p + "WALLET", ripieghi),
                leva=_intero(env, p + "LEVERAGE", 1, 1, None, ripieghi),
                telegram_chat_id=env.get(p + "TELEGRAM_CHAT_ID", "").strip() or None,
                api_key=chiavi[0],
                segreto=chiavi[1],
                frase=chiavi[2],
            )
        )

    livello = env.get("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    if livello not in ("DEBUG", "INFO", "WARNING"):
        ripieghi.append(Ripiego("LOG_LEVEL", env.get("LOG_LEVEL", ""), "INFO"))
        livello = "INFO"
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip() or None
    return Config(
        asset={s: slot_definiti[s] for s in SLOT if any(u.slot == s for u in utenti)},
        utenti=tuple(utenti),
        trading_abilitato=_vero(env.get("TRADING_ENABLED")),
        ciclo_secondi=_intero(env, "CYCLE_SECONDS", 10, 1, 120, ripieghi),
        livello_log=livello,
        url_base=env.get("OKX_BASE_URL", "").strip() or URL_EEA,
        telegram_token=token,
        telegram_chat_id=env.get("TELEGRAM_CHAT_ID", "").strip() or None,
        ripieghi=tuple(ripieghi),
        esclusi=tuple(esclusi),
    )
