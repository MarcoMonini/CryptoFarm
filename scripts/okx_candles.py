"""OKX candle and funding history, for comparing the bot's source with Binance's (tasks/todo.md T4).

Public endpoints only, no key (`.claude/docs/live-bot-okx.md` §6.3):
- `GET /api/v5/market/history-candles`, 100 rows a request, newest first, paged back with `after`;
  20 requests per 2 s per IP, so the script paces itself at about 9 a second and backs off on 50011;
- `GET /api/v5/public/funding-rate-history`, the last 3 months, paged the same way.

Files go under `market_data/okx/` as `<instId>-<bar>.parquet` (index `Open time`, columns
`Open High Low Close Volume`, like the store) and `<instId>-funding.parquet`, apart from the Binance
store so nothing that reads the store picks them up. The forming candle (`confirm = 0`) is dropped.
A re-run asks only for what is newer than the file's last row; holes are reported, never stitched.

    .venv312/bin/python -m scripts.okx_candles --selfcheck   # canned answers, no network
    .venv312/bin/python -m scripts.okx_candles               # the default jobs below
    .venv312/bin/python -m scripts.okx_candles --inst BTC-USD_UM_XPERP-310404:15m --funding BTC-USD_UM_XPERP-310404
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cryptofarm.paths import MARKET_DATA_DIR

URL = "https://www.okx.com"
CANDELE = "/api/v5/market/history-candles"
FUNDING = "/api/v5/public/funding-rate-history"
LIMITE = 100
PAUSA_S = 0.11  # 20 requests per 2 s per IP: about 9 a second leaves a margin
TENTATIVI = 6
DURATE_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1H": 3_600_000, "4H": 14_400_000, "1Dutc": 86_400_000}
LAVORI = [
    ("BTC-USD_UM_XPERP-310404", "15m"),  # the bot's instrument, listed 2026-03-30
    ("ETH-USD_UM_XPERP-310404", "15m"),
    ("BTC-USDT", "1Dutc"),  # G and the Turtle
    ("BTC-USDT", "15m"),  # the long view, for the source comparison
    ("BTC-USDT-SWAP", "15m"),
]
COLONNE = ["Open", "High", "Low", "Close", "Volume"]

Chiama = Callable[[str, dict], dict]


class ErroreOkx(Exception):
    pass


def chiamata_http(url: str = URL) -> Chiama:
    sessione = requests.Session()

    def chiama(percorso: str, parametri: dict) -> dict:
        return sessione.get(url + percorso, params=parametri, timeout=10).json()

    return chiama


def richiedi(chiama: Chiama, percorso: str, parametri: dict, dormi=time.sleep) -> list:
    for tentativo in range(TENTATIVI):
        risposta = chiama(percorso, parametri)
        codice = str(risposta.get("code"))
        if codice == "0":
            dormi(PAUSA_S)
            return risposta.get("data") or []
        if codice != "50011":
            raise ErroreOkx(f"{percorso} {parametri}: {codice} {risposta.get('msg', '')}")
        dormi(2**tentativo)  # rate limited: 1, 2, 4... seconds
    raise ErroreOkx(f"{percorso}: still rate limited after {TENTATIVI} attempts")


def _pagine(chiama: Chiama, percorso: str, parametri: dict, chiave_ts, dal_ms: int | None, dormi) -> list:
    """Every row from the newest back, until an empty page or a row at or before `dal_ms`."""
    righe, dopo = [], None
    while True:
        pagina = richiedi(chiama, percorso, {**parametri, "limit": LIMITE, **({"after": dopo} if dopo else {})}, dormi)
        if not pagina:
            return righe
        righe += pagina
        piu_vecchio = min(int(chiave_ts(r)) for r in pagina)
        if dal_ms is not None and piu_vecchio <= dal_ms:
            return righe
        dopo = str(piu_vecchio)


def candele_in_frame(righe: list[list[str]]) -> pd.DataFrame:
    """`[ts, o, h, l, c, vol, ..., confirm]` → the store's layout, oldest first, the forming row dropped."""
    confermate = [r for r in righe if str(r[8]) == "1"]
    frame = pd.DataFrame([[float(x) for x in r[1:6]] for r in confermate], columns=COLONNE)
    frame.index = pd.to_datetime([int(r[0]) for r in confermate], unit="ms").rename("Open time")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def buchi(frame: pd.DataFrame, durata_ms: int) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """(last row before, first row after, missing candles) for every gap."""
    ts = frame.index.asi8 // 1_000_000
    salti = np.flatnonzero(np.diff(ts) != durata_ms)
    return [(frame.index[i], frame.index[i + 1], int((ts[i + 1] - ts[i]) // durata_ms) - 1) for i in salti]


def _unisci(percorso: Path, nuovo: pd.DataFrame) -> pd.DataFrame:
    if percorso.exists():
        nuovo = pd.concat([pd.read_parquet(percorso), nuovo])
        nuovo = nuovo[~nuovo.index.duplicated(keep="last")].sort_index()
    percorso.parent.mkdir(parents=True, exist_ok=True)
    nuovo.to_parquet(percorso)
    return nuovo


def aggiorna_candele(chiama: Chiama, inst: str, bar: str, cartella: Path, dormi=time.sleep):
    """Append what is newer than the file's last row. Returns (whole frame, rows added, holes)."""
    percorso = Path(cartella) / f"{inst}-{bar}.parquet"
    dal = int(pd.read_parquet(percorso).index[-1].value // 1_000_000) if percorso.exists() else None
    righe = _pagine(chiama, CANDELE, {"instId": inst, "bar": bar}, lambda r: r[0], dal, dormi)
    nuovo = candele_in_frame(righe)
    if dal is not None:
        nuovo = nuovo[nuovo.index.asi8 // 1_000_000 > dal]
    tutto = _unisci(percorso, nuovo)
    return tutto, len(nuovo), buchi(tutto, DURATE_MS[bar])


def aggiorna_funding(chiama: Chiama, inst: str, cartella: Path, dormi=time.sleep):
    """The funding rates OKX still serves (3 months), merged with what the file already holds."""
    percorso = Path(cartella) / f"{inst}-funding.parquet"
    dal = int(pd.read_parquet(percorso).index[-1].value // 1_000_000) if percorso.exists() else None
    righe = _pagine(chiama, FUNDING, {"instId": inst}, lambda r: r["fundingTime"], dal, dormi)
    nuovo = pd.DataFrame(
        {
            "fundingRate": [float(r.get("fundingRate") or "nan") for r in righe],
            "realizedRate": [float(r.get("realizedRate") or "nan") for r in righe],
        },
        index=pd.to_datetime([int(r["fundingTime"]) for r in righe], unit="ms").rename("fundingTime"),
    ).sort_index()
    nuovo = nuovo[~nuovo.index.duplicated(keep="last")]
    if dal is not None:
        nuovo = nuovo[nuovo.index.asi8 // 1_000_000 > dal]
    return _unisci(percorso, nuovo), len(nuovo)


# ------------------------------------------------------------------------------------------- selfcheck


def selfcheck() -> None:
    """Canned answers: ordering, the forming row, `ts` as the open, append-only re-runs, holes, 50011."""
    q = DURATE_MS["15m"]
    inizio = int(pd.Timestamp("2026-03-30").value // 1_000_000)
    ts = [inizio + k * q for k in range(250) if not 100 <= k < 103]  # three candles missing
    mercato = {"righe": [[str(t), "1", "2", "0.5", "1.5", "10", "0", "0", "1"] for t in ts]}
    mercato["righe"][-1][8] = "0"  # the newest is still forming
    chiamate, dormite = [], []
    limitato = {"volte": 1}

    def chiama(percorso, parametri):
        chiamate.append(parametri)
        if limitato["volte"]:
            limitato["volte"] -= 1
            return {"code": "50011", "msg": "Too Many Requests"}
        righe = sorted(mercato["righe"], key=lambda r: -int(r[0]))  # newest first, as OKX
        if "after" in parametri:
            righe = [r for r in righe if int(r[0]) < int(parametri["after"])]
        return {"code": "0", "data": righe[: parametri["limit"]]}

    with tempfile.TemporaryDirectory() as cartella:
        frame, nuove, vuoti = aggiorna_candele(chiama, "X", "15m", Path(cartella), dormite.append)
        assert dormite[0] == 1, "backs off on 50011"
        assert nuove == len(ts) - 1 == len(frame), "the forming candle is dropped"
        assert frame.index.is_monotonic_increasing and frame.index[0].value // 1_000_000 == inizio
        assert vuoti == [(frame.index[99], frame.index[100], 3)], vuoti
        assert list(frame.columns) == COLONNE and frame.index.name == "Open time"

        mercato["righe"][-1][8] = "1"  # it closed, and two more came
        mercato["righe"] += [[str(ts[-1] + k * q), "1", "2", "0.5", "1.5", "10", "0", "0", "1"] for k in (1, 2)]
        prima = len(chiamate)
        frame, nuove, _ = aggiorna_candele(chiama, "X", "15m", Path(cartella), dormite.append)
        assert nuove == 3 and len(frame) == len(ts) + 2
        assert len(chiamate) - prima == 1, "a re-run asks only for the newest page"
    assert all(d <= 1 for d in dormite[1:]) and sum(1 for d in dormite if d == PAUSA_S) >= 3
    print("selfcheck ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inst", nargs="*", help="INSTID:BAR, e.g. BTC-USDT:1Dutc; default: the bot's jobs")
    parser.add_argument("--funding", nargs="*", default=["BTC-USD_UM_XPERP-310404", "ETH-USD_UM_XPERP-310404"])
    parser.add_argument("--url", default=URL)
    parser.add_argument("--dir", default=str(MARKET_DATA_DIR / "okx"))
    parser.add_argument("--selfcheck", action="store_true")
    a = parser.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    chiama, cartella = chiamata_http(a.url), Path(a.dir)
    lavori = [tuple(x.split(":", 1)) for x in a.inst] if a.inst else LAVORI
    for inst, bar in lavori:
        frame, nuove, vuoti = aggiorna_candele(chiama, inst, bar, cartella)
        print(f"{inst} {bar}: {len(frame)} rows, {frame.index[0]} → {frame.index[-1]}, {nuove} new, {len(vuoti)} holes")
        for da, a_, n in vuoti[:5]:
            print(f"    hole: {n} candles missing between {da} and {a_}")
    for inst in a.funding:
        frame, nuove = aggiorna_funding(chiama, inst, cartella)
        primo, ultimo = (frame.index[0], frame.index[-1]) if len(frame) else ("-", "-")
        print(f"{inst} funding: {len(frame)} rates, {primo} → {ultimo}, {nuove} new")


if __name__ == "__main__":
    main()
