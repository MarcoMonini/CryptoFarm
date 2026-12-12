"""Batch backtest of «ATR Bands» against buy & hold, from the command line.

The project's standard comparison (`.claude/docs/batch-backtest.md`): the whole local store cut into
calendar batches of 3 and 6 months, each extended until its open trade closes, the strategy with and
without the bear-market gate G against holding the asset over the same dates. The library is
`cryptofarm.trading.batch_backtest`; this script reads the store, runs it, prints the summary and
saves everything under `reports/batch_backtest/<run>/`, where the page («ATR Bands» → «Batch
backtest») can read it back.

    python -m scripts.atr_batch_backtest                                  # BTCUSDT 15m, the whole store
    python -m scripts.atr_batch_backtest --update                         # refresh the store first
    python -m scripts.atr_batch_backtest --symbol BTCUSDT ETHUSDT --interval 1h
    python -m scripts.atr_batch_backtest --since 2019-01-01 --until 2024-12-31 --months 3 6 12
    python -m scripts.atr_batch_backtest --execution chiusura --atr-multiplier 2.5 --gate-sma 200
    python -m scripts.atr_batch_backtest --selfcheck                      # without the store
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cryptofarm import paths
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading.strategies import ATR_BANDS_EXECUTIONS


def argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    base = bb.Configurazione()
    p = argparse.ArgumentParser(
        description="Batch backtest of «ATR Bands» against buy & hold (3- and 6-month batches, extended "
        "until the open trade closes), with and without the bear-market gate G.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--symbol", nargs="+", default=[base.simbolo], help="one run per symbol")
    p.add_argument("--interval", default=base.intervallo, help="any multiple of 5m: 15m, 30m, 1h, 4h, 1d")
    p.add_argument("--since", default=None, help="first day, YYYY-MM-DD (default: first candle of the store)")
    p.add_argument("--until", default=None, help="last day, YYYY-MM-DD, inclusive (default: last candle)")
    p.add_argument("--months", nargs="+", type=int, default=list(base.durate), help="batch lengths, dividing 12")
    p.add_argument("--execution", default=base.esecuzione, choices=ATR_BANDS_EXECUTIONS)
    p.add_argument("--kama-window", type=int, default=base.kama_window)
    p.add_argument("--kama-pow1", type=int, default=base.kama_pow1)
    p.add_argument("--kama-pow2", type=int, default=base.kama_pow2)
    p.add_argument("--atr-window", type=int, default=base.atr_window)
    p.add_argument("--atr-multiplier", type=float, default=base.atr_multiplier)
    p.add_argument(
        "--stop",
        default=base.stop or "nessuno",
        choices=("nessuno", "atr", "percentuale"),
        help="defensive stop: a close under KAMA − k·ATR or under the entry − p%%, then no entry until KAMA",
    )
    p.add_argument("--stop-atr", type=float, default=base.stop_atr, help="k of the ATR stop")
    p.add_argument("--stop-percent", type=float, default=base.stop_percent, help="p of the % stop")
    p.add_argument(
        "--turtle",
        action=argparse.BooleanOptionalAction,
        default=base.turtle,
        help="hold past the upper band while BTC's daily Turtle flag is on (default on; --no-turtle turns it off)",
    )
    p.add_argument(
        "--side",
        default=base.verso,
        choices=bb.VERSI,
        help="long (the main strategy) or short (every rule mirrored, entries only while G is closed; "
        ".claude/docs/atr-short.md)",
    )
    p.add_argument("--gate-sma", type=int, default=base.gate_media, help="days of the gate's daily mean")
    p.add_argument("--gate-symbol", default=base.gate_riferimento, help="the gate's daily reference")
    p.add_argument("--fee", type=float, default=None, help="fee per leg in %%, overriding the execution's own")
    p.add_argument("--controls", type=int, default=base.controlli, help="block shifts of the matched-exposure control")
    p.add_argument("--seed", type=int, default=base.seme)
    p.add_argument("--warmup", type=int, default=None, help="warm-up bars (default: 3 × the longest window)")
    p.add_argument("--update", action="store_true", help="download/refresh the symbols and the gate reference first")
    p.add_argument("--store-dir", default=None, help=f"candle store (default: {paths.MARKET_DATA_DIR})")
    p.add_argument("--output", default=None, help=f"folder for the runs (default: {bb.cartella_risultati()})")
    p.add_argument("--no-save", action="store_true", help="print only, write nothing")
    p.add_argument("--selfcheck", action="store_true", help="run on synthetic candles, without the store")
    return p.parse_args(argv)


def configurazione(a: argparse.Namespace, simbolo: str) -> bb.Configurazione:
    return bb.Configurazione(
        simbolo=simbolo,
        intervallo=a.interval,
        inizio=a.since,
        fine=a.until,
        durate=tuple(a.months),
        esecuzione=a.execution,
        kama_window=a.kama_window,
        kama_pow1=a.kama_pow1,
        kama_pow2=a.kama_pow2,
        atr_window=a.atr_window,
        atr_multiplier=a.atr_multiplier,
        stop=None if a.stop == "nessuno" else a.stop,
        stop_atr=a.stop_atr,
        stop_percent=a.stop_percent,
        turtle=a.turtle,
        gate_media=a.gate_sma,
        gate_riferimento=a.gate_symbol,
        commissione=a.fee,
        controlli=a.controls,
        seme=a.seed,
        riscaldamento=a.warmup,
        verso=a.side,
    )


def stampa(ris: bb.Risultato) -> None:
    cfg, meta = ris.configurazione, ris.meta
    print(
        f"\n=== {cfg.simbolo} {cfg.intervallo} · {cfg.verso} · {meta['run_da']} → {meta['run_a']} · "
        f"execution {cfg.esecuzione}"
    )
    if not meta["gate_disponibile"]:
        print(f"    ! no {cfg.gate_riferimento} daily candles in the store: G never opens")
    print(bb.tabella_sintesi(ris.sintesi, cfg.verso).round(2).to_string(index=False))
    for _, r in ris.sintesi[ris.sintesi["variante"] == "atr"].iterrows():
        print(
            f"    {int(r['durata_mesi'])} months: G {'would have blocked' if cfg.verso == 'short' else 'blocked'} "
            f"{int(r['bloccati_da_g'])} trades ({int(r['bloccati_vincenti'])} winners), compounded net "
            f"{r['bloccati_netto_%']:.2f}%"
        )


def selfcheck() -> None:
    """The whole path on synthetic candles: run, invariants, save, read back."""
    from cryptofarm.data.klines import resample_klines

    rng = np.random.default_rng(3)
    n = 400 * 96
    passi = rng.normal(0, 0.004, n)
    chiusure = 10_000 * np.exp(np.cumsum(passi))
    apertura = np.r_[10_000.0, chiusure[:-1]]
    escursione = np.abs(rng.normal(0, 0.002, n)) * chiusure
    candele = pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(apertura, chiusure) + escursione,
            "Low": np.minimum(apertura, chiusure) - escursione,
            "Close": chiusure,
            "Volume": 1.0,
        },
        index=pd.date_range("2017-08-17", periods=n, freq="15min", name="Open time"),
    )
    ris = bb.esegui(bb.Configurazione(controlli=20), candele, resample_klines(candele, "1d"))
    for mesi in ris.configurazione.durate:
        parte = ris.batch[(ris.batch["durata_mesi"] == mesi) & (ris.batch["variante"] == "atr")]
        assert (
            parte["fine"].iloc[:-1].to_numpy() == parte["inizio"].iloc[1:].to_numpy()
        ).all(), "batches not contiguous"
        composto = (np.prod(1 + parte["strategia_%"] / 100) - 1) * 100
        totale = (ris.curve["equity_atr"].iloc[-1] / ris.curve["equity_atr"].iloc[0] - 1) * 100
        assert abs(composto - totale) < 1e-6, "batches do not chain to the whole curve"
    assert not ris.trade[(ris.trade["variante"] == "atr_g") & ~ris.trade["gate_all_entrata"].astype(bool)].shape[0]
    with tempfile.TemporaryDirectory() as cartella:
        letto = bb.carica(bb.salva(ris, Path(cartella) / "run"))
        pd.testing.assert_frame_equal(letto.sintesi, ris.sintesi, check_dtype=False)
        assert len(letto.curve) == len(ris.curve)
    stampa(ris)
    print(f"\nselfcheck ok — {len(ris.trade)} trades, {len(ris.batch)} batch rows")


def main(argv: list[str] | None = None) -> int:
    a = argomenti(argv)
    if a.selfcheck:
        selfcheck()
        return 0
    store = Path(a.store_dir) if a.store_dir else None
    if a.update:
        from cryptofarm.data.klines import update_store

        update_store(sorted({*a.symbol, a.gate_symbol}), store_dir=store or paths.MARKET_DATA_DIR)
    codice = 0
    for simbolo in a.symbol:
        cfg = configurazione(a, simbolo)
        inizio = time.time()
        candele, giornaliere = bb.carica_dati(cfg, store)
        if candele.empty:
            print(
                f"{simbolo}: not in the local store — run "
                f"`python -m cryptofarm.data.klines --update --symbols {simbolo}`"
            )
            codice = 1
            continue
        try:
            ris = bb.esegui(cfg, candele, giornaliere)
        except ValueError as errore:
            print(f"{simbolo}: {errore}")
            codice = 1
            continue
        stampa(ris)
        if not a.no_save:
            base = Path(a.output) if a.output else None
            cartella = bb.salva(ris, base / bb.nome_run(cfg, ris.meta) if base else None)
            print(f"    saved in {cartella}  ({time.time() - inizio:.1f} s)")
    return codice


if __name__ == "__main__":
    sys.exit(main())
