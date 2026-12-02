# `assets/` — images for the root README

Static images referenced by [`../README.md`](../README.md). Nothing in the package or the tests reads
them.

| file | what it shows |
|---|---|
| `simulator-indicators.png` | the simulator, single-asset view, BTC/USDC 15m over 240 hours with **no strategy selected**: every available indicator on the candles, RSI and Stochastic panels below. The sidebar shows the condition of a clone and of the public service: «AI Model» is not listed because `models/` holds no artifact |
| `simulator-trades.png` | the same page with **ATR Bands** on BTC/USDC 15m over 2,000 hours (Sep → Nov 2026): KAMA and its ATR bands, buy/sell markers, and the result — 7 trades, −13.34 USDC on a 100 USDC wallet, 42.9% win rate, at the 0.1% fee per side the page hardcoded before 2026-12-01 (the maker base is 0.02%) |

Screenshots taken on 2026-12-01. They are illustrations of the page, not measurements: the numbers
that count are in `.claude/docs/`.
