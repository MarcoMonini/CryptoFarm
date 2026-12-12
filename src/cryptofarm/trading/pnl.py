"""Conto del profitto e delle commissioni sui segnali prodotti dalle strategie.

Estratto da `simulator.py` senza modifiche. Entrambe le funzioni accoppiano i segnali per
indice: ha senso solo se la strategia li produce alternati, come nota `ai_model_simulation`.
Restituiscono la lista delle operazioni, non un totale.

In fondo stanno le due misure della **curva del capitale** -- drawdown e metriche annualizzate.
Vivevano in `scripts/strategy_sweep`, dove le importava anche `strategy_lab`; sono salite qui
quando e' servita una terza chiamante (`trading/rotation.py`), perche' la terza copia sarebbe
stata la prima occasione per farle divergere in silenzio."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Commissione per gamba, in percento: il costo **maker** dei futures USDⓈ-M di Binance al VIP 0
# (0,02%; 0,018% pagando in BNB). Base scelta con l'utente il 2026-12-01 al posto dello 0,1% spot
# taker usato fino ad allora: simulare con il costo peggiore scartava strategie che con l'ordine
# limite pagano. Attenzione al rovescio: il costo maker presuppone che l'ordine limite venga
# eseguito, e `maker_fills` dice quali lo sarebbero davvero. `config.FEE_PERCENT` ne e' una
# copia letterale (config non importa niente per disegno) e un test le tiene uguali.
FEE_PERCENT = 0.02

# Un segnale e' `(quando, prezzo)`, e puo' portare **altri elementi dopo**: la confluenza ci
# attacca la spiegazione di chi l'ha generato, che il grafico mostra al passaggio del mouse. Da
# qui lo `[:2]` su ogni scompattamento: il motore legge i due che gli servono e ignora il resto,
# invece di far cadere ogni strategia che voglia dire qualcosa in piu' del dove e del quando.


def simulate_trading_with_commisions(
    buy_signals: list, sell_signals: list, wallet: float = 100, fee_percent: float = FEE_PERCENT
):
    operations = []
    holding = False  # Flag che indica se stiamo detenendo l'asset
    quantity = 0.0  # Quantità dell'asset comprata
    working_wallet = wallet  # Capitale di partenza (USDT/USDC)
    # Converto fee_percent in forma decimale (es. 1% -> 0.01)
    fee_decimal = fee_percent / 100.0
    # Per semplicità, assumiamo che numero di buy_signals e sell_signals
    # siano (in media) abbinati, usando lo stesso indice i in parallelo.
    for i in range(len(buy_signals)):
        # Se NON stiamo detenendo nulla e c'è un segnale di BUY, compriamo
        if not holding and i < len(buy_signals):
            buy_time, buy_price = buy_signals[i][:2]
            if working_wallet > 0:
                # Paghiamo la commissione in USDT/USDC: se abbiamo working_wallet,
                # dopo la fee rimane working_wallet*(1 - fee_decimal) per comprare
                net_invested = working_wallet * (1 - fee_decimal)
                # quantità di crypto ottenuta
                quantity = net_invested / buy_price
                # Ora working_wallet = 0 (tutto investito)
                working_wallet = 0.0
                holding = True
        # Se ABBIAMO una posizione aperta e c'è un segnale di SELL, vendiamo
        if holding and i < len(sell_signals):
            sell_time, sell_price = sell_signals[i][:2]
            # Ricaviamo USDT vendendo la quantity di crypto
            gross_proceed = quantity * sell_price
            # Applichiamo la commissione di vendita
            # commissions = gross_proceed * fee_decimal
            net_proceed = gross_proceed * (1 - fee_decimal)
            # Profit: differenza fra l'incasso netto della vendita e quanto speso in fase di BUY,
            # commissioni comprese.
            cost_in_usd = (quantity * buy_price) * (1 + fee_decimal)  # spesa inziale
            profit = net_proceed - cost_in_usd
            # Aggiorniamo working_wallet
            working_wallet = net_proceed
            # Registriamo il trade in un'unica riga
            operations.append(
                {
                    "Buy_Time": buy_time,
                    "Buy_Price": buy_price,
                    "Sell_Time": sell_time,
                    "Sell_Price": sell_price,
                    "Quantity": quantity,
                    "Profit": profit,
                    "Wallet_After": working_wallet,
                }
            )
            # Resettiamo lo stato
            holding = False
            quantity = 0.0
    return operations


def simulate_trading_with_commisions_multiple_buy(
    buy_signals: list, sell_signals: list, wallet: float = 100, fee_percent: float = FEE_PERCENT
):
    operations = []
    holding = False  # Flag che indica se stiamo detenendo l'asset
    quantity = 0.0  # Quantità dell'asset comprata
    total_buy = 0
    working_wallet = wallet  # Capitale di partenza (USDT/USDC)
    # Converto fee_percent in forma decimale (es. 1% -> 0.01)
    fee_decimal = fee_percent / 100.0
    buy_percentage = 0.6
    # Per semplicità, assumiamo che numero di buy_signals e sell_signals
    # siano (in media) abbinati, usando lo stesso indice i in parallelo.
    s = 0
    b = 0
    while b < len(buy_signals):
        # for b in range(len(buy_signals)):
        # if i < len(buy_signals):
        buy_time, buy_price = buy_signals[b][:2]
        # if working_wallet > 0:
        # Paghiamo la commissione in USDT/USDC: se abbiamo working_wallet,
        # utilizzo metà del working wallet
        total_buy = working_wallet * buy_percentage
        net_invested = (working_wallet * buy_percentage) * (1 - fee_decimal)
        # quantità di crypto ottenuta
        quantity = net_invested / buy_price
        working_wallet -= working_wallet * buy_percentage
        holding = True
        next = b + 1
        while next < len(buy_signals):
            if s < len(sell_signals):
                buy_time, buy_price = buy_signals[next][:2]
                sell_time, sell_price = sell_signals[s][:2]
                if buy_time < sell_time:
                    # Paghiamo la commissione in USDT/USDC: se abbiamo working_wallet,
                    # utilizzo metà del working wallet
                    total_buy += working_wallet * buy_percentage
                    net_invested = (working_wallet * buy_percentage) * (1 - fee_decimal)
                    # quantità di crypto ottenuta
                    quantity += net_invested / buy_price
                    working_wallet -= working_wallet * buy_percentage
                    b = next
                else:
                    break
            else:
                break
            next += 1
        b += 1

        if holding and s < len(sell_signals):
            sell_time, sell_price = sell_signals[s][:2]
            # mean_cost = total_buy / quantity
            # Ricaviamo USDT vendendo la quantity di crypto
            gross_proceed = quantity * sell_price
            # Applichiamo la commissione di vendita
            # commissions = gross_proceed * fee_decimal
            net_proceed = gross_proceed * (1 - fee_decimal)
            # Calcoliamo il profit: differenza fra l'importo netto incassato e l'importo speso in fase di BUY
            # cost_in_usd = (quantity * buy_price) * (1 + fee_decimal)  # spesa inziale
            # profit = net_proceed - cost_in_usd
            profit = net_proceed - total_buy
            # Aggiorniamo working_wallet
            working_wallet += net_proceed
            # Registriamo il trade in un'unica riga
            operations.append(
                {
                    "Buy_Time": buy_time,
                    "Buy_Price": buy_price,
                    "Sell_Time": sell_time,
                    "Sell_Price": sell_price,
                    "Quantity": quantity,
                    "Profit": profit,
                    "Wallet_After": working_wallet,
                }
            )
            # Resettiamo lo stato
            holding = False
            quantity = 0.0
            s += 1

    return operations


# -------------------------------------------------------------------------------------------------
# Esecuzione maker: quali ordini limite sarebbero stati eseguiti davvero
# -------------------------------------------------------------------------------------------------

# Commissione taker per gamba dei futures USDⓈ-M di Binance al VIP 0. Serve solo a prezzare il
# ripiego: un'uscita il cui ordine limite non viene eseguito va chiusa comunque, a mercato.
TAKER_FEE_PERCENT = 0.05


def maker_fills(
    df: pd.DataFrame,
    buy_signals: list,
    sell_signals: list,
    patience: int = 1,
    entry_fallback: str = "skip",
    through: bool = True,
    maker_fee: float = FEE_PERCENT,
    taker_fee: float = TAKER_FEE_PERCENT,
) -> tuple[list, list, dict]:
    """Riscrive i segnali come li avrebbe eseguiti un ordine **limite** al prezzo del segnale.

    Il costo maker presuppone che l'ordine limite venga eseguito. Senza questo filtro i motori
    eseguono sempre al prezzo del segnale, cioe' assumono il costo maker *e* l'esecuzione certa del
    taker: il meglio dei due mondi, che non esiste. Per una strategia di momentum e' il caso peggiore,
    perche' l'ordine limite viene eseguito quando il prezzo torna indietro -- sui trade che vanno
    male -- e manca quelli che partono subito.

    Regola, per ogni segnale alla barra `t` al prezzo `p`:

    - **acquisto**: limite in acquisto a `p`, valido per le `patience` barre successive. Eseguito
      alla prima barra il cui minimo scende **sotto** `p` (`through=True`, prudente: toccare il
      prezzo non basta, in coda davanti ci sono altri) o lo tocca (`through=False`). Se non viene
      eseguito, con `entry_fallback="skip"` il trade non esiste e cade anche la sua uscita; con
      `"taker"` si entra al close dell'ultima barra di attesa pagando la differenza di commissione;
    - **vendita**: limite in vendita a `p`, eseguito se il massimo sale sopra `p`. Un'uscita non si
      puo' saltare: se non viene eseguita si chiude a mercato al close dell'ultima barra di attesa,
      pagando la commissione taker;
    - se il segnale opposto arriva al close di una barra **precedente** a quella dell'esecuzione,
      l'ordine si cancella e cadono entrambi. Sulla barra stessa dell'esecuzione no: l'ordine e'
      stato eseguito dentro la barra, prima che quel close esistesse.

    La differenza di commissione del ripiego taker (`taker_fee - maker_fee`) viene **incorporata nel
    prezzo** (piu' alto in acquisto, piu' basso in vendita), cosi' i motori esistenti, che conoscono
    una sola commissione, la pagano senza cambiare firma.

    I segnali vanno alternati, acquisto-vendita, come li accoppiano `simulate_trading_with_commisions`;
    eventuali elementi dopo `(quando, prezzo)` si conservano. Restituisce `(acquisti, vendite,
    conteggi)`, dove i conteggi dicono quanti ingressi e uscite sono stati eseguiti come maker, quanti
    ingressi sono caduti e quante uscite sono andate a mercato.
    """
    if entry_fallback not in ("skip", "taker"):
        raise ValueError(f"entry_fallback deve essere 'skip' o 'taker', non {entry_fallback!r}")
    patience = max(int(patience), 1)
    index = df.index
    lows = df["Low"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    n = len(df)
    surcharge = (taker_fee - maker_fee) / 100.0

    eventi = sorted(
        [(s[0], 0, s) for s in buy_signals] + [(s[0], 1, s) for s in sell_signals],
        key=lambda e: (e[0], e[1]),
    )
    conteggi = {"ingressi_maker": 0, "ingressi_taker": 0, "ingressi_caduti": 0, "uscite_maker": 0, "uscite_taker": 0}
    acquisti, vendite = [], []

    def _esegui(t: int, prezzo: float, compra: bool) -> int | None:
        """La prima barra dopo `t`, entro la pazienza, che attraversa il limite; altrimenti None."""
        for j in range(t + 1, min(t + patience, n - 1) + 1):
            if compra and (lows[j] < prezzo if through else lows[j] <= prezzo):
                return j
            if not compra and (highs[j] > prezzo if through else highs[j] >= prezzo):
                return j
        return None

    in_posizione = False
    ultima_uscita = -1  # barra dell'ultima uscita eseguita: prima di li' non si e' liberi di entrare
    k = 0
    while k < len(eventi):
        quando, lato, segnale = eventi[k]
        t = int(index.get_indexer([quando])[0])
        prezzo = float(segnale[1])
        resto = tuple(segnale[2:])
        if t < 0:
            raise KeyError(f"segnale fuori dalle candele: {quando}")
        if lato == 0 and not in_posizione:
            # Con pazienza > 1 l'uscita precedente puo' essere eseguita dopo questo segnale: l'ordine
            # d'ingresso parte solo quando la posizione e' davvero chiusa.
            t = max(t, ultima_uscita)
            j = _esegui(t, prezzo, compra=True)
            opposto = eventi[k + 1] if k + 1 < len(eventi) and eventi[k + 1][1] == 1 else None
            t_opposto = int(index.get_indexer([opposto[0]])[0]) if opposto else n
            ultima = min(t + patience, n - 1)
            # `<=`, non `<`: l'ordine si esegue *dentro* la barra `j`, prima del close su cui nasce il
            # segnale opposto. Con `<` cadevano proprio i trade che si invertono alla barra dopo --
            # i perdenti -- e il maker batteva il lordo: un'occhiata al futuro, trovata cosi'.
            if j is not None and j <= t_opposto:
                acquisti.append((index[j], prezzo, *resto))
                conteggi["ingressi_maker"] += 1
                in_posizione = True
            elif entry_fallback == "taker" and ultima < t_opposto and ultima > t:
                acquisti.append((index[ultima], closes[ultima] * (1 + surcharge), *resto))
                conteggi["ingressi_taker"] += 1
                in_posizione = True
            else:
                conteggi["ingressi_caduti"] += 1
                if opposto is not None:
                    k += 1  # cade anche l'uscita di un trade mai aperto
        elif lato == 1 and in_posizione:
            j = _esegui(t, prezzo, compra=False)
            if j is not None:
                vendite.append((index[j], prezzo, *resto))
                conteggi["uscite_maker"] += 1
            else:
                j = min(t + patience, n - 1)
                vendite.append((index[j], closes[j] * (1 - surcharge), *resto))
                conteggi["uscite_taker"] += 1
            ultima_uscita = j
            in_posizione = False
        k += 1
    return acquisti, vendite, conteggi


# -------------------------------------------------------------------------------------------------
# Posizioni con verso: long, flat, short
# -------------------------------------------------------------------------------------------------

# Costo di mantenimento giornaliero della posizione, in percentuale del nozionale. Su un conto
# spot non esiste; su un perpetuo e' il funding, che su Binance oscilla attorno allo 0,01% ogni
# otto ore -- 0,03% al giorno -- e che qui viene addebitato **a entrambi i versi**. Nella realta'
# il funding e' un trasferimento: chi sta dalla parte giusta lo incassa. Addebitarlo sempre e' la
# scelta prudente, ed evita di far dipendere il risultato di una strategia da una previsione sul
# segno del funding.
CARRY_DAILY_PERCENT = 0.03


def simulate_positions(
    events: list,
    wallet: float = 100,
    fee_percent: float = FEE_PERCENT,
    carry_daily_percent: float = CARRY_DAILY_PERCENT,
    leverage: float = 1.0,
) -> list:
    """Da una sequenza di cambi di posizione alle operazioni chiuse, con il verso.

    `events` e' una lista di `(timestamp, prezzo, obiettivo)` con obiettivo in `{+1, 0, -1}`:
    lungo, fuori, corto. Ogni elemento e' un **cambio** di stato, non uno stato ripetuto.

    Perche' non bastava `simulate_trading_with_commisions`: quella accoppia due liste separate per
    indice e conosce un solo verso. Una strategia che inverte la posizione -- da lungo a corto
    senza passare per il flat -- non e' rappresentabile in quel formato, e la vendita allo scoperto
    nemmeno.

    Convenzioni, tutte a leva 1:

    - il nozionale di ogni operazione e' il capitale disponibile moltiplicato per `leverage`
      (a leva 1, tutto il capitale, come nel simulatore storico). La leva serve a confrontare
      strategie con drawdown molto diversi: una che rende meta' del possesso passivo con un quarto
      del drawdown, portata a leva due, rende quanto il possesso passivo con meta' del suo rischio.
      Commissioni e mantenimento si pagano sul nozionale, quindi crescono con la leva;
    - la commissione si paga su entrambe le gambe, calcolata sul nozionale scambiato (all'uscita il
      nozionale e' cambiato con il prezzo);
    - il costo di mantenimento e' proporzionale ai giorni di posizione aperta;
    - se il capitale arriva a zero la simulazione si ferma: a leva 1 uno short viene azzerato
      quando il prezzo raddoppia, a leva 3 basta un movimento contrario di un terzo. Il conto non
      va sotto zero e la simulazione non prosegue: e' la liquidazione.

    La liquidazione qui e' valutata **alla chiusura dell'operazione**, non barra per barra: una
    posizione che va sotto zero a meta' corsa e torna sopra non viene liquidata come lo sarebbe
    davvero. E' un limite noto, e conta solo a leve alte.
    """
    operations = []
    fee = fee_percent / 100.0
    carry = carry_daily_percent / 100.0
    position = 0
    entry_price = 0.0
    entry_time = None
    notional = 0.0

    for timestamp, price, target in events:
        price = float(price)
        if target == position:
            continue
        if position != 0:
            days = (timestamp - entry_time).total_seconds() / 86400.0
            direction = 1 if position > 0 else -1
            gross = notional * direction * (price - entry_price) / entry_price
            fees = fee * notional * (1 + price / entry_price)
            carrying = carry * notional * days
            profit = gross - fees - carrying
            wallet = max(0.0, wallet + profit)
            operations.append(
                {
                    "Side": "long" if direction > 0 else "short",
                    "Buy_Time": entry_time,
                    "Buy_Price": entry_price,
                    "Sell_Time": timestamp,
                    "Sell_Price": price,
                    "Quantity": notional / entry_price,
                    "Profit": profit,
                    "Wallet_After": wallet,
                }
            )
            position = 0
            if wallet <= 0:
                break
        if target != 0:
            position = target
            entry_price = price
            entry_time = timestamp
            notional = wallet * leverage
    return operations


# ---------------------------------------------------------------------------------------------
# Misure della curva del capitale
# ---------------------------------------------------------------------------------------------


def drawdown(equity: np.ndarray) -> float:
    """La caduta peggiore dal massimo precedente, in percentuale."""
    peak = np.maximum.accumulate(equity)
    return float((1 - equity / peak).max() * 100)


def annualised(equity: np.ndarray, index: pd.DatetimeIndex) -> tuple[float, float, float]:
    """CAGR, volatilita' annualizzata e Sharpe (tasso privo di rischio zero) su rendimenti giornalieri.

    Il ricampionamento a un giorno serve a rendere confrontabili curve nate da barre diverse: senza,
    lo Sharpe di una strategia a 4h e quello di una a 1d non parlerebbero della stessa grandezza.
    """
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 24 * 3600)
    cagr = ((equity[-1] / equity[0]) ** (1 / years) - 1) * 100 if equity[-1] > 0 and years > 0 else float("nan")
    daily = pd.Series(equity, index=index).resample("1D").last().dropna().pct_change().dropna()
    if len(daily) < 2 or daily.std() == 0:
        return cagr, float("nan"), float("nan")
    volatility = float(daily.std() * np.sqrt(365) * 100)
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365))
    return cagr, volatility, sharpe


def finestre_contro_buy_hold(
    equity: np.ndarray, closes: np.ndarray, index: pd.DatetimeIndex, frequenza: str = "MS"
) -> pd.DataFrame:
    """Rendimento della strategia e del buy & hold **finestra per finestra** di calendario.

    Un solo confronto sull'intero periodo e' deciso dalla data d'inizio: partire prima di un rialzo
    del +7.947% lo rende imbattibile per chiunque stia fuori dal mercato una parte del tempo. Qui
    ogni finestra (`"MS"` mese, `"6MS"` semestre, qualunque frequenza di `resample`) riparte da zero:
    il rendimento e' quello dal valore di fine finestra precedente a quello di fine finestra, per la
    strategia e per l'asset tenuto. Le finestre non si sovrappongono, quindi si possono contare.

    Restituisce una riga per finestra con `strategia_%`, `buy_hold_%` ed `eccesso_%`.
    """
    serie = pd.DataFrame({"strategia": np.asarray(equity, dtype=float), "asset": closes}, index=index)
    fine = serie.resample(frequenza).last().dropna()
    inizio = pd.concat([serie.iloc[[0]], fine.iloc[:-1]])
    inizio.index = fine.index
    rendimenti = (fine / inizio - 1) * 100
    return pd.DataFrame(
        {
            "strategia_%": rendimenti["strategia"],
            "buy_hold_%": rendimenti["asset"],
            "eccesso_%": rendimenti["strategia"] - rendimenti["asset"],
        }
    )


def sintesi_contro_buy_hold(finestre: pd.DataFrame) -> dict:
    """Le quattro letture di `finestre_contro_buy_hold`, quelle che non dipendono dalla data d'inizio.

    - `eccesso_mediano_%` e `finestre_vinte_%`: batte il buy & hold con regolarita', o in un periodo
      solo?
    - `cattura_rialzi` e `cattura_ribassi`: il rendimento medio della strategia nelle finestre in cui
      l'asset sale (scende) diviso quello dell'asset nelle stesse. Una strategia che prende 0,6 dei
      rialzi e 0,3 dei ribassi perde quasi ogni finestra di mercato toro e vale comunque la pena:
      senza questa separazione le finestre di mercato toro premiano il buy & hold per costruzione.
    """
    su = finestre[finestre["buy_hold_%"] > 0]
    giu = finestre[finestre["buy_hold_%"] < 0]

    def _cattura(parte: pd.DataFrame) -> float:
        media = parte["buy_hold_%"].mean()
        return float(parte["strategia_%"].mean() / media) if len(parte) and media else float("nan")

    return {
        "finestre": int(len(finestre)),
        "eccesso_mediano_%": float(finestre["eccesso_%"].median()) if len(finestre) else float("nan"),
        "finestre_vinte_%": float((finestre["eccesso_%"] > 0).mean() * 100) if len(finestre) else float("nan"),
        "cattura_rialzi": _cattura(su),
        "cattura_ribassi": _cattura(giu),
    }


def etichetta_batch(quando: pd.Timestamp, mesi: int) -> tuple[str, int, int]:
    """Label, year and position within the year of the calendar batch of `mesi` months holding `quando`.

    Batches are anchored on 1 January, so 3 months are the quarters (`2018-Q2`), 6 the halves
    (`2018-H1`), 12 the years; any other length is labelled by its first month (`2018-05`).
    """
    posizione = (quando.month - 1) // mesi + 1
    if mesi == 3:
        testo = f"{quando.year}-Q{posizione}"
    elif mesi == 6:
        testo = f"{quando.year}-H{posizione}"
    elif mesi == 12:
        testo = f"{quando.year}"
    else:
        testo = f"{quando.year}-{(posizione - 1) * mesi + 1:02d}"
    return testo, int(quando.year), int(posizione)


def batch_estesi(
    indice: pd.DatetimeIndex,
    mesi: int,
    trade: list[tuple[int, int]] | list[list[tuple[int, int]]],
    inizio: int = 0,
) -> list[dict]:
    """Consecutive calendar batches of `mesi` months, each **extended until its open trade closes**.

    The project's standard comparison against buy & hold (user, 2026-12-03 and 2026-12-04): cut the
    history into batches anchored on 1 January (3 months = quarters, 6 = halves) and compare the
    strategy with holding the asset from each batch's start to its end. A batch whose nominal end
    falls inside a trade is **extended to that trade's exit bar**, and the next batch starts there;
    a batch that ends flat closes on its nominal date. So no batch drops a trade or marks one to an
    arbitrary price, and buy & hold is measured over exactly the same, possibly extended, dates.

    `trade` holds `(entry bar, exit bar)` pairs, the exit `-1` for a trade still open at the end —
    or several such lists, one per variant: the batches are then extended until **every** variant
    is flat, so variants compared side by side share their dates. Bars are positions in `indice`; a
    batch `(s, e)` is measured from the close of bar `s` to the close of bar `e`, and consecutive
    batches share their boundary bar. The nominal end of a batch is the last bar opening before the
    calendar boundary, whose close is the price at the boundary.

    Returns one dict per batch: `inizio`/`fine` (bars), `fine_nominale` (bar), `esteso`, and the
    `etichetta`, `anno`, `periodo` of the calendar batch its first bar falls in.
    """
    n = len(indice)
    if n == 0 or inizio >= n - 1:
        return []
    liste = trade if trade and isinstance(trade[0], list) else [trade]
    coppie = [c for lista in liste for c in lista]
    entrate = np.array([b for b, _ in coppie], dtype=np.int64)
    uscite = np.array([(n - 1 if x < 0 else x) for _, x in coppie], dtype=np.int64)

    primo = indice[inizio]
    ancora = pd.Timestamp(year=primo.year, month=1, day=1)
    confini = pd.date_range(ancora, indice[-1] + pd.DateOffset(months=mesi), freq=f"{mesi}MS")
    confini = [c for c in confini if primo < c <= indice[-1]]

    def _riga(s: int, e: int, nominale: int) -> dict:
        quando = indice[min(s + 1, n - 1)]  # bar `s` is the start price; the batch's first bar is the next
        testo, anno, periodo = etichetta_batch(quando, mesi)
        return {
            "inizio": s,
            "fine": e,
            "fine_nominale": nominale,
            "esteso": bool(e > nominale),
            "etichetta": testo,
            "anno": anno,
            "periodo": periodo,
        }

    batch, s = [], inizio
    for confine in confini:
        nominale = int(indice.searchsorted(confine)) - 1
        if nominale <= s:
            continue  # swallowed by an earlier extension
        e = nominale
        while len(entrate):
            aperti = (entrate <= e) & (uscite > e)
            if not aperti.any():
                break
            e = int(uscite[aperti].max())
        if e >= n - 1:
            # The trade straddling this boundary is still open at the end, or closes on the last
            # bar: this batch is the last one.
            batch.append(_riga(s, n - 1, nominale))
            s = n - 1
            break
        batch.append(_riga(s, e, nominale))
        s = e
    if s < n - 1:
        batch.append(_riga(s, n - 1, n - 1))
    return batch


def calmar(equity: np.ndarray, index: pd.DatetimeIndex) -> float:
    """CAGR diviso drawdown massimo: quanto rende per ogni punto di caduta sopportata."""
    cagr, _, _ = annualised(np.asarray(equity, dtype=float), index)
    dd = drawdown(np.asarray(equity, dtype=float))
    return float(cagr / dd) if dd > 0 and np.isfinite(cagr) else float("nan")
