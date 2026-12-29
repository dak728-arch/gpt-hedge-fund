"""A simulated brokerage account. No real money and no real broker.

Trades are filled at the first market open AFTER the decision was finished, so the results never
assume we traded at a price from before we had read the news.
"""
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


def fill_after(now: datetime) -> str:
    """The last day whose opening price is already in the past. now must be New York time."""
    opened = (now.hour, now.minute) >= (9, 30)
    return (now.date() if opened else now.date() - timedelta(days=1)).isoformat()


@dataclass
class Account:
    cash: float
    shares: dict[str, float] = field(default_factory=dict)
    synced: str | None = None      # last date whose prices, splits and dividends are included
    pending: dict | None = None    # {"prices_through": date, "fill_after": date, "weights": {ticker: weight}}
    trades: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    paid: dict[str, float] = field(default_factory=dict)    # dollars paid for the shares we still hold, costs included
    marks: dict[str, float] = field(default_factory=dict)   # latest closing price of each holding

    @classmethod
    def load(cls, path: Path, starting_cash: float) -> "Account":
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else cls(cash=float(starting_cash))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        temp.replace(path)  # never leaves a half-written account behind

    def value(self, prices: pd.Series) -> float:
        missing = [t for t in self.shares if pd.isna(prices.get(t))]
        if missing:
            raise RuntimeError(f"No price for holdings {missing}")
        return self.cash + sum(n * float(prices[t]) for t, n in self.shares.items())

    def _pay_dividends(self, dividends: pd.DataFrame) -> None:
        for t, n in self.shares.items():
            if t in dividends:
                self.cash += n * float(dividends[t].fillna(0).sum())

    def _fill(self, weights: dict, opens: pd.Series, day: str, min_trade: float, cost_bps: float) -> None:
        cost = cost_bps / 10_000
        equity = self.value(opens)
        orders = {}
        for t in sorted(set(weights) | set(self.shares)):
            if pd.isna(opens.get(t)):
                continue  # cannot buy without a price; the money stays in cash
            price, have = float(opens[t]), self.shares.get(t, 0.0)
            change = weights.get(t, 0.0) * equity - have * price
            is_resize = have > 0 and weights.get(t, 0.0) > 0
            if abs(change) > 1e-9 and not (is_resize and abs(change) < min_trade * equity):
                orders[t] = (change, price)

        def record(t, n, price):
            fee = abs(n) * price * cost
            self.cash -= n * price + fee
            had = self.shares.get(t, 0.0)
            left = had + n
            if n > 0:
                self.paid[t] = self.paid.get(t, 0.0) + n * price + fee
            elif had:
                self.paid[t] = self.paid.get(t, 0.0) * left / had
            if weights.get(t, 0.0) == 0:
                self.shares.pop(t, None)
                self.paid.pop(t, None)
            else:
                self.shares[t] = left
            self.trades.append({"date": day, "ticker": t, "side": "BUY" if n > 0 else "SELL",
                                "shares": abs(n), "price": price, "cost": fee})

        for t, (change, price) in orders.items():
            if change < 0:
                record(t, -self.shares[t] if weights.get(t, 0.0) == 0 else change / price, price)
        buys = {t: o for t, o in orders.items() if o[0] > 0}
        needed = sum(c for c, _ in buys.values()) * (1 + cost)
        scale = min(1.0, self.cash / needed) if needed else 1.0
        for t, (change, price) in buys.items():
            record(t, change * scale / price, price)
        self.cash = 0.0 if abs(self.cash) < 1e-6 else self.cash

    def roll_forward(self, prices: dict[str, pd.DataFrame], min_trade: float, cost_bps: float) -> None:
        """Replay each new trading day: splits, dividends, any waiting trades, then the closing value."""
        opens, closes = prices["Open"], prices["Close"].ffill(limit=3)
        dividends, splits = prices["Dividends"], prices["Stock Splits"]
        latest = closes.index[-1]
        cursor = pd.Timestamp(self.synced or (self.pending or {}).get("fill_after") or latest)
        if self.shares and cursor < closes.index[0]:
            raise RuntimeError("The account is older than the downloaded price history")

        # Yahoo restates old prices for later splits, so share counts must be restated first.
        for t in list(self.shares):
            if t in splits:
                for ratio in splits.loc[splits.index > cursor, t].dropna():
                    if ratio > 0:
                        self.shares[t] *= float(ratio)

        for day in closes.index[closes.index > cursor]:
            self._pay_dividends(dividends.loc[[day]])  # before trading: they belong to yesterday's owner
            if self.pending and day > pd.Timestamp(self.pending["fill_after"]):
                self._fill(self.pending["weights"], opens.loc[day], day.date().isoformat(), min_trade, cost_bps)
                self.pending = None
            self._record(day, closes)
        if not self.history:
            self._record(latest, closes)
        self.marks = {t: round(float(closes.at[latest, t]), 4) for t in self.shares}
        self.synced = latest.date().isoformat()

    def _record(self, day: pd.Timestamp, closes: pd.DataFrame) -> None:
        self.history.append({"date": day.date().isoformat(), "value": round(self.value(closes.loc[day]), 2)})
