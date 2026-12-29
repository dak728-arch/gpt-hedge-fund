import numpy as np
import pandas as pd
import pytest

from hedgefund import tracking
from hedgefund.account import Account

DAYS = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"])


def prices(n=4):
    def f(**cols):
        return pd.DataFrame(cols, index=DAYS, dtype=float).iloc[:n]
    zero = f(SPY=[0] * 4, RSP=[0] * 4, A=[0] * 4)
    close = f(SPY=[100, 110, 99, 99], RSP=[50, 50, 50, 50], A=[10, 12, 12, 15])
    # SPY pays a 10% dividend on Dec 31: its price is flat but owners gained
    adjusted = f(SPY=[90, 99, 89.1, 98.01], RSP=[50, 50, 50, 50], A=[10, 12, 12, 15])
    return {"Open": f(SPY=[100, 105, 100, 99], RSP=[50, 50, 50, 50], A=[10, 10, 12, 12]), "Close": close,
            "Adj Close": adjusted, "Dividends": zero, "Stock Splits": zero}


def fresh():
    return {s: Account(cash=1000, synced="2026-12-28", history=[{"date": "2026-12-28", "value": 1000}],
                       pending={"prices_through": "2026-12-28", "fill_after": "2026-12-28", "weights": {"A": w}})
            for s, w in (("llm", 1.0), ("baseline", 0.5))}


def roll(accounts, p):
    for a in accounts.values():
        a.roll_forward(p, 0.01, 0)
    return accounts


def test_everyone_starts_at_the_same_opening_bell(tmp_path):
    (tmp_path / "state").mkdir()
    got = tracking.update(tmp_path, roll(fresh(), prices()), prices(), 1000, 0)
    table = pd.read_csv(tmp_path / "performance" / "daily.csv", index_col="date")
    assert (table.iloc[0] == 1000).all()
    assert table["llm"].tolist() == [1000, 1200, 1200, 1500]
    assert table["SPY"].tolist() == pytest.approx([1000, 1000 * 110 / 105, 1000 * 99 / 105, 1000 * 99 / 105 * 1.1], abs=0.01)
    assert got["portfolios"]["SPY"]["max_drawdown"] == pytest.approx(-0.1)
    assert got["comparisons"]["llm_vs_baseline"]["return_gap"] == pytest.approx(0.25)
    assert got["comparisons"]["llm_vs_SPY"]["verdict"] == "too early to tell"


def test_updating_daily_or_all_at_once_gives_the_same_answer(tmp_path):
    results = []
    for name, steps in (("daily", [1, 2, 3, 3, 4]), ("once", [4])):
        root, accounts = tmp_path / name, fresh()
        (root / "state").mkdir(parents=True)
        for n in steps:
            tracking.update(root, roll(accounts, prices(n)), prices(n), 1000, 0)
        results.append((root / "performance" / "daily.csv").read_text())
    assert results[0] == results[1]


def test_nothing_is_reported_before_the_first_trade(tmp_path):
    assert tracking.update(tmp_path, fresh(), prices(1), 1000, 0) is None
    assert "No trades have filled" in tracking.describe(None)


def test_verdicts_need_enough_days_and_a_clear_gap():
    rng = np.random.default_rng(0)
    def verdict(days, edge):
        noise = rng.normal(0, 0.01, (days + 1, 4))
        noise[:, 0] = noise[:, 1] + edge + rng.normal(0, 0.001, days + 1)
        table = pd.DataFrame(1000 * np.exp(noise.cumsum(axis=0)), columns=["llm", "baseline", "SPY", "RSP"],
                             index=[str(i) for i in range(days + 1)])
        return tracking.summarise(table, {})["comparisons"]["llm_vs_baseline"]["verdict"]
    assert verdict(30, 0.01) == "too early to tell"
    assert verdict(100, 0.01) == "unlikely to be luck alone"
    assert verdict(100, 0.0) == "could easily be luck"
