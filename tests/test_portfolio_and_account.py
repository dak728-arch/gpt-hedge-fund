from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from hedgefund.account import Account, fill_after
from hedgefund.config import PortfolioConfig
from hedgefund.portfolio import choose_holdings, weigh

CFG = PortfolioConfig(starting_cash=1000, positions=10, max_weight=0.15, max_sector_weight=0.30, max_per_sector=3,
                      sell_rank=20, max_swaps=3, min_trade=0.01, cost_bps=5)
RANKING = [f"S{i}" for i in range(60)]
SECTORS = {t: f"sector{i % 6}" for i, t in enumerate(RANKING)}


def test_fresh_portfolio_takes_the_top_ranked():
    assert choose_holdings(RANKING, SECTORS, [], CFG) == RANKING[:10]


def test_one_hot_sector_cannot_take_over():
    sectors = SECTORS | {t: "Energy" for t in RANKING[:10]}
    chosen = choose_holdings(RANKING, sectors, [], CFG)
    assert sum(sectors[t] == "Energy" for t in chosen) == 3 and len(chosen) == 10


def test_no_trades_are_forced_when_holdings_still_rank_well():
    held = RANKING[8:18]  # none are in the top 8, all are inside sell_rank
    assert choose_holdings(RANKING, SECTORS, held, CFG) == held


def test_at_most_max_swaps_and_the_worst_go_first():
    held = RANKING[30:40]
    chosen = choose_holdings(RANKING, SECTORS, held, CFG)
    assert set(held) - set(chosen) == {"S37", "S38", "S39"} and len(chosen) == 10


def test_removed_from_index_is_sold_but_missing_score_is_kept():
    held = ["GONE", "S50"]
    chosen = choose_holdings([t for t in RANKING if t != "S50"], SECTORS, held, CFG)
    assert "GONE" not in chosen and "S50" in chosen


def test_weights_always_respect_the_caps():
    rng = np.random.default_rng(0)
    for _ in range(300):
        names = list(rng.choice(RANKING, 10, replace=False))
        w = weigh(names, pd.Series(rng.uniform(0.05, 1.5, 10), names), SECTORS, CFG)
        by_sector = w.groupby(pd.Series(SECTORS).reindex(names)).sum()
        assert w.max() <= 0.15 + 1e-9 and by_sector.max() <= 0.30 + 1e-9 and w.sum() <= 1 + 1e-9 and (w > 0).all()


def test_steadier_stock_gets_more_and_everything_is_invested_when_possible():
    names = RANKING[:10]
    w = weigh(names, pd.Series(np.linspace(0.2, 0.4, 10), names), SECTORS, CFG)
    assert w.iloc[0] > w.iloc[-1] and w.sum() == pytest.approx(1)


def market(opens, closes, dividends=None, splits=None):
    days = pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22"])
    def frame(d):
        return pd.DataFrame({t: (d or {}).get(t, [0.0] * 3) for t in opens}, index=days, dtype=float)
    return {"Open": frame(opens), "Close": frame(closes), "Dividends": frame(dividends), "Stock Splits": frame(splits)}


def test_trades_fill_at_the_next_open_and_never_the_decision_price():
    a = Account(cash=1000, pending={"fill_after": "2026-12-18", "weights": {"A": 0.5}})
    a.roll_forward(market({"A": [10, 20, 30]}, {"A": [11, 21, 31]}), 0.01, 0)
    assert a.shares["A"] == 25 and a.cash == 500 and a.pending is None
    assert a.trades[0]["price"] == 20 and a.trades[0]["date"] == "2026-12-21"
    assert a.history[-1] == {"date": "2026-12-22", "value": 500 + 25 * 31}


def test_order_waits_when_there_is_no_new_trading_day():
    a = Account(cash=1000, pending={"fill_after": "2026-12-22", "weights": {"A": 0.5}})
    a.roll_forward(market({"A": [10, 20, 30]}, {"A": [11, 21, 31]}), 0.01, 5)
    assert a.pending and not a.shares


def test_costs_are_charged_and_cash_never_goes_negative():
    a = Account(cash=1000, pending={"fill_after": "2026-12-18", "weights": {"A": 0.5, "B": 0.5}})
    p = {"A": [10, 10, 10], "B": [5, 5, 5]}
    a.roll_forward(market(p, p), 0.01, 5)
    assert a.cash >= 0 and a.history[-1]["value"] == pytest.approx(1000 / 1.0005, abs=0.01)


def test_full_sale_leaves_no_leftover_shares():
    a = Account(cash=0, shares={"A": 100 / 3}, synced="2026-12-18", pending={"fill_after": "2026-12-18", "weights": {"B": 1.0}})
    p = {"A": [9, 9, 9], "B": [7, 7, 7]}
    a.roll_forward(market(p, p), 0.01, 5)
    assert list(a.shares) == ["B"]


def test_split_does_not_change_value():
    # Yahoo shows the old $100 price as $50 after a 2-for-1 split
    a = Account(cash=0, shares={"A": 10}, synced="2026-12-18")
    p = {"A": [50, 50, 50]}
    a.roll_forward(market(p, p, splits={"A": [0, 2, 0]}), 0.01, 5)
    assert a.history[-1]["value"] == 1000


def test_dividends_go_only_to_shares_owned_at_the_time():
    a = Account(cash=0, shares={"A": 10}, synced="2026-12-18", pending={"fill_after": "2026-12-18", "weights": {"B": 1.0}})
    p = {"A": [10, 10, 10], "B": [10, 10, 10]}
    # A pays on the day it is sold (still ours). B pays on the day it is bought (not ours yet), then again the day after.
    a.roll_forward(market(p, p, dividends={"A": [0, 1, 0], "B": [0, 1, 2]}), 0.01, 0)
    assert a.shares["B"] == pytest.approx(11) and a.cash == pytest.approx(22)


def test_small_resizes_are_skipped():
    a = Account(cash=505, shares={"A": 49.5}, synced="2026-12-18", pending={"fill_after": "2026-12-18", "weights": {"A": 0.5}})
    p = {"A": [10, 10, 10]}
    a.roll_forward(market(p, p), 0.01, 5)
    assert a.trades == []


def test_missing_price_for_a_holding_stops_the_run():
    a = Account(cash=0, shares={"A": 1}, synced="2026-12-18")
    p = {"A": [np.nan] * 3}
    with pytest.raises(RuntimeError):
        a.roll_forward(market(p, p), 0.01, 5)


def test_account_survives_saving(tmp_path):
    a = Account(cash=5, shares={"A": 1.5}, synced="2026-12-18")
    a.save(tmp_path / "x" / "a.json")
    assert Account.load(tmp_path / "x" / "a.json", 1000) == a


@pytest.mark.parametrize("now, last_past_open", [
    (datetime(2026, 12, 28, 9, 0), "2026-12-27"),   # before the bell: today's open is still ahead of us
    (datetime(2026, 12, 28, 9, 30), "2026-12-28"),  # after the bell: today's open has gone
    (datetime(2026, 12, 26, 12, 0), "2026-12-26"),  # Saturday: fills Monday
])
def test_an_open_that_already_happened_is_never_used(now, last_past_open):
    assert fill_after(now) == last_past_open


def test_amount_paid_survives_splits_and_partial_sales():
    a = Account(cash=0, shares={"A": 10}, paid={"A": 600}, synced="2026-12-18",
                pending={"fill_after": "2026-12-18", "weights": {"A": 0.5}})
    p = {"A": [50, 50, 60]}
    a.roll_forward(market(p, p, splits={"A": [0, 2, 0]}), 0.01, 0)
    # 20 shares after the split, half sold: half of the $600 is left, and what we hold is worth $600
    assert a.shares["A"] == 10 and a.paid["A"] == 300 and a.marks["A"] == 60
