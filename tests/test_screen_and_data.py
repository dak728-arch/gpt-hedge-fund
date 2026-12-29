from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from hedgefund import data
from hedgefund.screen import drop_duplicate_share_classes, pick_finalists, price_features, rank_stocks


def test_share_classes_of_one_company_are_merged():
    uni = pd.DataFrame({"cik": [1, 1, 2]}, index=["GOOG", "GOOGL", "FOX"])
    kept = drop_duplicate_share_classes(uni, pd.Series({"GOOG": 5, "GOOGL": 9}))
    assert list(kept.index) == ["GOOGL", "FOX"]


def make_stocks(n=10):
    v = np.arange(1, n + 1, dtype=float)
    return pd.DataFrame({
        "sector": ["Energy"] * (n // 2) + ["Financials"] * (n - n // 2), "last_close": 100.0, "forward_eps": v,
        "free_cash_flow": v, "market_cap": 100.0, "momentum": v / 10, "return_on_equity": v, "operating_margin": v,
        "debt_to_equity": v[::-1],
    }, index=[f"S{i}" for i in range(n)])


def test_ranking_is_relative_to_sector():
    ranked = rank_stocks(make_stocks())
    # the best stock of each sector ties at the top even though their raw numbers differ
    assert set(ranked.index[:2]) == {"S4", "S9"}
    assert ranked["screen_score"].iloc[0] == ranked["screen_score"].iloc[1] == 100


def test_stock_with_only_one_factor_is_not_ranked():
    df = make_stocks()
    df.loc["S0", ["forward_eps", "free_cash_flow", "momentum"]] = np.nan
    ranked = rank_stocks(df)
    assert np.isnan(ranked.at["S0", "screen_score"])
    assert "S0" not in pick_finalists(ranked, 10, [])
    assert "S0" in pick_finalists(ranked, 3, ["S0"])  # still shown to the LLM if we own it


def test_momentum_skips_the_latest_month():
    days = pd.bdate_range("2025-01-01", periods=260)
    p = pd.Series(100.0, index=days)
    p.iloc[-10:] = 200.0  # a jump in the last two weeks must not count
    frame = p.to_frame("A")
    f = price_features({"Adj Close": frame, "Close": frame, "Volume": frame})
    assert f.at["A", "momentum"] == 0
    assert f.at["A", "return_1m"] == 1


def test_unfinished_trading_day_is_dropped():
    df = pd.DataFrame({"A": [1, 2]}, index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
    assert len(data.drop_unfinished_day(df, datetime(2026, 12, 28, 11, 0))) == 1
    assert len(data.drop_unfinished_day(df, datetime(2026, 12, 28, 17, 0))) == 2
    assert len(data.drop_unfinished_day(df, datetime(2026, 12, 29, 9, 0))) == 2


def test_news_search_uses_company_name_and_is_encoded():
    assert data.company_query("Alphabet Inc. (Class A)") == '"Alphabet Inc." stock'
    assert " " not in data.news_url('"AT&T" stock', 7) and "%26" in data.news_url('"AT&T" stock', 7)


def test_recent_events_filters_dates_and_stops_at_deaths():
    html = """<div class="mw-parser-output"><h2>Events</h2><ul><li>January 5 – Old news.</li>
    <li>December 5 – Big news.[ 12 ]</li><li>Not dated</li></ul><h2>Deaths</h2><ul><li>December 6 – Someone</li></ul></div>"""
    got = data.parse_recent_events(html, 2026, date(2026, 11, 1), date(2026, 12, 28))
    assert got == ["2026 December 5 – Big news."]


def test_indicators_survive_one_failing():
    def get(code):
        if code == "UNRATE":
            raise OSError
        return pd.Series(np.arange(1, 37, dtype=float), index=pd.date_range("2024-01-01", periods=36, freq="MS"))
    lines = data.describe_indicators(get)
    assert "unavailable" in lines[1] and "change over 3 months +3.00" in lines[2]


def fake_download(refuse_first):
    """Refuses some stocks on the first request, the way Yahoo's rate limit does."""
    calls = []

    def download(tickers):
        got = [t for t in tickers if calls or t not in refuse_first]
        calls.append(list(tickers))
        cols = pd.MultiIndex.from_product([data.PRICE_FIELDS, got])
        return pd.DataFrame(1.0, index=pd.bdate_range("2026-12-01", periods=5), columns=cols)
    return download, calls


def test_refused_prices_are_retried():
    names = [f"T{i}" for i in range(10)]
    download, calls = fake_download(set(names[:6]))
    prices = data.fetch_prices(names, download, sleep=lambda s: None, log=lambda *_: None)
    assert prices["Close"].notna().all().all() and list(prices["Close"].columns) == names
    assert calls[1] == names[:6]  # only the missing ones are requested again


def test_mostly_missing_prices_stop_the_run():
    names = [f"T{i}" for i in range(10)]
    def download(tickers):
        return fake_download(set(names[1:]))[0](tickers)
    with pytest.raises(RuntimeError, match="only returned prices for 10%"):
        data.fetch_prices(names, download, sleep=lambda s: None, log=lambda *_: None)


def test_stock_without_a_price_is_not_ranked():
    df = make_stocks()
    df.loc["S4", "last_close"] = np.nan
    assert np.isnan(rank_stocks(df).at["S4", "screen_score"])
