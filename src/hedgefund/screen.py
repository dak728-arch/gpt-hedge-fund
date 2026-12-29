"""The 'resume screen': plain maths that ranks every stock. This is also the no-LLM baseline."""
import numpy as np
import pandas as pd


def drop_duplicate_share_classes(universe: pd.DataFrame, dollar_volume: pd.Series) -> pd.DataFrame:
    """GOOG and GOOGL are one company. Keep whichever share class trades more."""
    volume = dollar_volume.reindex(universe.index).fillna(0)
    keep = universe.assign(_v=volume).sort_values("_v", ascending=False).drop_duplicates("cik").index
    return universe.loc[universe.index.isin(keep)]


def price_features(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    adj, close, volume = prices["Adj Close"], prices["Close"], prices["Volume"]
    returns = adj.pct_change(fill_method=None)
    enough = adj.notna().sum() >= 252
    return pd.DataFrame({
        "last_close": close.ffill(limit=3).iloc[-1],
        # 12-month return skipping the latest month, the standard academic definition
        "momentum": (adj.shift(21).iloc[-1] / adj.shift(251).iloc[-1] - 1).where(enough),
        "return_1m": adj.iloc[-1] / adj.shift(21).iloc[-1] - 1,
        "volatility": returns.tail(126).std() * np.sqrt(252),
        "dollar_volume": (close * volume).tail(21).mean(),
    })


def rank_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """Score 0-100 on value, momentum and quality, each compared with the stock's own sector.

    Comparing within sectors stops one hot sector from filling the whole list.
    A stock without a current price is never ranked, because we could not buy it.
    """
    df = df.copy()
    no_fcf = df["sector"].isin(["Financials", "Real Estate"])  # free cash flow means little for banks and REITs
    raw = pd.DataFrame({
        "earnings_yield": df["forward_eps"] / df["last_close"],
        "fcf_yield": (df["free_cash_flow"] / df["market_cap"]).mask(no_fcf),
        "momentum": df["momentum"],
        "return_on_equity": df["return_on_equity"],
        "operating_margin": df["operating_margin"],
        "low_debt": (-df["debt_to_equity"]).mask(df["sector"] == "Financials"),
    }).replace([np.inf, -np.inf], np.nan)
    pct = raw.groupby(df["sector"]).rank(pct=True) * 100

    df["value_score"] = pct[["earnings_yield", "fcf_yield"]].mean(axis=1)
    df["momentum_score"] = pct["momentum"]
    df["quality_score"] = pct[["return_on_equity", "operating_margin", "low_debt"]].mean(axis=1)
    factors = df[["value_score", "momentum_score", "quality_score"]]
    df["screen_score"] = factors.mean(axis=1).where((factors.notna().sum(axis=1) >= 2) & df["last_close"].notna())
    return df.sort_values("screen_score", ascending=False, kind="stable")


def pick_finalists(ranked: pd.DataFrame, n: int, held: list[str]) -> list[str]:
    """Top n, plus anything we own, so a holding is never judged on missing information."""
    top = ranked["screen_score"].dropna().index[:n].tolist()
    return top + [t for t in held if t in ranked.index and t not in top]
