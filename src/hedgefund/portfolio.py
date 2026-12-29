"""Turns a ranking into a portfolio with fixed rules. No LLM in this file."""
import pandas as pd

from .config import PortfolioConfig


def choose_holdings(ranking: list[str], sectors: dict[str, str], held: list[str], cfg: PortfolioConfig) -> list[str]:
    """ranking is best first. sectors covers every stock still in the S&P 500."""
    rank = {t: i for i, t in enumerate(ranking, 1)}
    eligible = [t for t in held if t in sectors]  # a stock that left the index is always sold
    # A holding with no rank is missing data, which is not a reason to sell it.
    weak = sorted((t for t in eligible if rank.get(t, 0) > cfg.sell_rank), key=lambda t: -rank[t])
    sold = set(weak[: cfg.max_swaps])
    chosen = [t for t in eligible if t not in sold]

    count = pd.Series([sectors[t] for t in chosen], dtype=object).value_counts().to_dict()
    for t in ranking:
        if len(chosen) >= cfg.positions:
            break
        sector = sectors.get(t)
        if t in chosen or t in sold or sector is None or count.get(sector, 0) >= cfg.max_per_sector:
            continue
        chosen.append(t)
        count[sector] = count.get(sector, 0) + 1
    return chosen


def weigh(chosen: list[str], volatility: pd.Series, sectors: dict[str, str], cfg: PortfolioConfig) -> pd.Series:
    """Steadier stocks get more money (inverse volatility), within the stock and sector caps.

    Anything the caps leave over stays in cash.
    """
    if not chosen:
        return pd.Series(dtype=float)
    vol = volatility.reindex(chosen).astype(float)
    vol = vol.fillna(vol.median() if vol.notna().any() else 0.25).clip(lower=0.05)
    base = 1 / vol
    sector = pd.Series({t: sectors[t] for t in chosen})
    w = base / base.sum()
    for _ in range(200):
        w = w.clip(upper=cfg.max_weight)
        totals = w.groupby(sector).sum()
        w = w * (cfg.max_sector_weight / totals).clip(upper=1).reindex(sector).values
        spare = 1 - w.sum()
        totals = w.groupby(sector).sum()
        room = (w < cfg.max_weight - 1e-9) & (totals.reindex(sector).values < cfg.max_sector_weight - 1e-9)
        if spare < 1e-9 or not room.any():
            break
        w = w + spare * base.where(room, 0) / base[room].sum()
    w = w.clip(upper=cfg.max_weight)
    return w * (cfg.max_sector_weight / w.groupby(sector).sum()).clip(upper=1).reindex(sector).values
