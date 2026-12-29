"""Measures the portfolios against simply buying the market. No LLM, no decisions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import alpha
from .account import Account

BENCHMARKS = ["SPY", "RSP"]
LABELS = {"llm": "Gemini's picks", "baseline": "Formula's picks", "SPY": "S&P 500 (SPY)", "RSP": "S&P 500 equal-weight (RSP)"}
ENOUGH_DAYS = 60  # about 3 months; before this, differences are treated as noise


def extend_benchmarks(history: dict, prices: dict[str, pd.DataFrame], start: str, cash: float, cost_bps: float) -> dict:
    """Buys each fund at the same opening bell as our first trades, with the same cost and dividends reinvested.

    Past values are kept as first recorded; only new days are added.
    """
    opens, closes, adjusted = prices["Open"], prices["Close"], prices["Adj Close"]
    first = pd.Timestamp(start)
    out = {}
    for t in BENCHMARKS:
        points = list(history.get(t, []))
        if not points:
            eve = closes.index[closes.index < first][-1]
            bought = cash / (1 + cost_bps / 10_000) / opens.at[first, t]
            points = [{"date": eve.date().isoformat(), "value": float(cash)},
                      {"date": start, "value": float(bought * closes.at[first, t])}]
        last = pd.Timestamp(points[-1]["date"])
        value, before = points[-1]["value"], adjusted.at[last, t]
        for day in adjusted.index[adjusted.index > last]:
            now = adjusted.at[day, t]
            if pd.isna(now) or pd.isna(before):
                raise RuntimeError(f"No {t} price for {day.date()}")
            value, before = value * now / before, now
            points.append({"date": day.date().isoformat(), "value": float(value)})
        out[t] = points
    return out


def daily_table(accounts: dict[str, Account], benchmarks: dict) -> pd.DataFrame:
    series = {s: a.history for s, a in accounts.items()} | benchmarks
    table = pd.DataFrame({k: pd.Series({p["date"]: p["value"] for p in v}) for k, v in series.items()}).sort_index()
    table = table.loc[benchmarks[BENCHMARKS[0]][0]["date"]:]
    if table.isna().any().any():
        raise RuntimeError(f"Tracking has gaps on {table.index[table.isna().any(axis=1)].tolist()}")
    table.index.name = "date"
    return table


def summarise(table: pd.DataFrame, accounts: dict[str, Account]) -> dict:
    returns = table.pct_change().iloc[1:]
    days = len(returns)
    result = {"through": table.index[-1], "since": table.index[1], "trading_days": days, "portfolios": {}, "comparisons": {}}
    for name in table:
        v = table[name]
        result["portfolios"][name] = {
            "label": LABELS[name],
            "value": round(float(v.iloc[-1]), 2),
            "total_return": float(v.iloc[-1] / v.iloc[0] - 1),
            "max_drawdown": float((v / v.cummax() - 1).min()),
            "volatility": float(returns[name].std() * np.sqrt(252)) if days >= 20 else None,
        }
        if name in accounts:
            result["portfolios"][name] |= {"trades": len(accounts[name].trades),
                                           "costs_paid": round(sum(t["cost"] for t in accounts[name].trades), 2)}
    for a, b in [("llm", "baseline"), ("llm", "SPY"), ("llm", "RSP"), ("baseline", "SPY")]:
        gap = returns[a] - returns[b]
        t_stat = float(gap.mean() / (gap.std() / np.sqrt(days))) if days >= ENOUGH_DAYS and gap.std() > 0 else None
        verdict = "too early to tell" if t_stat is None else "unlikely to be luck alone" if abs(t_stat) >= 2 else "could easily be luck"
        result["comparisons"][f"{a}_vs_{b}"] = {
            "return_gap": result["portfolios"][a]["total_return"] - result["portfolios"][b]["total_return"],
            "t_stat": t_stat, "verdict": verdict}
    return result


def update(root: Path, accounts: dict[str, Account], prices: dict[str, pd.DataFrame], cash: float, cost_bps: float) -> dict | None:
    """Writes performance/daily.csv and performance/summary.json. Returns None until the first trades have filled."""
    dates = [t["date"] for a in accounts.values() for t in a.trades]
    if not dates:
        return None
    saved = root / "state" / "benchmarks.json"
    history = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    benchmarks = extend_benchmarks(history, prices, min(dates), cash, cost_bps)
    table = daily_table(accounts, benchmarks)
    summary = summarise(table, accounts) | {"alpha": alpha.measure(table, ENOUGH_DAYS)}
    saved.write_text(json.dumps(benchmarks, indent=1), encoding="utf-8")
    folder = root / "performance"
    folder.mkdir(exist_ok=True)
    table.round(2).to_csv(folder / "daily.csv")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def describe(summary: dict | None) -> str:
    if summary is None:
        return "No trades have filled yet. Tracking starts after the first market open following a run."
    lines = [f"Performance {summary['since']} to {summary['through']} ({summary['trading_days']} trading days)", "",
             f"{'':30}{'Value':>12}{'Return':>9}{'Worst drop':>12}"]
    for p in summary["portfolios"].values():
        lines.append(f"{p['label']:30}{p['value']:>12,.0f}{p['total_return']:>9.2%}{p['max_drawdown']:>12.2%}")
    lines.append("")
    for key, c in summary["comparisons"].items():
        a, b = key.split("_vs_")
        lines.append(f"{LABELS[a]} vs {LABELS[b]}: {c['return_gap'] * 100:+.2f} points ({c['verdict']})")
    names = {"llm": LABELS["llm"], "baseline": LABELS["baseline"], "gap": "Gemini minus formula"}
    for key, label in (("market", "Market alpha"), ("four_factor", "4-factor alpha")):
        lines.append("")
        for n, a in summary["alpha"][key].items():
            value = f"{a['alpha']:+.1%} a year (likely range {a['low']:+.1%} to {a['high']:+.1%})" if "alpha" in a else f"{a['days']} of {ENOUGH_DAYS} days"
            lines.append(f"{label}, {names[n]}: {value}, {a['verdict']}")
    return "\n".join(lines)
