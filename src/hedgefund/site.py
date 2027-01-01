"""Builds the public website from saved results. One self-contained page, no server needed."""
import json
import re
from pathlib import Path

import pandas as pd

from .account import Account
from .config import Config
from .tracking import ENOUGH_DAYS, LABELS

REPOSITORY = "https://github.com/dak728-arch/gemini-vs-formula"
TEMPLATE = Path(__file__).parent / "web" / "index.html"


def _parse_change(line: str) -> dict:
    m = re.match(r"(SELL all|BUY|KEEP) ([^,]+)(?:, target ([\d.]+)%)?$", line)
    return {"action": m[1].split()[0].lower(), "ticker": m[2], "weight": float(m[3]) / 100 if m[3] else None}


def _week(folder: Path) -> dict:
    decision = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    reports = json.loads((folder / "reports.json").read_text(encoding="utf-8"))
    stocks = pd.read_csv(folder / "stocks.csv", index_col="ticker")
    changes = {s: [_parse_change(line) for line in lines] for s, lines in decision["changes"].items()}
    shown = sorted({c["ticker"] for lines in changes.values() for c in lines})

    def stock(t):
        if t not in stocks.index:
            return {"name": t, "sector": "Left the S&P 500"}
        row = stocks.loc[t]
        scored = pd.notna(row["llm_score"])
        return {
            "name": row["name"], "sector": row["sector"],
            "screen": round(float(row["screen_score"]), 1) if pd.notna(row["screen_score"]) else None,
            "score": round(float(row["llm_score"]), 1) if scored else None,
            "scores": [int(x) for x in str(row["all_scores"]).split()] if scored else [],
            "report": reports.get(t, {}).get("report"),
        }

    return {"id": folder.name, "decided_at": decision["decided_at"], "changes": changes,
            "summary": (folder / "summary.md").read_text(encoding="utf-8"),
            "macro": (folder / "macro.md").read_text(encoding="utf-8"), "stocks": {t: stock(t) for t in shown}}


def _portfolio(account: Account) -> dict:
    value = account.cash + sum(n * account.marks[t] for t, n in account.shares.items())
    holdings = [{"ticker": t, "value": n * account.marks[t], "weight": n * account.marks[t] / value,
                 "gain": n * account.marks[t] / account.paid[t] - 1} for t, n in account.shares.items()]
    planned = [{"ticker": t, "weight": w} for t, w in (account.pending or {}).get("weights", {}).items()]
    return {"value": value, "cash": account.cash, "holdings": sorted(holdings, key=lambda h: -h["weight"]),
            "planned": sorted(planned, key=lambda h: -h["weight"]), "trades": account.trades, "through": account.synced}


def collect(cfg: Config, root: Path) -> dict:
    accounts = {s: Account.load(root / "state" / f"{s}.json", cfg.portfolio.starting_cash) for s in ("llm", "baseline")}
    summary, daily = root / "performance" / "summary.json", root / "performance" / "daily.csv"
    table = pd.read_csv(daily, index_col="date") if daily.exists() else None
    weeks = [_week(p.parent) for p in sorted((root / "runs").glob("*/decision.json"), reverse=True)]
    return {
        "repository": REPOSITORY, "labels": LABELS, "enough_days": ENOUGH_DAYS, "starting_cash": cfg.portfolio.starting_cash,
        "rules": cfg.as_dict(), "preview": False,
        "performance": json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None,
        "daily": {"dates": list(table.index), "series": {c: table[c].tolist() for c in table}} if table is not None else None,
        "portfolios": {s: _portfolio(a) for s, a in accounts.items()}, "weeks": weeks,
    }


def render(content: dict) -> str:
    # "<" is escaped so that text from the internet can never close the script tag
    data = json.dumps(content, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)


def build_site(cfg: Config, root: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    page = out / "index.html"
    page.write_text(render(collect(cfg, root)), encoding="utf-8")
    return page
