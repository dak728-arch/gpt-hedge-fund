"""One weekly run, start to finish."""
import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from . import analyst, data, tracking
from .account import Account, fill_after
from .config import Config
from .llm import CachedLLM, write_text
from .portfolio import choose_holdings, weigh
from .screen import drop_duplicate_share_classes, pick_finalists, price_features, rank_stocks

STRATEGIES = {"llm": "llm_final", "baseline": "screen_score"}  # identical rules, different ranking


def load_market(cache: Path, held: list[str], log=print) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    log("Downloading the S&P 500 list and prices...")
    universe = data.fetch_sp500()
    tickers = sorted(set(universe.index) | set(held) | set(tracking.BENCHMARKS))
    prices = data.cached_prices(tickers, cache, log)
    day = prices["Close"].index[-1].date().isoformat()

    features = price_features(prices)
    universe = drop_duplicate_share_classes(universe, features["dollar_volume"])
    cache.mkdir(parents=True, exist_ok=True)
    saved = cache / f"fundamentals-{day}.csv"
    if saved.exists():
        fundamentals = pd.read_csv(saved, index_col="ticker")
    else:
        log(f"Downloading financials for {len(universe)} companies (a few minutes)...")
        fundamentals = data.fetch_fundamentals(list(universe.index))
        coverage = fundamentals["market_cap"].notna().mean()
        if coverage < 0.9:
            raise RuntimeError(f"Yahoo only returned financials for {coverage:.0%} of companies; not trading on that")
        fundamentals.to_csv(saved)
    return rank_stocks(universe.join(features).join(fundamentals)), prices


def write_macro(llm, cfg: Config, today: str, log=print) -> str:
    log("Writing the macro briefing...")
    now = datetime.now(data.NEW_YORK).date()
    headlines = data.fetch_headlines("US economy", 14, 20) + data.fetch_headlines("Federal Reserve interest rates", 14, 15)
    prompt = analyst.macro_prompt(today, data.describe_indicators(), data.fetch_recent_events(now), headlines)
    return write_text(llm, [cfg.llm.writer_model, cfg.llm.analyst_model], prompt, log)


def _changes(before: list[str], after: pd.Series) -> str:
    lines = [f"SELL all {t}" for t in before if t not in after.index]
    lines += [f"BUY {t}, target {after[t]:.1%}" for t in after.index if t not in before]
    lines += [f"KEEP {t}, target {after[t]:.1%}" for t in after.index if t in before]
    return "\n".join(lines)


def write_summary(cfg: Config, llm, folder: Path, log=print) -> bool:
    """Explains a decision that is already saved. It cannot change the trades, so it is safe to repeat."""
    def read(name):
        return (folder / name).read_text(encoding="utf-8")

    log("Writing the weekly summary...")
    decision, reports = json.loads(read("decision.json")), json.loads(read("reports.json"))
    sectors = pd.read_csv(folder / "stocks.csv", index_col="ticker")["sector"]
    lines = decision["changes"]["llm"]
    changed = [line.removeprefix("SELL all ").removeprefix("BUY ").split(",")[0] for line in lines if not line.startswith("KEEP")]
    prompt = analyst.summary_prompt(
        json.loads(read("news.json"))["today"], read("macro.md"), "\n".join(lines),
        "\n".join(f"{t} ({sectors[t]}): {w:.1%}" for t, w in decision["targets"]["llm"].items()),
        "\n\n".join(f"{t}: {reports[t]['report']}" for t in changed if t in reports) or "none")
    try:
        text, ok = write_text(llm, [cfg.llm.writer_model, cfg.llm.analyst_model], prompt, log), True
    except Exception as e:
        text, ok = f"No summary yet ({type(e).__name__}). Run `hedgefund summary` to try again.", False
    (folder / "summary.md").write_text(text, encoding="utf-8")
    return ok


def run(cfg: Config, llm, root: Path, limit: int | None = None, cache: Path | None = None, log=print) -> Path:
    state = {s: root / "state" / f"{s}.json" for s in STRATEGIES}
    accounts = {s: Account.load(p, cfg.portfolio.starting_cash) for s, p in state.items()}
    held = sorted({t for a in accounts.values() for t in [*a.shares, *((a.pending or {}).get("weights", {}))]})

    ranked, prices = load_market(cache or root / "cache", held, log)
    day = prices["Close"].index[-1].date().isoformat()
    waiting = [s for s, a in accounts.items() if a.pending and a.pending["prices_through"] == day]
    if waiting:
        raise RuntimeError(f"Already decided using {day} prices. The next run needs a newer trading day.")
    for a in accounts.values():
        a.roll_forward(prices, cfg.portfolio.min_trade, cfg.portfolio.cost_bps)

    folder = root / "runs" / day
    folder.mkdir(parents=True, exist_ok=True)
    llm = CachedLLM(llm, root / "cache" / f"llm-{day}")

    # Reuse the saved inputs when resuming, so the prompts (and their cached answers) stay identical.
    macro_file, news_file = folder / "macro.md", folder / "news.json"
    saved = json.loads(news_file.read_text(encoding="utf-8")) if news_file.exists() else {}
    today = saved.get("today") or datetime.now(data.NEW_YORK).date().isoformat()
    if not macro_file.exists():
        macro_file.write_text(write_macro(llm, cfg, today, log), encoding="utf-8")
    macro = macro_file.read_text(encoding="utf-8")

    finalists = pick_finalists(ranked, limit or cfg.screen.finalists, list(accounts["llm"].shares))
    news = saved.get("headlines", {})
    need = {t: ranked.at[t, "name"] for t in finalists if t not in news}
    if need:
        log(f"Collecting news for {len(need)} finalists...")
        news |= data.fetch_company_news(need)
        news_file.write_text(json.dumps({"today": today, "headlines": news}, indent=1, ensure_ascii=False), encoding="utf-8")

    log(f"Scoring {len(finalists)} finalists, {cfg.llm.samples_per_stock} times each...")
    prompts = {t: analyst.stock_prompt(today, macro, t, ranked.loc[t], news[t]) for t in finalists}
    scores = analyst.score_stocks(llm, cfg.llm.analyst_model, prompts, cfg.llm.samples_per_stock, log)
    if len(scores) < 0.8 * len(finalists):
        raise RuntimeError(f"Only {len(scores)} of {len(finalists)} stocks were scored. No trades planned; "
                           "run again later and it will continue where it stopped.")

    scores["llm_final"] = (analyst.adjust_for_sector(scores["llm_score"], ranked["sector"])
                           if cfg.llm.sector_adjust else scores["llm_score"])
    table = ranked.join(scores)
    sectors = table["sector"].to_dict()
    targets, changes = {}, {}
    for s, column in STRATEGIES.items():
        order = table.dropna(subset=[column]).sort_values([column, "screen_score"], ascending=False).index.tolist()
        before = list(accounts[s].shares)
        chosen = choose_holdings(order, sectors, before, cfg.portfolio)
        targets[s] = weigh(chosen, table["volatility"], sectors, cfg.portfolio)
        changes[s] = _changes(before, targets[s])

    decided = datetime.now(data.NEW_YORK)
    for s, a in accounts.items():
        a.pending = {"prices_through": day, "fill_after": fill_after(decided),
                     "weights": {t: round(float(w), 6) for t, w in targets[s].items()}}

    table.drop(columns=["report"]).to_csv(folder / "stocks.csv")
    scores[["report"]].to_json(folder / "reports.json", orient="index", indent=1, force_ascii=False)
    (folder / "decision.json").write_text(json.dumps({
        "prices_through": day,
        "decided_at": decided.isoformat(timespec="seconds"),
        "fill_after": fill_after(decided),
        "scorer": type(llm.inner).__name__,
        "targets": {s: accounts[s].pending["weights"] for s in STRATEGIES},
        "changes": {s: c.splitlines() for s, c in changes.items()},
        "config": cfg.as_dict(),
        "versions": {"python": platform.python_version(), **{p: version(p) for p in ("pandas", "yfinance", "google-genai")}},
    }, indent=2), encoding="utf-8")
    for s, a in accounts.items():  # only now, so a failed run changes nothing
        a.save(state[s])
    write_summary(cfg, llm, folder, log)  # after saving: the trades never depend on the write-up
    tracking.update(root, accounts, prices, cfg.portfolio.starting_cash, cfg.portfolio.cost_bps)
    return folder


def decided_recently(root: Path, now: datetime, days: int = 4) -> str | None:
    """When the last decision was made, if that was under `days` days ago. Keeps a weekly strategy weekly."""
    done = sorted((root / "runs").glob("*/decision.json"))
    if not done:
        return None
    last = datetime.fromisoformat(json.loads(done[-1].read_text(encoding="utf-8"))["decided_at"])
    return f"{last:%A, %B} {last.day}" if (now - last).total_seconds() < days * 86400 else None


def track(cfg: Config, root: Path, cache: Path | None = None, log=print) -> dict | None:
    """Fill any waiting trades and value everything through the latest close. Makes no new decisions."""
    state = {s: root / "state" / f"{s}.json" for s in STRATEGIES}
    if not all(p.exists() for p in state.values()):
        raise RuntimeError("There are no portfolios yet. Do a weekly run first.")
    accounts = {s: Account.load(p, cfg.portfolio.starting_cash) for s, p in state.items()}
    needed = {t for a in accounts.values() for t in [*a.shares, *((a.pending or {}).get("weights", {}))]}
    prices = data.cached_prices(sorted(needed | set(tracking.BENCHMARKS)), cache or root / "cache", log)
    for a in accounts.values():
        a.roll_forward(prices, cfg.portfolio.min_trade, cfg.portfolio.cost_bps)
    summary = tracking.update(root, accounts, prices, cfg.portfolio.starting_cash, cfg.portfolio.cost_bps)
    for s, a in accounts.items():
        a.save(state[s])
    return summary
