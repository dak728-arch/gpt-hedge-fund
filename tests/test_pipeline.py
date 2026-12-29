"""A whole run with fake market data and the demo LLM: no internet needed."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hedgefund import data, pipeline
from hedgefund.config import load_config
from hedgefund.llm import DemoLLM

CFG = load_config(Path(__file__).parents[1] / "config.toml")
NAMES = [f"T{i}" for i in range(60)]


@pytest.fixture
def market(monkeypatch):
    rng = np.random.default_rng(1)
    days = pd.bdate_range(end="2026-12-24", periods=300)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (300, 60)).cumsum(axis=0)), index=days, columns=NAMES)
    close[["SPY", "RSP"]] = 100.0
    zero = close * 0
    prices = {"Open": close, "Close": close, "Adj Close": close, "Volume": zero + 1e6, "Dividends": zero, "Stock Splits": zero}
    universe = pd.DataFrame({"name": NAMES, "sector": [f"sector{i % 6}" for i in range(60)], "industry": "x",
                             "cik": range(60)}, index=pd.Index(NAMES, name="ticker"))
    info = pd.DataFrame(rng.uniform(1, 9, (60, len(data.FUNDAMENTALS))), index=universe.index, columns=list(data.FUNDAMENTALS))
    monkeypatch.setattr(data, "fetch_sp500", lambda: universe)
    monkeypatch.setattr(data, "cached_prices", lambda tickers, cache, log=print: prices)
    monkeypatch.setattr(data, "fetch_fundamentals", lambda tickers: info.loc[tickers])
    monkeypatch.setattr(data, "fetch_headlines", lambda *a, **k: ["2026-12-24: news"])
    monkeypatch.setattr(data, "describe_indicators", lambda: ["x"])
    monkeypatch.setattr(data, "fetch_recent_events", lambda now: [])


def quiet(*_):
    pass


def test_full_run_saves_everything_and_will_not_decide_twice(market, tmp_path):
    folder = pipeline.run(CFG, DemoLLM(), tmp_path, limit=30, log=quiet)
    decision = json.loads((folder / "decision.json").read_text())
    assert decision["scorer"] == "DemoLLM" and set(decision["targets"]) == {"llm", "baseline"}
    assert all(len(w) == 10 and sum(w.values()) <= 1.00001 for w in decision["targets"].values())
    assert {p.name for p in folder.iterdir()} == {"decision.json", "macro.md", "news.json", "reports.json", "stocks.csv", "summary.md"}
    with pytest.raises(RuntimeError, match="Already decided"):
        pipeline.run(CFG, DemoLLM(), tmp_path, limit=30, log=quiet)


def test_failed_scoring_leaves_the_accounts_untouched(market, tmp_path):
    class Broken(DemoLLM):
        def generate(self, model, prompt, schema=None, sample=0):
            return "not json" if schema else "text"
    with pytest.raises(RuntimeError, match="Only 0 of 30"):
        pipeline.run(CFG, Broken(), tmp_path, limit=30, log=quiet)
    assert not (tmp_path / "state").exists()


def test_second_week_fills_the_first_and_limits_swaps(market, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "fill_after", lambda now: "2026-12-24")
    pipeline.run(CFG, DemoLLM(), tmp_path, limit=30, log=quiet)

    old = data.cached_prices([], None)
    more = pd.bdate_range("2026-12-28", periods=5)
    def extend(table, value=None):
        row = table.iloc[-1].to_numpy() if value is None else np.full(table.shape[1], value)
        new = pd.DataFrame(np.tile(row, (5, 1)), index=more, columns=table.columns)
        return pd.concat([table, new])
    later = {f: extend(t, 0.0 if f in ("Dividends", "Stock Splits") else None) for f, t in old.items()}
    monkeypatch.setattr(data, "cached_prices", lambda tickers, cache, log=print: later)

    class NewOpinions(DemoLLM):  # flips every score, so the rules want to replace a lot
        def generate(self, model, prompt, schema=None, sample=0):
            text = super().generate(model, prompt, schema, sample)
            return json.dumps({"report": "r", "score": 100 - json.loads(text)["score"]}) if schema else text

    folder = pipeline.run(CFG, NewOpinions(), tmp_path, limit=30, log=quiet)
    account = json.loads((tmp_path / "state" / "llm.json").read_text())
    assert len(account["shares"]) == 10 and {t["date"] for t in account["trades"]} == {"2026-12-28"}
    assert account["history"][-1]["value"] == pytest.approx(100_000 / 1.0005, abs=1)  # flat prices: only costs are lost
    performance = json.loads((tmp_path / "performance" / "summary.json").read_text())
    assert performance["trading_days"] == 5 and performance["portfolios"]["SPY"]["value"] == pytest.approx(100_000 / 1.0005, abs=1)
    changes = json.loads((folder / "decision.json").read_text())["changes"]["llm"]
    assert sum(c.startswith("SELL") for c in changes) == 3


def test_busy_writer_falls_back_and_a_failed_summary_can_be_redone(market, tmp_path):
    class Writers(DemoLLM):
        down = {CFG.llm.writer_model}

        def generate(self, model, prompt, schema=None, sample=0):
            if schema is None and model in self.down:
                raise RuntimeError(f"{model} is busy")
            return super().generate(model, prompt, schema, sample)

    folder = pipeline.run(CFG, Writers(), tmp_path, limit=30, log=quiet)
    assert f"Written by {CFG.llm.analyst_model}" in (folder / "summary.md").read_text()

    before = (tmp_path / "state" / "llm.json").read_text(), (folder / "decision.json").read_text()
    broken = Writers()
    broken.down = {CFG.llm.writer_model, CFG.llm.analyst_model}
    assert not pipeline.write_summary(CFG, broken, folder, quiet)
    assert "No summary yet" in (folder / "summary.md").read_text()
    assert pipeline.write_summary(CFG, DemoLLM(), folder, quiet)
    assert before == ((tmp_path / "state" / "llm.json").read_text(), (folder / "decision.json").read_text())


def test_weekly_guard_blocks_the_sunday_retry_but_not_next_saturday(tmp_path):
    saturday = datetime(2027, 1, 2, 9, 17, tzinfo=data.NEW_YORK)
    assert pipeline.decided_recently(tmp_path, saturday) is None
    folder = tmp_path / "runs" / "2026-12-31"
    folder.mkdir(parents=True)
    (folder / "decision.json").write_text(json.dumps({"decided_at": saturday.isoformat()}))
    assert pipeline.decided_recently(tmp_path, saturday + timedelta(days=1)) == "Saturday, January 2"
    assert pipeline.decided_recently(tmp_path, saturday + timedelta(days=7)) is None
