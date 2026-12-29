import json
from pathlib import Path

import pytest

from hedgefund import pipeline, site
from hedgefund.config import load_config
from hedgefund.llm import DemoLLM
from test_pipeline import market, quiet  # noqa: F401  (market is a fixture)

CFG = load_config(Path(__file__).parents[1] / "config.toml")


def embedded(page: str) -> dict:
    return json.loads(page.split('id="data">')[1].split("</script>")[0])


def test_page_shows_planned_stocks_before_the_first_trades(market, tmp_path):  # noqa: F811
    pipeline.run(CFG, DemoLLM(), tmp_path, limit=30, log=quiet)
    data = embedded(site.build_site(CFG, tmp_path, tmp_path / "site").read_text(encoding="utf-8"))
    assert data["performance"] is None and data["preview"] is False
    assert len(data["portfolios"]["llm"]["planned"]) == 10 and not data["portfolios"]["llm"]["holdings"]
    ticker = data["portfolios"]["llm"]["planned"][0]["ticker"]
    assert len(data["weeks"][0]["stocks"][ticker]["scores"]) == 3


def test_text_from_the_internet_cannot_break_out_of_the_page():
    nasty = '</script><script>alert(1)</script>'
    page = site.render({"x": nasty})
    assert nasty not in page and embedded(page) == {"x": nasty}


@pytest.mark.parametrize("line, want", [
    ("SELL all BRK-B", ("sell", "BRK-B", None)), ("BUY EOG, target 11.1%", ("buy", "EOG", 0.111)), ("KEEP MO, target 15.0%", ("keep", "MO", 0.15))])
def test_changes_are_read_back_correctly(line, want):
    got = site._parse_change(line)
    assert (got["action"], got["ticker"]) == want[:2] and got["weight"] == (pytest.approx(want[2]) if want[2] else None)
