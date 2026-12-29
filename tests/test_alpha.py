import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from hedgefund import alpha

DAYS = pd.bdate_range("2027-01-04", periods=400)


def world(llm_alpha=0.0, seed=0, noise=0.0005):
    """Portfolios whose true alpha and betas we know, because we made them."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(rng.normal(0, 0.008, (400, 4)), index=DAYS, columns=list(alpha.FACTORS))
    f["RF"] = 0.0002
    r = pd.DataFrame({
        "llm": f.RF + llm_alpha / 252 + 1.2 * f["Mkt-RF"] + 0.5 * f.Mom + rng.normal(0, noise, 400),
        "baseline": f.RF + 0.9 * f["Mkt-RF"] + 0.4 * f.HML + rng.normal(0, noise, 400),
        "SPY": f.RF + f["Mkt-RF"], "RSP": f.RF + f["Mkt-RF"]})
    table = 1000 * (1 + r).cumprod()
    return table.set_axis(table.index.strftime("%Y-%m-%d")), f


def run(table, f, enough=60):
    return alpha.measure(table, enough, cash_rate=lambda: f["RF"], factors=lambda: f)


def test_known_alpha_and_betas_are_recovered():
    got = run(*world(0.10))["four_factor"]
    assert got["llm"]["alpha"] == pytest.approx(0.10, abs=0.02) and got["llm"]["verdict"] == "unlikely to be luck alone"
    assert got["llm"]["betas"] == pytest.approx({"market": 1.2, "size": 0, "value": 0, "momentum": 0.5}, abs=0.02)
    assert got["baseline"]["alpha"] == pytest.approx(0, abs=0.02)
    assert got["gap"]["alpha"] == pytest.approx(got["llm"]["alpha"] - got["baseline"]["alpha"])


def test_likely_range_is_right_about_95_percent_of_the_time():
    hits = [r["low"] < 0.10 < r["high"] for r in (run(*world(0.10, seed))["four_factor"]["llm"] for seed in range(300))]
    print(np.mean(hits))
    assert 0.90 <= np.mean(hits) <= 0.98


def test_extra_market_risk_is_not_mistaken_for_skill():
    table, f = world(0.0, noise=0)
    f["Mom"] = f["HML"] = 0.0
    up = f["RF"] + 1.5 * (f["Mkt-RF"].abs() / 4)  # the market rises every day, and we hold 1.5 times the risk
    table["SPY"] = (1000 * (1 + f["RF"] + f["Mkt-RF"].abs() / 4).cumprod()).to_numpy()
    table["llm"] = (1000 * (1 + up).cumprod()).to_numpy()
    got = run(table, f)["market"]["llm"]
    assert table["llm"].iloc[-1] > table["SPY"].iloc[-1] * 1.1  # far ahead on raw return...
    assert got["betas"]["market"] == pytest.approx(1.5) and got["alpha"] == pytest.approx(0, abs=1e-6)  # ...with no alpha


def test_nothing_is_downloaded_or_claimed_too_early():
    def explode():
        raise AssertionError("should not download")
    table, _ = world()
    got = alpha.measure(table.iloc[:40], 60, cash_rate=explode, factors=explode)
    assert got["market"]["llm"] == {"days": 38, "through": None, "verdict": "too early to tell"}


def test_late_factor_data_only_delays_the_factor_alpha():
    table, f = world()
    got = run(table.iloc[:100], f.iloc[:50])
    assert "alpha" in got["market"]["llm"] and got["four_factor"]["llm"]["days"] == 48
    assert "alpha" not in got["four_factor"]["llm"]


def test_failed_download_does_not_stop_tracking():
    def fail():
        raise OSError
    table, f = world()
    got = alpha.measure(table, 60, cash_rate=lambda: f["RF"], factors=fail)
    assert "alpha" in got["market"]["llm"] and got["four_factor"]["gap"]["verdict"] == "unavailable today (OSError)"


def test_french_file_format():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("x.csv", "Notes, about data\n\n,Mkt-RF,RF\n20261029,   -0.31,    0.02\n20261030, -99.99,    0.02\nCopyright 2026\n")
    df = alpha.parse_french(buffer.getvalue())
    assert df["Mkt-RF"].iloc[0] == pytest.approx(-0.0031) and np.isnan(df["Mkt-RF"].iloc[1]) and len(df) == 2
