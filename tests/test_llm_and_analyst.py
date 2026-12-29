import json
from types import SimpleNamespace

import pytest
from google.genai import errors

import pandas as pd

from hedgefund.analyst import adjust_for_sector, parse_score, score_stocks
from hedgefund.llm import CachedLLM, DailyQuotaReached, GeminiLLM


class FakeClient:
    """Plays back a list of answers or errors."""
    def __init__(self, replies):
        self.replies, self.models = list(replies), self

    def generate_content(self, **kw):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(text=r)


def api_error(code, message="x"):
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "S"}})


def gemini(replies, budget=100):
    return GeminiLLM("k", 60, budget, sleep=lambda s: None, client=FakeClient(replies))


def test_retries_busy_server_then_succeeds():
    assert gemini([api_error(503), api_error(429, "per minute"), "ok"]).generate("m", "p") == "ok"


def test_daily_quota_stops_immediately():
    with pytest.raises(DailyQuotaReached):
        gemini([api_error(429, "GenerateRequestsPerDayPerProjectPerModel-FreeTier"), "ok"]).generate("m", "p")


def test_bad_key_is_not_retried():
    llm = gemini([api_error(400), "ok"])
    with pytest.raises(errors.APIError):
        llm.generate("m", "p")
    assert llm.calls == 1


def test_our_own_ceiling_is_respected():
    llm = gemini(["a", "b", "c"], budget=2)
    llm.generate("m", "1"), llm.generate("m", "2")
    with pytest.raises(DailyQuotaReached):
        llm.generate("m", "3")


def test_cache_avoids_repeat_calls_but_not_repeat_samples(tmp_path):
    llm = CachedLLM(gemini(["a", "b"]), tmp_path)
    assert [llm.generate("m", "p", sample=s) for s in (0, 0, 1)] == ["a", "a", "b"]


@pytest.mark.parametrize("bad", ['{"report":"x","score":0}', '{"report":"x","score":101}', '{"report":"x","score":"70"}',
                                 '{"report":"x","score":true}', '{"score":50}', "Score: 70"])
def test_bad_scores_are_rejected(bad):
    with pytest.raises((ValueError, KeyError)):
        parse_score(bad)


class Scripted:
    def __init__(self, scores, quota):
        self.scores, self.left = scores, quota

    def generate(self, model, prompt, schema=None, sample=0):
        if self.left == 0:
            raise DailyQuotaReached("done")
        self.left -= 1
        return json.dumps({"report": f"{prompt}{sample}", "score": self.scores[prompt][sample]})


def test_scores_are_averaged_and_middle_report_is_kept():
    got = score_stocks(Scripted({"A": [60, 90, 75]}, 99), "m", {"A": "A"}, 3, log=lambda *_: None)
    assert got.at["A", "llm_score"] == 75 and got.at["A", "report"] == "A2" and got.at["A", "all_scores"] == "60 90 75"


def test_running_out_of_quota_still_covers_every_stock():
    got = score_stocks(Scripted({"A": [60, 80], "B": [50, 50]}, 3), "m", {"A": "A", "B": "B"}, 2, log=lambda *_: None)
    assert got["samples"].to_dict() == {"A": 2, "B": 1}


def test_connection_timeouts_are_retried_but_bugs_are_not():
    try:
        import httpx2 as httpx  # the name depends on the google-genai version
    except ImportError:
        import httpx
    assert gemini([httpx.ReadTimeout("slow"), "ok"]).generate("m", "p") == "ok"
    with pytest.raises(ZeroDivisionError):
        gemini([ZeroDivisionError(), "ok"]).generate("m", "p")


def test_sector_favouritism_is_removed_but_order_within_a_sector_is_kept():
    scores = pd.Series({"E1": 70.0, "E2": 64.0, "U1": 50.0, "U2": 44.0})
    sectors = pd.Series({"E1": "Energy", "E2": "Energy", "U1": "Utilities", "U2": "Utilities", "X": "Other"})
    assert adjust_for_sector(scores, sectors).to_dict() == {"E1": 60, "E2": 54, "U1": 60, "U2": 54}
