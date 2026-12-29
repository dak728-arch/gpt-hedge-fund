"""Talks to Gemini while staying inside the free tier."""
import hashlib
import json
import re
import time
from pathlib import Path


class DailyQuotaReached(RuntimeError):
    """No more free requests today."""


class GeminiLLM:
    def __init__(self, api_key: str, requests_per_minute: int, max_requests_per_day: int, sleep=time.sleep, client=None):
        if client is None:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=100_000))
        self.client = client
        self.gap = 60 / requests_per_minute
        self.budget = max_requests_per_day
        self.calls = 0
        self._last = 0.0
        self._sleep = sleep

    def list_models(self) -> set[str]:
        return {m.name.removeprefix("models/") for m in self.client.models.list()}

    def generate(self, model: str, prompt: str, schema: dict | None = None, sample: int = 0) -> str:
        from google.genai import errors, types
        config = types.GenerateContentConfig(
            response_mime_type="application/json" if schema else None, response_json_schema=schema)
        for attempt in range(5):
            if self.calls >= self.budget:
                raise DailyQuotaReached(f"reached our own ceiling of {self.budget} requests")
            wait = self._last + self.gap - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            try:
                text = self.client.models.generate_content(model=model, contents=prompt, config=config).text
                if text:
                    return text
            except errors.APIError as e:
                if e.code == 429 and "perday" in str(e).lower():
                    raise DailyQuotaReached(str(e)[:300]) from e
                if e.code != 429 and e.code < 500:
                    raise  # a bad key or bad model name will not fix itself
            except Exception as e:
                if not type(e).__module__.startswith("httpx"):  # only connection problems are worth retrying
                    raise
            if attempt < 4:
                self._sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"{model} gave no usable answer after 5 tries")


def write_text(llm, models: list[str], prompt: str, log=print) -> str:
    """Prose from the first model that answers, signed with its name. Free servers are often busy."""
    for i, model in enumerate(models):
        try:
            return f"{llm.generate(model, prompt).strip()}\n\n*Written by {model}*\n"
        except RuntimeError as e:
            if i == len(models) - 1:
                raise
            log(f"  {e}. Using {models[i + 1]} instead.")
    raise ValueError("no models given")


class CachedLLM:
    """Saves every answer to disk, so a run that is interrupted can resume without paying quota twice."""

    def __init__(self, inner, folder: Path):
        self.inner, self.folder = inner, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def generate(self, model, prompt, schema=None, sample=0):
        key = hashlib.sha256(json.dumps([model, prompt, schema, sample]).encode()).hexdigest()[:24]
        path = self.folder / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        text = self.inner.generate(model, prompt, schema, sample)
        path.write_text(text, encoding="utf-8")
        return text


class DemoLLM:
    """Made-up answers for trying the pipeline without a key. Its scores mean nothing."""

    def generate(self, model, prompt, schema=None, sample=0):
        if schema is None:
            return "DEMO TEXT. No AI model wrote this."
        ticker = re.search(r"^Ticker: (\S+)", prompt, re.M)
        digest = hashlib.sha256(f"{ticker[1] if ticker else prompt}".encode()).digest()
        return json.dumps({"report": "DEMO REPORT. No AI model wrote this.", "score": 35 + digest[0] % 45 + sample})
