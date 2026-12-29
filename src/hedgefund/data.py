"""Everything that comes from the internet except the LLM."""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; student-paper-portfolio/0.1)"}
NEW_YORK = ZoneInfo("America/New_York")

# our name -> Yahoo's name
FUNDAMENTALS = {
    "market_cap": "marketCap",
    "price": "regularMarketPrice",
    "forward_eps": "forwardEps",
    "trailing_eps": "trailingEps",
    "forward_pe": "forwardPE",
    "ev_to_ebitda": "enterpriseToEbitda",
    "price_to_book": "priceToBook",
    "free_cash_flow": "freeCashflow",
    "revenue_growth": "revenueGrowth",
    "earnings_growth": "earningsGrowth",
    "operating_margin": "operatingMargins",
    "return_on_equity": "returnOnEquity",
    "debt_to_equity": "debtToEquity",
    "current_ratio": "currentRatio",
    "dividend_rate": "dividendRate",
    "beta": "beta",
    "short_percent_of_float": "shortPercentOfFloat",
    "analyst_mean_target": "targetMeanPrice",
    "analyst_count": "numberOfAnalystOpinions",
}


def _get(url: str, tries: int = 3, headers: dict | None = HEADERS, timeout: float = 30) -> requests.Response:
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


# ---------- universe ----------

def parse_sp500(html: str) -> pd.DataFrame:
    table = next(t for t in pd.read_html(StringIO(html)) if {"Symbol", "GICS Sector", "CIK"} <= set(t.columns))
    out = pd.DataFrame({
        "ticker": table["Symbol"].str.strip().str.replace(".", "-", regex=False),  # Yahoo writes BRK.B as BRK-B
        "name": table["Security"].str.strip(),
        "sector": table["GICS Sector"].str.strip(),
        "industry": table["GICS Sub-Industry"].str.strip(),
        "cik": table["CIK"].astype(int),
    })
    return out.set_index("ticker")


def fetch_sp500() -> pd.DataFrame:
    df = parse_sp500(_get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies").text)
    if not 480 <= len(df) <= 520:
        raise RuntimeError(f"Expected about 503 S&P 500 tickers, got {len(df)}")
    return df


# ---------- prices ----------

def drop_unfinished_day(frame: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """While the market is open, Yahoo's last row is a half-finished day. Remove it."""
    now = now or datetime.now(NEW_YORK)
    if len(frame) and frame.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return frame.iloc[:-1]
    return frame


PRICE_FIELDS = ["Open", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]


def _download(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers, period="14mo", auto_adjust=False, actions=True, progress=False,
                      group_by="column", threads=4)
    if len(raw):
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return raw


def fetch_prices(tickers: list[str], download=_download, sleep=time.sleep, log=print) -> dict[str, pd.DataFrame]:
    """Daily history as {field: table of dates x tickers}.

    Open/Close are adjusted for splits only. Adj Close also includes dividends.
    Yahoo sometimes refuses part of a big request, so missing stocks are retried after a pause,
    and a badly incomplete download stops the run instead of quietly shrinking the market.
    """
    parts, missing = [], list(tickers)
    for pause in (0, 30, 60, 120):
        if pause:
            log(f"  Yahoo skipped {len(missing)} stocks; retrying in {pause} seconds...")
            sleep(pause)
        raw = download(missing)
        if len(raw) and "Close" in raw.columns.get_level_values(0):
            recent = raw["Close"].tail(5).notna().any()
            got = [t for t in missing if recent.get(t, False)]
            if got:
                parts.append(raw.loc[:, raw.columns.get_level_values(1).isin(got)])
                missing = [t for t in missing if t not in got]
        if not missing:
            break
    coverage = 1 - len(missing) / len(tickers)
    if coverage < 0.95:
        raise RuntimeError(f"Yahoo only returned prices for {coverage:.0%} of stocks. Try again in an hour.")
    if missing:
        log(f"  No prices for {missing}; they cannot be bought this week")
    full = drop_unfinished_day(pd.concat(parts, axis=1).sort_index())
    return {f: full[f].reindex(columns=tickers) for f in PRICE_FIELDS}


def cached_prices(tickers: list[str], cache: Path, log=print) -> dict[str, pd.DataFrame]:
    """Reuse prices downloaded earlier the same day, on the same side of the market close."""
    now = datetime.now(NEW_YORK)
    side = "after" if (now.hour, now.minute) >= (16, 15) else "before"
    cache.mkdir(parents=True, exist_ok=True)
    saved = cache / f"prices-{now.date()}-{side}-close.pkl"
    if saved.exists():
        prices = pd.read_pickle(saved)
        if set(tickers) <= set(prices["Close"].columns):
            return {f: table[tickers] for f, table in prices.items()}
    prices = fetch_prices(tickers, log=log)
    pd.to_pickle(prices, saved)
    return prices


# ---------- fundamentals ----------

def fetch_fundamentals(tickers: list[str], workers: int = 6) -> pd.DataFrame:
    def one(ticker: str) -> dict:
        for attempt in range(3):
            try:
                info = yf.Ticker(ticker).info or {}
                if info.get("marketCap"):
                    return {"ticker": ticker, **{ours: info.get(yahoo) for ours, yahoo in FUNDAMENTALS.items()}}
            except Exception:  # yfinance raises many different types; a retry is right for all of them
                pass
            time.sleep(2 * (attempt + 1))
        return {"ticker": ticker}

    with ThreadPoolExecutor(workers) as pool:
        df = pd.DataFrame(list(pool.map(one, tickers))).set_index("ticker")
    return df.reindex(columns=list(FUNDAMENTALS)).apply(pd.to_numeric, errors="coerce")


# ---------- news ----------

def news_url(query: str, days: int) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(f'{query} when:{days}d')}&hl=en-US&gl=US&ceid=US:en"


def parse_headlines(xml: bytes | str, limit: int) -> list[str]:
    out = []
    for e in feedparser.parse(xml).entries[:limit]:
        day = datetime(*e.published_parsed[:3]).date().isoformat() if e.get("published_parsed") else "undated"
        out.append(f"{day}: {e.title}")
    return out


def fetch_headlines(query: str, days: int = 7, limit: int = 12) -> list[str]:
    try:
        return parse_headlines(_get(news_url(query, days)).content, limit)
    except requests.RequestException:
        return []


def company_query(name: str) -> str:
    """Search by company name, not ticker: 'MMM' and 'A' match all sorts of unrelated news."""
    clean = re.sub(r"\s*\(.*?\)", "", name).strip()
    return f'"{clean}" stock'


def fetch_company_news(names: dict[str, str], workers: int = 4) -> dict[str, list[str]]:
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(names, pool.map(lambda n: fetch_headlines(company_query(n)), names.values())))


# ---------- macro ----------

def fetch_fred(series: str) -> pd.Series:
    """FRED's public CSV download needs no API key.

    headers=None sends Python's own identity: FRED stalls on scripts that claim to be a browser.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    df = pd.read_csv(StringIO(_get(url, tries=2, headers=None, timeout=15).text))
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna()


def describe_indicators(get=fetch_fred) -> list[str]:
    def level(s):
        return s.iloc[-1], s.iloc[-1] - s.asof(s.index[-1] - pd.DateOffset(months=3))

    def yoy(s):
        now = s.iloc[-1] / s.asof(s.index[-1] - pd.DateOffset(years=1)) * 100 - 100
        s3 = s[: s.index[-1] - pd.DateOffset(months=3)]
        return now, now - (s3.iloc[-1] / s3.asof(s3.index[-1] - pd.DateOffset(years=1)) * 100 - 100)

    wanted = [
        ("CPIAUCSL", "CPI inflation, year over year (%)", yoy),
        ("UNRATE", "Unemployment rate (%)", level),
        ("DFF", "Federal funds rate (%)", level),
        ("DGS10", "10-year Treasury yield (%)", level),
        ("T10Y2Y", "10-year minus 2-year yield (percentage points)", level),
        ("GDPC1", "Real GDP growth, year over year (%)", yoy),
        ("UMCSENT", "Michigan consumer sentiment", level),
    ]

    def describe(item):
        code, label, fn = item
        try:
            s = get(code)
            value, change = fn(s)
            return f"{label}: {value:.2f}, change over 3 months {change:+.2f} (as of {s.index[-1].date()})"
        except Exception as e:  # one missing indicator should not stop the briefing
            return f"{label}: unavailable ({type(e).__name__})"

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(describe, wanted))


def parse_recent_events(html: str, year: int, since: date, until: date) -> list[str]:
    """Pull dated bullet points ('December 5 - ...') out of a Wikipedia year page."""
    body = BeautifulSoup(html, "lxml").find("div", class_="mw-parser-output")
    out = []
    for el in body.find_all(["h2", "li"]) if body else []:
        text = re.sub(r"\[\s*\d+\s*\]", "", el.get_text(" ", strip=True))
        if el.name == "h2":
            if text.startswith(("Deaths", "Births", "See also", "References")):
                break
            continue
        m = re.match(r"([A-Z][a-z]+ \d{1,2})\b", text)
        if not m:
            continue
        try:
            day = datetime.strptime(f"{m[1]} {year}", "%B %d %Y").date()
        except ValueError:
            continue
        if since <= day <= until:
            out.append(f"{year} {text[:400]}")
    return out


def fetch_recent_events(today: date, days: int = 60) -> list[str]:
    since = today - timedelta(days=days)
    out = []
    for year in sorted({since.year, today.year}):
        try:
            out += parse_recent_events(_get(f"https://en.wikipedia.org/wiki/{year}_in_the_United_States").text, year, since, today)
        except requests.RequestException:
            continue
    return out
