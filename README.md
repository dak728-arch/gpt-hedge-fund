# Gemini vs. Formula

**Live results: https://dak728-arch.github.io/gemini-vs-formula/**

A weekly S&P 500 **paper** portfolio (simulated money) that asks one question:
**do an LLM's stock opinions add anything over a simple formula?**

It runs two portfolios side by side with identical rules. One ranks stocks with an LLM, the other with
plain maths. Any difference between them comes from the LLM.

## How a weekly run works

1. **Collect** prices and financials for the whole S&P 500 (Yahoo), economic data (FRED), and news (Google News, Wikipedia).
2. **Screen** every company on value, momentum and quality compared with its own sector. *This ranking is the baseline.*
3. **Score** the top 100, plus anything already owned, with an LLM. Each stock is scored three times and averaged.
4. **Build** both portfolios with fixed rules: 10 stocks, steadier stocks get more money, limits per stock and per sector,
   and at most 3 stocks replaced a week.
5. **Fill** the trades at the first market open *after* the decision, with a trading cost. The next run records this.

The LLM never chooses weights or places trades. It writes opinions; code makes the decisions.

## Setup (Windows)

Keep the project in a short path such as `C:\Users\you\gemini-vs-formula`. Very long paths stop some packages from loading.

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
```

Get a free key at https://aistudio.google.com/apikey and leave billing off. Copy `.env.example` to `.env` and paste the
key into it. `.env` is ignored by git; never share it.

## Use

| Command (after `.venv\Scripts\python -m`) | What it does |
|---|---|
| `pytest` | Runs the automated tests |
| `hedgefund screen` | Ranks the S&P 500. No key needed |
| `hedgefund run --demo` | Full run with **made-up** scores, saved separately in `demo/`. No key needed |
| `hedgefund check` | Tests your key and the model names |
| `hedgefund run` | The real weekly run. Skips itself if one was done in the last 4 days |
| `hedgefund track` | Updates performance through the latest close. No key needed, never makes decisions |
| `hedgefund site` | Builds the website into `site/` |
| `hedgefund summary` | Rewrites the latest summary if it failed. Never changes trades |

All settings are in `config.toml`. If a run is interrupted, run it again and it continues where it stopped.

## Automation

GitHub Actions runs everything for free, so no computer needs to stay on.

| Workflow | When | What it does |
|---|---|---|
| Weekly rebalance | Saturday morning (Sunday if Saturday failed) | Picks trades, which fill at the next market open |
| Daily tracking | Weekday evenings | Fills trades and records closing values |
| Website | After either of those, and on code changes | Rebuilds the public page |
| Tests | Every code change | Runs the tests |

Results are committed to this repository, so its history shows when every decision was made. The Gemini key is stored as an
encrypted repository secret named `GEMINI_API_KEY`. GitHub now keeps the official record: run `git pull` to get the latest
results, and avoid `hedgefund run` or `hedgefund track` on your own copy.

## Where things are

| Path | Contents |
|---|---|
| `src/hedgefund/data.py` | Downloads: prices, financials, news, macro |
| `src/hedgefund/screen.py` | The formula ranking (the baseline) |
| `src/hedgefund/llm.py` | Gemini, free-tier limits, saved answers |
| `src/hedgefund/analyst.py` | Prompts and score checking |
| `src/hedgefund/portfolio.py` | Rules for choosing and weighting stocks |
| `src/hedgefund/account.py` | The simulated account: trades, costs, dividends, splits |
| `src/hedgefund/pipeline.py` | One weekly run, in order |
| `runs/<date>/` | Everything behind each decision |
| `src/hedgefund/site.py`, `web/index.html` | The website |
| `src/hedgefund/alpha.py` | Return adjusted for risk |
| `src/hedgefund/tracking.py` | Compares both portfolios with the market |
| `performance/` | Daily values and results |
| `state/` | The two accounts and the benchmarks |

## How performance is measured

Both portfolios are compared with SPY (the S&P 500) and RSP (the same stocks, equally weighted). Each fund is bought at the
same opening bell as our first trades, with the same cost, and its dividends are reinvested. Our own dividends wait in cash
until the next rebalance, which slightly favours the funds.

Raw return is the headline. Two alphas are shown beneath it, for each portfolio and for the gap between them:

- **Market alpha:** regression on SPY's return above cash (3-month Treasury bills).
- **4-factor alpha:** Fama-French market, size and value, plus momentum, from Ken French's data library. It is published about
  two months late, so this number trails the other.

Both use daily returns, exclude the first day, use Newey-West errors (5 lags), and multiply the daily alpha by 252.
This method was fixed on 2026-12-29, before any performance had been recorded.

No verdict is given before 60 trading days. After that, a gap is called more than luck only if its t-statistic is 2 or more.
Checking often makes a lucky pass more likely, so treat even that as a hint, not proof.

## Rule changes

Changing rules after seeing results would make the track record meaningless, so every change is listed here.

| Date | Change | Known results at the time |
|---|---|---|
| 2026-12-28 | First run | none |
| 2026-12-28 | From the second run, LLM scores are compared with their sector's average, because Gemini scored Energy 67 and Utilities 47 on average | none (no trades had filled) |

## Known limits

- Yahoo data is unofficial and can be wrong, late or refused.
- Headlines give the LLM titles only, not full articles.
- LLM scores are opinions and vary between runs; `score_spread` in `stocks.csv` records by how much.
- There is no backtest on purpose. The model may already know what happened in the past, which would flatter the results.
- A few months of live results are not enough to prove skill.

For education only. Not investment advice.
