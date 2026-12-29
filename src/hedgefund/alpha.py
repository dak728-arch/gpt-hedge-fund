"""Alpha: the return left over after paying for the risks taken.

Regress a portfolio's daily return above cash on the returns of known risks. The slopes (betas) say how much
of each risk it took. The intercept, scaled to a year, is alpha.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from .data import _get, fetch_fred

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
YEAR = 252
FACTORS = {"Mkt-RF": "market", "SMB": "size", "HML": "value", "Mom": "momentum"}


def parse_french(raw: bytes) -> pd.DataFrame:
    """Daily factor returns in percent -> fractions. Missing values are written as -99.99 or -999."""
    archive = zipfile.ZipFile(io.BytesIO(raw))
    lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(","))
    names = [c.strip() for c in lines[start].split(",")[1:]]
    rows = [line.split(",") for line in lines[start + 1:] if line[:8].isdigit()]
    df = pd.DataFrame([[float(v) for v in r[1:]] for r in rows], columns=names,
                      index=pd.to_datetime([r[0].strip() for r in rows], format="%Y%m%d"))
    return df.mask(df <= -99) / 100


def fetch_factors() -> pd.DataFrame:
    """Size, value and market from the Fama-French 3-factor model, plus momentum (together, the Carhart model)."""
    three, mom = (parse_french(_get(FRENCH + f, headers=None).content)
                  for f in ("F-F_Research_Data_Factors_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"))
    return three.join(mom, how="inner").dropna()


def fetch_cash_rate() -> pd.Series:
    """What cash earns per trading day: the 3-month Treasury bill rate."""
    return fetch_fred("DTB3") / 100 / YEAR


def regress(y: np.ndarray, factors: np.ndarray, lags: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with Newey-West errors, which stay honest when one day's return is related to the next."""
    X = np.column_stack([np.ones(len(y)), factors])
    bread = np.linalg.inv(X.T @ X)
    coef = bread @ X.T @ y
    u = X * (y - X @ coef)[:, None]
    meat = u.T @ u
    for lag in range(1, lags + 1):
        g = u[lag:].T @ u[:-lag]
        meat += (1 - lag / (lags + 1)) * (g + g.T)
    scale = len(y) / (len(y) - X.shape[1])
    return coef, np.sqrt(np.diag(bread @ meat @ bread) * scale)


def _estimate(y: pd.Series, factors: pd.DataFrame, enough: int) -> dict:
    data = pd.concat([y.rename("y"), factors], axis=1).dropna()
    result = {"days": len(data), "through": data.index[-1].date().isoformat() if len(data) else None}
    if len(data) < enough:
        return result | {"verdict": "too early to tell"}
    coef, error = regress(data["y"].to_numpy(), data[factors.columns].to_numpy())
    t = float(coef[0] / error[0])
    return result | {
        "alpha": float(coef[0] * YEAR), "low": float((coef[0] - 1.96 * error[0]) * YEAR),
        "high": float((coef[0] + 1.96 * error[0]) * YEAR), "t_stat": t,
        "betas": {name: float(b) for name, b in zip(factors.columns, coef[1:])},
        "verdict": "unlikely to be luck alone" if abs(t) >= 2 else "could easily be luck"}


def measure(table: pd.DataFrame, enough: int, cash_rate=fetch_cash_rate, factors=fetch_factors) -> dict:
    """table: daily values. Returns both alphas for Gemini, the formula, and the gap between them.

    The first day is left out: it runs from the opening bell and includes the one-off cost of buying everything.
    Nothing is downloaded until there are enough days to use it.
    """
    returns = table.set_axis(pd.to_datetime(table.index)).pct_change().iloc[2:]
    names = ["llm", "baseline", "gap"]
    if len(returns) < enough:
        waiting = {"days": len(returns), "through": None, "verdict": "too early to tell"}
        return {"market": dict.fromkeys(names, waiting), "four_factor": dict.fromkeys(names, waiting)}

    def estimate(cash: pd.Series, risks: pd.DataFrame) -> dict:
        ys = {"llm": returns["llm"] - cash, "baseline": returns["baseline"] - cash,
              "gap": returns["llm"] - returns["baseline"]}  # cash cancels out in a gap
        return {n: _estimate(ys[n], risks, enough) for n in names}

    def market():
        cash = cash_rate().reindex(returns.index, method="ffill")
        return estimate(cash, (returns["SPY"] - cash).to_frame("market"))

    def four_factor():
        f = factors().reindex(returns.index)
        return estimate(f["RF"], f[list(FACTORS)].rename(columns=FACTORS))

    out = {}
    for name, fn in (("market", market), ("four_factor", four_factor)):
        try:
            out[name] = fn()
        except Exception as e:  # a missing download must not stop the day's tracking
            out[name] = {n: {"days": len(returns), "through": None, "verdict": f"unavailable today ({type(e).__name__})"} for n in names}
    return out
