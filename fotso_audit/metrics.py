"""
Statistical metrics for trading strategy audits.

All functions accept either a pandas Series, a numpy array, or a Python list.
Returns are interpreted as period returns (not equity values) unless noted.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from fotso_audit.exceptions import MetricsError

ArrayLike = Iterable[float]


def _to_array(values: ArrayLike) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise MetricsError("Empty input — at least one observation is required.")
    return arr


# ──────────────────────────────────────────────────────────────────────
# Risk-adjusted return metrics
# ──────────────────────────────────────────────────────────────────────

def sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Annualised Sharpe ratio.

    Parameters
    ----------
    returns : iterable of float
        Period returns (decimal, e.g. 0.01 for +1%).
    risk_free_rate : float
        Annual risk-free rate as decimal (e.g. 0.04 for 4%). Default 0.
    periods_per_year : int
        Number of return observations in one year.
        252 for daily trading days, 52 for weekly, 12 for monthly, etc.

    Returns
    -------
    float
        Annualised Sharpe ratio. Returns 0.0 if returns have no variance.
    """
    r = _to_array(returns)
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    std = excess.std(ddof=1) if r.size > 1 else 0.0
    if std < 1e-12:
        return 0.0
    return float((excess.mean() / std) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Annualised Sortino ratio. Uses downside deviation instead of total stddev.

    Returns infinity (np.inf) if there are no negative returns and the mean
    excess return is positive.
    """
    r = _to_array(returns)
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    downside = excess[excess < 0]
    if downside.size == 0:
        return float("inf") if excess.mean() > 0 else 0.0
    dstd = downside.std(ddof=1) if downside.size > 1 else abs(downside[0])
    if dstd == 0:
        return 0.0
    return float((excess.mean() / dstd) * np.sqrt(periods_per_year))


def profit_factor(returns: ArrayLike) -> float:
    """
    Profit Factor = sum(gains) / abs(sum(losses)).

    Healthy range typically 1.2 – 2.5. Above 4 is suspicious. Above 10 is
    almost always a sign of curve-fitting or a fragile strategy.
    """
    r = _to_array(returns)
    gains = r[r > 0].sum()
    losses = abs(r[r < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


# ──────────────────────────────────────────────────────────────────────
# Drawdown-based metrics
# ──────────────────────────────────────────────────────────────────────

def max_drawdown(equity_curve: ArrayLike) -> float:
    """
    Maximum drawdown as a positive fraction (0.0 – 1.0).

    Parameters
    ----------
    equity_curve : iterable of float
        Equity values over time (starting from initial capital). NOT returns.

    Returns
    -------
    float
        Max drawdown as positive decimal. 0.15 means 15% peak-to-trough loss.
    """
    eq = _to_array(equity_curve)
    if (eq <= 0).any():
        raise MetricsError(
            "Equity curve contains non-positive values — "
            "pass equity (cumulative capital), not returns."
        )
    cummax = np.maximum.accumulate(eq)
    drawdowns = (eq - cummax) / cummax
    return float(abs(drawdowns.min()))


def recovery_factor(equity_curve: ArrayLike) -> float:
    """
    Recovery Factor = total return / max drawdown.

    Measures how many units of return per unit of drawdown risk.
    Above 3 is healthy. Above 10 means the strategy hasn't yet experienced
    its true max drawdown — the sample is probably too short.
    """
    eq = _to_array(equity_curve)
    total_return = (eq[-1] / eq[0]) - 1
    mdd = max_drawdown(eq)
    if mdd == 0:
        return float("inf") if total_return > 0 else 0.0
    return float(total_return / mdd)


def calmar_ratio(
    returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Calmar Ratio = annualised return / max drawdown.

    Built from period returns (decimal). Internally computes the equity curve
    and the max DD.
    """
    r = _to_array(returns)
    equity = np.cumprod(1 + r)
    annualised_return = equity[-1] ** (periods_per_year / r.size) - 1
    mdd = max_drawdown(equity)
    if mdd == 0:
        return float("inf") if annualised_return > 0 else 0.0
    return float(annualised_return / mdd)


# ──────────────────────────────────────────────────────────────────────
# Trade-level metrics
# ──────────────────────────────────────────────────────────────────────

def win_rate(trade_profits: ArrayLike) -> float:
    """Fraction of trades with profit > 0."""
    arr = _to_array(trade_profits)
    return float((arr > 0).sum() / arr.size)


def expectancy(trade_profits: ArrayLike) -> float:
    """
    Per-trade expectancy in the same currency as trade_profits.

    = win_rate × avg_win  −  loss_rate × avg_loss
    """
    arr = _to_array(trade_profits)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    n = arr.size
    if n == 0:
        return 0.0
    p_win = wins.size / n
    p_loss = losses.size / n
    avg_win = wins.mean() if wins.size > 0 else 0.0
    avg_loss = abs(losses.mean()) if losses.size > 0 else 0.0
    return float(p_win * avg_win - p_loss * avg_loss)


def z_score_streaks(trade_profits: ArrayLike) -> float:
    """
    Z-score of win/loss streak randomness (Wald-Wolfowitz runs test).

    Interpretation:
      |Z| < 1.96  → streaks are statistically random (good).
      Z > 1.96    → fewer streaks than random (trends/clusters present).
      Z < -1.96   → more streaks than random (alternation, possibly martingale).

    Returns 0.0 if the input has fewer than 2 wins and 2 losses
    (test not meaningful).
    """
    arr = _to_array(trade_profits)
    signs = np.sign(arr)
    signs = signs[signs != 0]  # ignore breakeven trades
    wins = int((signs > 0).sum())
    losses = int((signs < 0).sum())
    n = wins + losses
    if wins < 2 or losses < 2 or n < 4:
        return 0.0
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    expected_runs = (2 * wins * losses) / n + 1
    numerator = 2 * wins * losses * (2 * wins * losses - n)
    denominator = n * n * (n - 1)
    variance = numerator / denominator if denominator > 0 else 0.0
    if variance <= 0:
        return 0.0
    return float((runs - expected_runs) / np.sqrt(variance))


# ──────────────────────────────────────────────────────────────────────
# Monte Carlo
# ──────────────────────────────────────────────────────────────────────

def monte_carlo_bootstrap(
    returns: ArrayLike,
    n_simulations: int = 1000,
    periods: int | None = None,
    seed: int = 42,
) -> dict:
    """
    Bootstrap the period returns N times to estimate distribution of final P&L.

    Parameters
    ----------
    returns : iterable of float
        Period returns (decimal).
    n_simulations : int
        Number of bootstrap paths.
    periods : int, optional
        Length of each simulated path. Defaults to the input length.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    dict with keys: mean, std, percentile_5, percentile_95, p_loss,
    median, worst, best.
    """
    r = _to_array(returns)
    if periods is None:
        periods = r.size
    rng = np.random.default_rng(seed)
    finals = np.empty(n_simulations, dtype=float)
    for i in range(n_simulations):
        sample = rng.choice(r, size=periods, replace=True)
        finals[i] = np.prod(1 + sample) - 1
    return {
        "n_simulations": int(n_simulations),
        "periods": int(periods),
        "mean": float(finals.mean()),
        "std": float(finals.std(ddof=1)),
        "median": float(np.median(finals)),
        "percentile_5": float(np.percentile(finals, 5)),
        "percentile_95": float(np.percentile(finals, 95)),
        "worst": float(finals.min()),
        "best": float(finals.max()),
        "p_loss": float((finals < 0).sum() / finals.size),
    }
