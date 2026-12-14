"""
Audit report generation + verdict synthesis.

The FOTSO methodology applies a deterministic verdict based on three
primary metrics (Sharpe, Max Drawdown, Profit Factor), with three tiers:

  DEPLOYABLE      — Sharpe >= 0.7  AND  Max DD <= 10%  AND  PF >= 1.10
  NEEDS REVISION  — Sharpe >= 0.5  AND  Max DD <= 20%  AND  PF >= 1.00
  UNUSABLE        — anything else

These thresholds are intentionally conservative.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from fotso_audit.metrics import (
    sharpe_ratio,
    sortino_ratio,
    profit_factor,
    max_drawdown,
    recovery_factor,
    calmar_ratio,
    win_rate,
    expectancy,
    z_score_streaks,
    monte_carlo_bootstrap,
)


VERDICT_DEPLOYABLE = "DEPLOYABLE"
VERDICT_NEEDS_REVISION = "NEEDS REVISION"
VERDICT_UNUSABLE = "UNUSABLE"


# ──────────────────────────────────────────────────────────────────────
# Verdict synthesis
# ──────────────────────────────────────────────────────────────────────

MIN_TRADES_FOR_DEPLOYABLE = 30


def audit_verdict(metrics: dict) -> tuple[str, list[str]]:
    """
    Apply FOTSO methodology to compute a verdict from a metrics dict.

    Thresholds (any single failure downgrades to the next tier):

    ===============  ========  ========  =============
    Tier             Sharpe    Max DD    Profit factor
    ===============  ========  ========  =============
    DEPLOYABLE       >= 0.70   <= 10%    >= 1.10
    NEEDS REVISION   >= 0.50   <= 20%    >= 1.00
    UNUSABLE         otherwise
    ===============  ========  ========  =============

    A strategy with fewer than ``MIN_TRADES_FOR_DEPLOYABLE`` trades can never
    be DEPLOYABLE: the sample is too small to distinguish edge from luck.

    Returns
    -------
    (verdict_str, reasons_list)
        verdict_str ∈ {"DEPLOYABLE", "NEEDS REVISION", "UNUSABLE"}
        reasons_list: list of human-readable reasons supporting the verdict.
    """
    sharpe = metrics.get("sharpe_ratio", 0.0)
    mdd = metrics.get("max_drawdown", 1.0)
    pf = metrics.get("profit_factor", 0.0)
    n_trades = metrics.get("trades_count")

    # UNUSABLE — any hard failure
    hard: list[str] = []
    if sharpe < 0.5:
        hard.append(f"Sharpe {sharpe:.2f} < 0.50 (no risk-adjusted edge)")
    if mdd > 0.20:
        hard.append(f"Max drawdown {mdd:.1%} > 20% (capital preservation failure)")
    if pf < 1.00:
        hard.append(f"Profit factor {pf:.2f} < 1.00 (losing strategy)")
    if hard:
        return VERDICT_UNUSABLE, hard

    # NEEDS REVISION — every soft failure is reported, nothing else
    soft: list[str] = []
    if sharpe < 0.7:
        soft.append(f"Sharpe {sharpe:.2f} in [0.50, 0.70)")
    if mdd > 0.10:
        soft.append(f"Max drawdown {mdd:.1%} in (10%, 20%]")
    if pf < 1.10:
        soft.append(f"Profit factor {pf:.2f} in [1.00, 1.10)")
    if n_trades is not None and n_trades < MIN_TRADES_FOR_DEPLOYABLE:
        soft.append(
            f"Only {n_trades} trades < {MIN_TRADES_FOR_DEPLOYABLE} "
            "(sample too small to tell edge from luck)"
        )
    if soft:
        return VERDICT_NEEDS_REVISION, soft

    return VERDICT_DEPLOYABLE, [
        f"Sharpe {sharpe:.2f} >= 0.70",
        f"Max drawdown {mdd:.1%} <= 10%",
        f"Profit factor {pf:.2f} >= 1.10",
    ]


# ──────────────────────────────────────────────────────────────────────
# All-in-one metrics computation
# ──────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    trades_df: pd.DataFrame,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    starting_equity: float = 10_000.0,
) -> dict:
    """
    Compute the full FOTSO metric suite from a parsed trades DataFrame.

    Parameters
    ----------
    trades_df : pd.DataFrame
        Must have at least a 'profit' column (currency-denominated P&L per trade).
    periods_per_year : int
        For Sharpe/Sortino annualisation, choose 252 (daily), 52 (weekly),
        12 (monthly), or your trade frequency proxy.
    risk_free_rate : float
        Annual risk-free rate as decimal.
    starting_equity : float
        Account size assumption for max-drawdown calc.

    Returns
    -------
    dict of metric name → value, plus a 'trades_count' field.
    """
    if "profit" not in trades_df.columns:
        raise ValueError("trades_df must contain a 'profit' column.")

    profits = trades_df["profit"].dropna().to_numpy()
    if profits.size == 0:
        return {"trades_count": 0, "error": "No valid profit data."}

    # Per-trade returns expressed as fraction of starting equity.
    returns = profits / starting_equity
    equity = starting_equity + np.cumsum(profits)

    metrics: dict[str, Any] = {
        "trades_count": int(profits.size),
        "total_profit": float(profits.sum()),
        "starting_equity": float(starting_equity),
        "final_equity": float(equity[-1]),
        "total_return_pct": float((equity[-1] / starting_equity - 1) * 100),
        "win_rate": win_rate(profits),
        "expectancy_per_trade": expectancy(profits),
        "avg_win": float(profits[profits > 0].mean()) if (profits > 0).any() else 0.0,
        "avg_loss": float(profits[profits < 0].mean()) if (profits < 0).any() else 0.0,
        "best_trade": float(profits.max()),
        "worst_trade": float(profits.min()),
        "profit_factor": profit_factor(returns),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "recovery_factor": recovery_factor(equity),
        "calmar_ratio": calmar_ratio(returns, periods_per_year),
        "z_score_streaks": z_score_streaks(profits),
    }

    # Monte Carlo on per-trade returns
    if profits.size >= 30:
        metrics["monte_carlo"] = monte_carlo_bootstrap(returns, n_simulations=1000)

    return metrics


# ──────────────────────────────────────────────────────────────────────
# Report rendering
# ──────────────────────────────────────────────────────────────────────

def generate_audit_report(
    metrics: dict,
    output: str = "markdown",
    strategy_name: str = "Unnamed Strategy",
) -> str:
    """
    Generate a human-readable audit report.

    Parameters
    ----------
    metrics : dict
        Output of compute_all_metrics().
    output : str
        'markdown' (default) or 'plain'.
    strategy_name : str
        Display name for the report header.

    Returns
    -------
    str
        Formatted report ready to write to file or display.
    """
    verdict, reasons = audit_verdict(metrics)

    if output == "markdown":
        return _render_markdown(metrics, verdict, reasons, strategy_name)
    elif output == "plain":
        return _render_plain(metrics, verdict, reasons, strategy_name)
    else:
        raise ValueError(f"Unsupported output format: {output!r}. Use 'markdown' or 'plain'.")


def _render_markdown(metrics: dict, verdict: str, reasons: list[str], name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mc = metrics.get("monte_carlo", {})

    md = [
        f"# FOTSO Audit Report — {name}",
        "",
        f"_Generated {ts} by fotso-audit-toolkit_",
        "",
        f"## Verdict: **{verdict}**",
        "",
        "### Reasons",
    ]
    md.extend(f"- {r}" for r in reasons)
    md.extend([
        "",
        "## Key statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Trades count | {metrics.get('trades_count', 0)} |",
        f"| Total profit | {metrics.get('total_profit', 0):.2f} |",
        f"| Starting equity | {metrics.get('starting_equity', 0):.2f} |",
        f"| Final equity | {metrics.get('final_equity', 0):.2f} |",
        f"| Total return | {metrics.get('total_return_pct', 0):.2f}% |",
        f"| Win rate | {metrics.get('win_rate', 0):.1%} |",
        f"| Avg winning trade | {metrics.get('avg_win', 0):.2f} |",
        f"| Avg losing trade | {metrics.get('avg_loss', 0):.2f} |",
        f"| Best trade | {metrics.get('best_trade', 0):.2f} |",
        f"| Worst trade | {metrics.get('worst_trade', 0):.2f} |",
        f"| Expectancy per trade | {metrics.get('expectancy_per_trade', 0):.2f} |",
        "",
        "## Risk-adjusted metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Sharpe ratio | {metrics.get('sharpe_ratio', 0):.2f} |",
        f"| Sortino ratio | {metrics.get('sortino_ratio', 0):.2f} |",
        f"| Profit factor | {metrics.get('profit_factor', 0):.2f} |",
        f"| Max drawdown | {metrics.get('max_drawdown', 0):.1%} |",
        f"| Recovery factor | {metrics.get('recovery_factor', 0):.2f} |",
        f"| Calmar ratio | {metrics.get('calmar_ratio', 0):.2f} |",
        f"| Z-score (streaks) | {metrics.get('z_score_streaks', 0):.2f} |",
    ])

    if mc:
        md.extend([
            "",
            "## Monte Carlo bootstrap (1000 simulations)",
            "",
            "| Statistic | Value |",
            "|---|---|",
            f"| Mean final return | {mc.get('mean', 0):.2%} |",
            f"| Median final return | {mc.get('median', 0):.2%} |",
            f"| 5th percentile | {mc.get('percentile_5', 0):.2%} |",
            f"| 95th percentile | {mc.get('percentile_95', 0):.2%} |",
            f"| Worst path | {mc.get('worst', 0):.2%} |",
            f"| Best path | {mc.get('best', 0):.2%} |",
            f"| Probability of loss | {mc.get('p_loss', 0):.1%} |",
        ])

    md.extend([
        "",
        "---",
        "",
        "_FOTSO COMPANY — Anti-overfit. Anti-guru. Data first._",
    ])
    return "\n".join(md)


def _render_plain(metrics: dict, verdict: str, reasons: list[str], name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"FOTSO AUDIT REPORT — {name}",
        f"Generated {ts}",
        "",
        f"VERDICT: {verdict}",
        "",
        "Reasons:",
    ]
    lines.extend(f"  - {r}" for r in reasons)
    lines.append("")
    lines.append("Key statistics:")
    for key in (
        "trades_count", "total_profit", "starting_equity", "final_equity",
        "total_return_pct", "win_rate", "expectancy_per_trade",
        "sharpe_ratio", "sortino_ratio", "profit_factor",
        "max_drawdown", "recovery_factor", "calmar_ratio", "z_score_streaks",
    ):
        v = metrics.get(key)
        if v is not None:
            lines.append(f"  {key:24s} = {v}")
    return "\n".join(lines)
