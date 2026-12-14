"""
Live monitoring — compare a live (demo or real) track record to its backtest.

FOTSO Live Monitoring Framework v1.0: run weekly once an EA goes live.
The kill-switch rule is simple: an EA that breaks in live gets stopped,
not hoped for.
"""

from __future__ import annotations

import pandas as pd

from fotso_audit.report import compute_all_metrics

DD_ALERT_MULTIPLE = 1.5      # live DD > 1.5 x backtest DD → alert
EXPECTANCY_DROP_ALERT = 0.5  # live expectancy < 50% of backtest → edge eroded
WIN_RATE_DROP_ALERT = 0.10   # live win rate 10 points below backtest → drift


def compare_live_to_backtest(
    live_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    starting_equity: float = 10_000.0,
    kill_switch_dd: float | None = None,
) -> dict:
    """
    Compare live trades to backtest trades and raise alerts.

    Parameters
    ----------
    live_df, backtest_df : pd.DataFrame
        Parsed trade histories (at least a 'profit' column).
    starting_equity : float
        Same account size for both, so drawdowns are comparable.
    kill_switch_dd : float, optional
        Hard drawdown limit (e.g. 0.05 for a prop-firm daily rule). Reaching
        80% of it raises a KILL-SWITCH alert.

    Returns
    -------
    dict with keys ``live``, ``backtest`` (metric dicts), ``alerts`` (list of
    str) and ``action`` ("CONTINUE", "WATCH" or "STOP").
    """
    live = compute_all_metrics(live_df, starting_equity=starting_equity)
    bt = compute_all_metrics(backtest_df, starting_equity=starting_equity)
    alerts: list[str] = []
    stop = False

    live_dd, bt_dd = live.get("max_drawdown", 0.0), bt.get("max_drawdown", 0.0)
    if bt_dd > 0 and live_dd > DD_ALERT_MULTIPLE * bt_dd:
        alerts.append(
            f"Live drawdown {live_dd:.1%} > {DD_ALERT_MULTIPLE}x backtest drawdown {bt_dd:.1%}"
        )
        stop = True

    if kill_switch_dd is not None and live_dd >= 0.8 * kill_switch_dd:
        alerts.append(
            f"KILL-SWITCH: live drawdown {live_dd:.1%} reached 80% of the {kill_switch_dd:.1%} limit"
        )
        stop = True

    live_exp, bt_exp = live.get("expectancy_per_trade", 0.0), bt.get("expectancy_per_trade", 0.0)
    if bt_exp > 0 and live_exp < EXPECTANCY_DROP_ALERT * bt_exp:
        alerts.append(
            f"Expectancy per trade {live_exp:.2f} < {EXPECTANCY_DROP_ALERT:.0%} of backtest {bt_exp:.2f}: "
            "edge eroded (spread, slippage or regime change)"
        )

    live_wr, bt_wr = live.get("win_rate", 0.0), bt.get("win_rate", 0.0)
    if bt_wr - live_wr > WIN_RATE_DROP_ALERT:
        alerts.append(
            f"Win rate {live_wr:.1%} vs backtest {bt_wr:.1%}: behavioural drift"
        )

    action = "STOP" if stop else ("WATCH" if alerts else "CONTINUE")
    return {"live": live, "backtest": bt, "alerts": alerts, "action": action}
