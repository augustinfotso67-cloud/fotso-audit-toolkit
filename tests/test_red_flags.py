"""Tests for red-flag detection, daily returns and live monitoring."""

import numpy as np
import pandas as pd
import pytest

from fotso_audit import (
    audit_verdict,
    compare_live_to_backtest,
    compute_all_metrics,
    detect_red_flags,
    manual_flag,
)
from fotso_audit.red_flags import MAJOR, MINOR


def make_trades(profits, lots=None, symbols=None, start="2025-01-02", freq="B", hours=2):
    n = len(profits)
    opens = pd.date_range(start, periods=n, freq=freq) + pd.Timedelta(hours=9)
    return pd.DataFrame({
        "open_time": opens,
        "close_time": opens + pd.Timedelta(hours=hours),
        "symbol": symbols if symbols is not None else ["EURUSD", "XAUUSD"] * (n // 2) + ["EURUSD"] * (n % 2),
        "lots": lots if lots is not None else [0.1] * n,
        "profit": profits,
    })


def codes(flags):
    return {f.code for f in flags}


@pytest.fixture
def healthy():
    rng = np.random.default_rng(0)
    return make_trades(list(rng.normal(8, 20, 250).round(2)))


def test_healthy_strategy_has_no_flags(healthy):
    m = compute_all_metrics(healthy)
    assert m["return_basis"] == "daily"
    assert m["red_flags"] == []


def test_martingale_is_major():
    profits, lots = [], []
    lot = 0.1
    for i in range(60):
        win = i % 3 == 2
        profits.append(30.0 if win else -10.0)
        lots.append(lot)
        lot = 0.1 if win else lot * 2
    flags = detect_red_flags(make_trades(profits, lots), {})
    mart = [f for f in flags if f.code == "martingale"]
    assert mart and mart[0].severity == MAJOR


def test_overexposure():
    df = make_trades([5.0] * 10, freq="min", hours=5)
    assert "overexposure" in codes(detect_red_flags(df, {}))


def test_short_sample_and_single_instrument():
    df = make_trades([5.0, -2.0] * 10, symbols=["XAUUSD"] * 20)
    c = codes(detect_red_flags(df, {}))
    assert {"short_sample", "single_instrument"} <= c


def test_profit_factor_and_win_rate_flags(healthy):
    flags = detect_red_flags(healthy, {"profit_factor": 12, "win_rate": 0.95})
    sev = {f.code: f.severity for f in flags}
    assert sev["pf_fantasy"] == MAJOR
    assert sev["win_rate_too_high"] == MINOR


def test_manual_major_flag_forces_unusable(healthy):
    m = compute_all_metrics(healthy)
    verdict, reasons = audit_verdict(m, [manual_flag("dll_imports", "found in installer")])
    assert verdict == "UNUSABLE"
    assert any("DLL" in r for r in reasons)


def test_unknown_manual_flag():
    with pytest.raises(ValueError):
        manual_flag("nope")


def test_per_trade_fallback_without_close_time():
    m = compute_all_metrics(pd.DataFrame({"profit": [5.0, -2.0, 3.0, -1.0]}))
    assert m["return_basis"] == "per_trade"


def test_daily_returns_include_flat_days():
    # One trade a week: annualising per-trade returns with 252 overstates
    # Sharpe; the daily series (flat days included) must give a lower one.
    df = make_trades([10.0, -5.0] * 20, freq="7D")
    daily = compute_all_metrics(df)
    per_trade = compute_all_metrics(df[["profit"]])
    assert daily["return_basis"] == "daily"
    assert per_trade["return_basis"] == "per_trade"
    assert daily["sharpe_ratio"] < per_trade["sharpe_ratio"] / 2


def test_monitoring_stop_on_drawdown(healthy):
    live = make_trades([-50.0] * 20 + [10.0] * 5)
    res = compare_live_to_backtest(live, healthy)
    assert res["action"] == "STOP"
    assert res["alerts"]


def test_monitoring_continue_when_consistent(healthy):
    res = compare_live_to_backtest(healthy, healthy)
    assert res["action"] == "CONTINUE"
    assert res["alerts"] == []
