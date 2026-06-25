"""Tests for the metrics module against known-value fixtures."""

import math

import numpy as np
import pytest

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
from fotso_audit.exceptions import MetricsError


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def zero_returns():
    return [0.0] * 100


@pytest.fixture
def constant_positive():
    return [0.001] * 100


@pytest.fixture
def random_returns():
    rng = np.random.default_rng(42)
    return rng.normal(0.0005, 0.01, 252).tolist()


@pytest.fixture
def simple_equity_curve():
    # 10k → 11k → 10k → 12k (DD = (11-10)/11 = 9.09%)
    return [10_000, 11_000, 10_000, 12_000]


@pytest.fixture
def alternating_trades():
    # Perfectly alternating wins/losses
    return [10, -8, 12, -9, 11, -7, 10, -8, 12, -10]


# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────

class TestEmptyInput:
    def test_sharpe_empty_raises(self):
        with pytest.raises(MetricsError):
            sharpe_ratio([])

    def test_max_drawdown_empty_raises(self):
        with pytest.raises(MetricsError):
            max_drawdown([])


class TestZeroVariance:
    def test_sharpe_zero_returns_is_zero(self, zero_returns):
        assert sharpe_ratio(zero_returns) == 0.0

    def test_sharpe_constant_positive_is_zero_when_no_variance(self, constant_positive):
        # zero std → defined as 0 per our convention
        assert sharpe_ratio(constant_positive) == 0.0


class TestSharpe:
    def test_random_returns_sharpe_is_finite(self, random_returns):
        s = sharpe_ratio(random_returns, periods_per_year=252)
        assert math.isfinite(s)

    def test_known_value(self):
        # Mean 0.001, stddev ~0.01, annualised Sharpe ≈ 1.587
        returns = [0.011, -0.009, 0.011, -0.009] * 25
        s = sharpe_ratio(returns, periods_per_year=252)
        assert 1.0 < s < 2.0


class TestSortino:
    def test_no_downside_returns_inf(self):
        returns = [0.01] * 50
        assert sortino_ratio(returns) == float("inf")

    def test_random_returns_sortino_is_finite(self, random_returns):
        assert math.isfinite(sortino_ratio(random_returns))


class TestProfitFactor:
    def test_pure_winners(self):
        assert profit_factor([1.0, 2.0, 3.0]) == float("inf")

    def test_pure_losers(self):
        assert profit_factor([-1.0, -2.0]) == 0.0

    def test_known_value(self):
        # gains = 10, losses = 5  → PF = 2.0
        pf = profit_factor([5, 5, -3, -2])
        assert pf == 2.0


class TestMaxDrawdown:
    def test_known_drawdown(self, simple_equity_curve):
        # Peak 11000, trough 10000 → DD = 1000/11000 = 0.0909...
        mdd = max_drawdown(simple_equity_curve)
        assert abs(mdd - 1 / 11) < 1e-6

    def test_monotone_growth_zero_dd(self):
        eq = [10_000, 10_500, 11_000, 12_000]
        assert max_drawdown(eq) == 0.0

    def test_non_positive_raises(self):
        with pytest.raises(MetricsError):
            max_drawdown([10_000, 5_000, -1_000])


class TestRecoveryFactor:
    def test_known_value(self, simple_equity_curve):
        # Total return = 12000/10000 - 1 = 0.20
        # Max DD = 1/11 ≈ 0.0909
        # Recovery = 0.20 / 0.0909 ≈ 2.20
        rf = recovery_factor(simple_equity_curve)
        assert 2.0 < rf < 2.4


class TestCalmar:
    def test_finite_value(self, random_returns):
        c = calmar_ratio(random_returns, periods_per_year=252)
        assert math.isfinite(c) or c == float("inf")


class TestWinRate:
    def test_basic(self):
        assert win_rate([1, -1, 1, -1, 1]) == 0.6

    def test_all_winners(self):
        assert win_rate([1, 2, 3]) == 1.0

    def test_all_losers(self):
        assert win_rate([-1, -2]) == 0.0


class TestExpectancy:
    def test_alternating(self, alternating_trades):
        # 5 wins avg 11, 5 losses avg 8.4
        # exp = 0.5 * 11 - 0.5 * 8.4 = 1.3
        e = expectancy(alternating_trades)
        assert 1.0 < e < 1.6

    def test_break_even(self):
        # 2 winners of +1, 2 losers of -1  → expectancy 0
        e = expectancy([1, 1, -1, -1])
        assert e == 0.0


class TestZScoreStreaks:
    def test_alternating_high_z(self, alternating_trades):
        # Perfectly alternating = positive Z (more runs than expected by chance)
        z = z_score_streaks(alternating_trades)
        assert z > 2.0  # statistically significant alternation

    def test_too_few_data_returns_zero(self):
        assert z_score_streaks([1, -1]) == 0.0


class TestMonteCarlo:
    def test_output_shape(self, random_returns):
        out = monte_carlo_bootstrap(random_returns, n_simulations=100)
        assert set(out.keys()) >= {
            "mean", "std", "median", "percentile_5", "percentile_95",
            "worst", "best", "p_loss",
        }

    def test_deterministic_with_seed(self, random_returns):
        a = monte_carlo_bootstrap(random_returns, n_simulations=200, seed=7)
        b = monte_carlo_bootstrap(random_returns, n_simulations=200, seed=7)
        assert a["mean"] == b["mean"]
