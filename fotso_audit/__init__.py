"""fotso-audit-toolkit — open quantitative audit toolkit (FOTSO COMPANY)."""

from fotso_audit.exceptions import FotsoAuditError, MetricsError, ParserError
from fotso_audit.metrics import (
    calmar_ratio,
    expectancy,
    max_drawdown,
    monte_carlo_bootstrap,
    profit_factor,
    recovery_factor,
    sharpe_ratio,
    sortino_ratio,
    win_rate,
    z_score_streaks,
)
from fotso_audit.monitoring import compare_live_to_backtest
from fotso_audit.parser import parse_csv_trades, parse_mt5_htm, parse_mt5_xlsx
from fotso_audit.red_flags import RedFlag, detect_red_flags, manual_flag
from fotso_audit.report import audit_verdict, compute_all_metrics, generate_audit_report

__version__ = "0.1.0"

__all__ = [
    "FotsoAuditError", "MetricsError", "ParserError",
    "calmar_ratio", "expectancy", "max_drawdown", "monte_carlo_bootstrap",
    "profit_factor", "recovery_factor", "sharpe_ratio", "sortino_ratio",
    "win_rate", "z_score_streaks",
    "parse_csv_trades", "parse_mt5_htm", "parse_mt5_xlsx",
    "RedFlag", "detect_red_flags", "manual_flag",
    "compare_live_to_backtest",
    "audit_verdict", "compute_all_metrics", "generate_audit_report",
]
