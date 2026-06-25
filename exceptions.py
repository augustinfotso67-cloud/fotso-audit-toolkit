"""Custom exceptions for fotso_audit."""


class FotsoAuditError(Exception):
    """Base exception for all fotso_audit errors."""


class ParserError(FotsoAuditError):
    """Raised when a backtest file cannot be parsed."""


class MetricsError(FotsoAuditError):
    """Raised when a metric cannot be computed (insufficient data, etc.)."""
