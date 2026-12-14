"""Tests for the FOTSO verdict logic."""

from fotso_audit.report import (
    VERDICT_DEPLOYABLE,
    VERDICT_NEEDS_REVISION,
    VERDICT_UNUSABLE,
    audit_verdict,
)

GOOD = {"sharpe_ratio": 1.2, "max_drawdown": 0.05, "profit_factor": 1.5, "trades_count": 200}


def test_deployable():
    verdict, reasons = audit_verdict(GOOD)
    assert verdict == VERDICT_DEPLOYABLE
    assert len(reasons) == 3


def test_small_sample_cannot_be_deployable():
    verdict, reasons = audit_verdict({**GOOD, "trades_count": 20})
    assert verdict == VERDICT_NEEDS_REVISION
    assert reasons == ["Only 20 trades < 30 (sample too small to tell edge from luck)"]


def test_needs_revision_lists_only_failing_criteria():
    verdict, reasons = audit_verdict({**GOOD, "max_drawdown": 0.15})
    assert verdict == VERDICT_NEEDS_REVISION
    assert len(reasons) == 1 and reasons[0].startswith("Max drawdown 15.0%")


def test_unusable_lists_every_hard_failure():
    verdict, reasons = audit_verdict(
        {"sharpe_ratio": 0.1, "max_drawdown": 0.35, "profit_factor": 0.8, "trades_count": 200}
    )
    assert verdict == VERDICT_UNUSABLE
    assert len(reasons) == 3


def test_unusable_beats_small_sample():
    verdict, _ = audit_verdict({**GOOD, "profit_factor": 0.9, "trades_count": 10})
    assert verdict == VERDICT_UNUSABLE


def test_missing_trades_count_is_not_penalised():
    metrics = {k: v for k, v in GOOD.items() if k != "trades_count"}
    assert audit_verdict(metrics)[0] == VERDICT_DEPLOYABLE
