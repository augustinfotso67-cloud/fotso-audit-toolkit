"""
Example: end-to-end audit of a sample trade history.

Run from the repository root:
    python examples/audit_example.py
"""

from pathlib import Path

from fotso_audit import (
    parse_csv_trades,
    compute_all_metrics,
    generate_audit_report,
    audit_verdict,
)


def main() -> None:
    sample_path = Path(__file__).parent.parent / "tests" / "fixtures" / "sample_trades.csv"
    print(f"Loading sample trades from {sample_path}\n")

    trades = parse_csv_trades(sample_path)
    print(f"Loaded {len(trades)} trades. Columns: {list(trades.columns)}\n")

    metrics = compute_all_metrics(trades, starting_equity=10_000, periods_per_year=252)
    verdict, reasons = audit_verdict(metrics)

    print(f"Verdict: {verdict}")
    for r in reasons:
        print(f"  · {r}")
    print()

    report = generate_audit_report(metrics, strategy_name="Sample XAU/USD strategy")
    print(report)


if __name__ == "__main__":
    main()
