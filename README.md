# fotso-audit-toolkit

> **Open quantitative audit toolkit for trading strategies.**
> Anti-overfit. Anti-guru. Data first.

Built and maintained by [FOTSO COMPANY](https://augustinfotso67-cloud.github.io/fotso-audit/).

`fotso-audit-toolkit` is a small, opinionated Python library that does one
thing well: it audits a trading strategy from its trade history or backtest
report, and returns a clear, defensible verdict.

It implements the methodology that powers the public FOTSO Watch case studies.

---

## Why this exists

Most retail trading EAs and copy-trading strategies are marketed with
flashy headline numbers (win rate, return) that fail the most basic
statistical sanity checks (Sharpe, drawdown, expectancy).

`fotso-audit-toolkit` provides:

- A canonical implementation of the metrics that actually matter
  (Sharpe, Sortino, Profit Factor, Max DD, Recovery, Calmar, expectancy,
  Z-score of streaks, Monte Carlo bootstrap).
- Parsers for the most common backtest report formats (CSV, MT5 HTML, MT5 XLSX).
- A deterministic verdict function (`DEPLOYABLE` / `NEEDS REVISION` / `UNUSABLE`)
  that you or your clients can defend.

No proprietary data feeds, no black-box scoring, no marketing.

---

## Installation

```bash
git clone https://github.com/augustinfotso67-cloud/fotso-audit-toolkit.git
cd fotso-audit-toolkit
pip install -e .
```

Or directly:
```bash
pip install git+https://github.com/augustinfotso67-cloud/fotso-audit-toolkit.git
```

Requires Python 3.10+ and: `pandas`, `numpy`, `openpyxl`, `beautifulsoup4`, `scipy`.

---

## Quick start

### 1. From a CSV trade history

```python
from fotso_audit import (
    parse_csv_trades,
    compute_all_metrics,
    generate_audit_report,
)

trades = parse_csv_trades("my_strategy_trades.csv")
metrics = compute_all_metrics(trades, starting_equity=10_000)
report = generate_audit_report(metrics, strategy_name="MyEA v3")
print(report)
```

### 2. From an MT5 HTML backtest report

```python
from fotso_audit import parse_mt5_htm, compute_all_metrics, generate_audit_report

trades = parse_mt5_htm("StrategyTester.htm")
metrics = compute_all_metrics(trades)
print(generate_audit_report(metrics, strategy_name="GoldEA"))
```

### 3. Using individual metrics

```python
from fotso_audit import sharpe_ratio, max_drawdown, monte_carlo_bootstrap

daily_returns = [0.005, -0.002, 0.011, ...]
print("Sharpe:", sharpe_ratio(daily_returns, periods_per_year=252))

equity_curve = [10000, 10050, 10025, 10140, ...]
print("Max DD:", max_drawdown(equity_curve))

mc = monte_carlo_bootstrap(daily_returns, n_simulations=1000)
print("Probability of loss:", mc["p_loss"])
```

---

## The FOTSO verdict tiers

| Verdict | Sharpe | Max Drawdown | Profit Factor |
|---------|--------|--------------|---------------|
| **DEPLOYABLE** | ≥ 0.70 | ≤ 10% | ≥ 1.10 |
| **NEEDS REVISION** | ≥ 0.50 | ≤ 20% | ≥ 1.00 |
| **UNUSABLE** | < 0.50 | > 20% | < 1.00 |

(Any single failure in the `DEPLOYABLE` row downgrades to the next tier.)

A strategy with fewer than **30 trades** is never `DEPLOYABLE`: the sample is
too small to tell edge from luck, so it is capped at `NEEDS REVISION`.

### Red flags — FOTSO Audit Methodology v1.0 (6 dimensions)

On top of the thresholds, `compute_all_metrics` runs automatic red-flag checks
and stores them in `metrics["red_flags"]`. One **major** flag forces
`UNUSABLE`; any **minor** flag caps the verdict at `NEEDS REVISION`.

| Dimension | Detected automatically | Recorded by the auditor (`manual_flag`) |
|---|---|---|
| 1 · Statistics | Profit factor > 4 (minor), > 10 (major); abnormal streak alternation | — |
| 2 · Trade behaviour | Martingale: lots ×1.5 after losses (major); > 5 positions open at once (minor) | — |
| 3 · Technical security | — | `dll_imports`, `unknown_webrequest` (major); `opaque_binary` |
| 4 · Transparency | — | `unverifiable_track_record` (major); `real_vs_demo_unclear`, `anonymous_developer` |
| 5 · Durability | Sample < 6 months; 100% on one instrument | — |
| 6 · Marketing claims | Win rate > 90%; max drawdown < 1% | `guru_language`, `pushes_to_private`, `extreme_leverage`, `abusive_fees` |

```python
from fotso_audit import manual_flag, generate_audit_report

report = generate_audit_report(
    metrics,
    strategy_name="Some EA",
    manual_flags=[manual_flag("dll_imports", "installer asks for it")],
)
```

### Sharpe on daily returns

When trades have a `close_time`, Sharpe, Sortino and Calmar are computed on
**daily returns over business days** (flat days included), so that
`periods_per_year=252` means what it says. Without close times the toolkit
falls back to per-trade returns, and the report says which basis it used.

### Live monitoring

```python
from fotso_audit import compare_live_to_backtest

res = compare_live_to_backtest(live_trades, backtest_trades, kill_switch_dd=0.05)
print(res["action"], res["alerts"])   # CONTINUE / WATCH / STOP
```

Alerts: live drawdown > 1.5× backtest drawdown (STOP), drawdown at 80% of the
kill-switch limit (STOP), expectancy below half the backtest's, win rate more
than 10 points below the backtest's.

These thresholds are intentionally conservative for retail deployment.
You are welcome to adjust them in your own usage by post-processing the
`metrics` dict before calling `audit_verdict`.

---

## Public API

| Function | Purpose |
|---|---|
| `parse_csv_trades(path)` | Load a CSV trade history → normalised DataFrame |
| `parse_mt5_htm(path)` | Load an MT5 Strategy Tester HTML report |
| `parse_mt5_xlsx(path)` | Load an MT5 Strategy Tester Excel export |
| `sharpe_ratio(returns, rfr, ppy)` | Annualised Sharpe |
| `sortino_ratio(returns, rfr, ppy)` | Annualised Sortino |
| `profit_factor(returns)` | Sum of gains / abs sum of losses |
| `max_drawdown(equity)` | Peak-to-trough fractional drawdown |
| `recovery_factor(equity)` | Total return / max drawdown |
| `calmar_ratio(returns, ppy)` | Annualised return / max drawdown |
| `win_rate(trades)` | Fraction of profitable trades |
| `expectancy(trades)` | Per-trade expected value |
| `z_score_streaks(trades)` | Wald-Wolfowitz runs test on win/loss signs |
| `monte_carlo_bootstrap(returns, n)` | Bootstrap distribution of final P&L |
| `compute_all_metrics(df)` | Compute the full FOTSO metric suite |
| `detect_red_flags(df, metrics)` | Automatic red flags (dimensions 1, 2, 5, 6) |
| `manual_flag(code, note)` | Red flag found by the auditor (dimensions 3, 4, 6) |
| `compare_live_to_backtest(live, bt)` | Live monitoring alerts + CONTINUE / WATCH / STOP |
| `audit_verdict(metrics, manual_flags)` | Deterministic verdict + reasons |
| `generate_audit_report(metrics)` | Markdown or plain-text report |

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

Run the end-to-end example:

```bash
python examples/audit_example.py
```

The bundled tests cover the metrics module against known-value fixtures.

---

## Roadmap

- v0.2: structured charts (equity curve, drawdown overlay) via matplotlib
- v0.3: walk-forward analysis utility (`walk_forward(returns, n_windows)`)
- v0.4: regime detection and per-regime metric breakdown
- v0.5: PDF export via WeasyPrint with the FOTSO palette

Pull requests welcome from anyone working on serious quant analysis.
Marketing fluff and "AI / quantum / neural" claims without code will be
politely declined.

---

## Citing

If you use this toolkit in published research or audit reports, please cite:

```
FOTSO COMPANY (2026). fotso-audit-toolkit (v0.1.0).
https://github.com/augustinfotso67-cloud/fotso-audit-toolkit
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Augustin Kuate Fotso** — Founder, FOTSO COMPANY
Douala, Cameroon
[augustinfotso67-cloud.github.io/fotso-audit](https://augustinfotso67-cloud.github.io/fotso-audit/)
