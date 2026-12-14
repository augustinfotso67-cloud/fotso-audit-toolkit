"""
Red-flag detection — FOTSO Audit Methodology v1.0 (6 dimensions).

Each red flag belongs to one of the six dimensions of the methodology and is
either ``major`` (forces UNUSABLE) or ``minor`` (caps the verdict at
NEEDS REVISION).

Dimensions 1, 2, 5 and 6 are partly detectable from a trade history and are
checked automatically by :func:`detect_red_flags`. Dimensions 3 (technical
security) and 4 (transparency) need the auditor's eyes: record what you find
with :func:`manual_flag` and pass it to ``audit_verdict``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAJOR = "major"
MINOR = "minor"

DIMENSIONS = {
    1: "Statistique",
    2: "Comportement de trade",
    3: "Sécurité technique",
    4: "Transparence",
    5: "Durabilité long terme",
    6: "Claims marketing",
}

# Thresholds (FOTSO Audit Methodology v1.0)
PF_SUSPECT = 4.0
PF_FANTASY = 10.0
WIN_RATE_IMPOSSIBLE = 0.90
DRAWDOWN_IMPOSSIBLE = 0.01
MIN_SAMPLE_DAYS = 182  # ~6 months
MARTINGALE_LOT_RATIO = 1.5
MARTINGALE_MIN_SHARE = 0.30
MARTINGALE_MIN_EVENTS = 3
MAX_SIMULTANEOUS_POSITIONS = 5


@dataclass(frozen=True)
class RedFlag:
    dimension: int
    severity: str  # MAJOR or MINOR
    code: str
    message: str

    def __str__(self) -> str:
        return f"[D{self.dimension} {DIMENSIONS[self.dimension]} · {self.severity}] {self.message}"


# Checks the auditor records by hand (dimensions 3 and 4).
_MANUAL = {
    "dll_imports": (3, MAJOR, 'Requires "Allow DLL imports"'),
    "unknown_webrequest": (3, MAJOR, "WebRequest to unknown endpoints"),
    "opaque_binary": (3, MINOR, "Opaque .ex4/.ex5 with no source to inspect"),
    "unverifiable_track_record": (4, MAJOR, "Track record not externally verifiable (screenshots only)"),
    "real_vs_demo_unclear": (4, MINOR, "Real vs demo account not clearly stated"),
    "anonymous_developer": (4, MINOR, "Developer identity not verifiable"),
    "guru_language": (6, MINOR, 'Guru language ("secret", "guaranteed", "dominate")'),
    "pushes_to_private": (6, MINOR, "Pushes clients to private DM, away from public scrutiny"),
    "extreme_leverage": (6, MINOR, "Extreme leverage (e.g. 300:1) presented as normal"),
    "abusive_fees": (6, MINOR, "Performance fee > 20% or accrued on paper P&L"),
}


def manual_flag(code: str, note: str = "") -> RedFlag:
    """
    Build a red flag the auditor found by hand.

    Known codes: dll_imports, unknown_webrequest, opaque_binary,
    unverifiable_track_record, real_vs_demo_unclear, anonymous_developer,
    guru_language, pushes_to_private, extreme_leverage, abusive_fees.
    """
    if code not in _MANUAL:
        raise ValueError(f"Unknown manual flag {code!r}. Known: {sorted(_MANUAL)}")
    dim, sev, msg = _MANUAL[code]
    return RedFlag(dim, sev, code, f"{msg} — {note}" if note else msg)


def detect_red_flags(trades_df: pd.DataFrame, metrics: dict) -> list[RedFlag]:
    """Run every automatic check on a parsed trades DataFrame and its metrics."""
    flags: list[RedFlag] = []

    # ── Dimension 1 — statistics ────────────────────────────────────
    pf = metrics.get("profit_factor", 0.0)
    if pf > PF_FANTASY:
        flags.append(RedFlag(1, MAJOR, "pf_fantasy",
                             f"Profit factor {pf:.2f} > {PF_FANTASY:.0f}: not a credible live edge"))
    elif pf > PF_SUSPECT:
        flags.append(RedFlag(1, MINOR, "pf_suspect",
                             f"Profit factor {pf:.2f} > {PF_SUSPECT:.0f}: suspect, likely curve-fitted"))

    z = metrics.get("z_score_streaks", 0.0)
    if z < -1.96:
        flags.append(RedFlag(1, MINOR, "alternating_streaks",
                             f"Streak Z-score {z:.2f} < -1.96: abnormal win/loss alternation"))

    # ── Dimension 2 — trade behaviour ───────────────────────────────
    flag = _martingale_flag(trades_df)
    if flag:
        flags.append(flag)
    flag = _overexposure_flag(trades_df)
    if flag:
        flags.append(flag)

    # ── Dimension 5 — long-term durability ──────────────────────────
    days = _sample_days(trades_df)
    if days is not None and days < MIN_SAMPLE_DAYS:
        flags.append(RedFlag(5, MINOR, "short_sample",
                             f"Sample covers {days} days < 6 months: drawdown seen is not final"))
    if "symbol" in trades_df.columns:
        symbols = trades_df["symbol"].dropna().unique()
        if len(symbols) == 1:
            flags.append(RedFlag(5, MINOR, "single_instrument",
                                 f"100% on one instrument ({symbols[0]}): binary event exposure"))

    # ── Dimension 6 — marketing claims ──────────────────────────────
    wr = metrics.get("win_rate", 0.0)
    if wr > WIN_RATE_IMPOSSIBLE:
        flags.append(RedFlag(6, MINOR, "win_rate_too_high",
                             f"Win rate {wr:.1%} > 90%: usually hidden tail risk"))
    mdd = metrics.get("max_drawdown")
    if mdd is not None and mdd < DRAWDOWN_IMPOSSIBLE and metrics.get("trades_count", 0) >= 30:
        flags.append(RedFlag(6, MINOR, "drawdown_too_low",
                             f"Max drawdown {mdd:.2%} < 1%: statistically implausible"))

    return flags


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _ordered(trades_df: pd.DataFrame) -> pd.DataFrame:
    for col in ("open_time", "close_time"):
        if col in trades_df.columns and trades_df[col].notna().any():
            return trades_df.sort_values(col, kind="stable")
    return trades_df


def _martingale_flag(trades_df: pd.DataFrame) -> RedFlag | None:
    """Lots multiplied after a loss, repeatedly → martingale (major)."""
    if not {"lots", "profit"}.issubset(trades_df.columns):
        return None
    df = _ordered(trades_df)[["lots", "profit"]].dropna()
    if len(df) < 4:
        return None
    lots = df["lots"].to_numpy(dtype=float)
    profit = df["profit"].to_numpy(dtype=float)
    after_loss = profit[:-1] < 0
    n_after_loss = int(after_loss.sum())
    if n_after_loss == 0:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = lots[1:] / lots[:-1]
    increased = after_loss & (ratio >= MARTINGALE_LOT_RATIO)
    n_inc = int(increased.sum())
    if n_inc >= MARTINGALE_MIN_EVENTS and n_inc / n_after_loss >= MARTINGALE_MIN_SHARE:
        return RedFlag(2, MAJOR, "martingale",
                       f"Lot size x{MARTINGALE_LOT_RATIO}+ after {n_inc}/{n_after_loss} losses: martingale")
    return None


def _overexposure_flag(trades_df: pd.DataFrame) -> RedFlag | None:
    """Too many positions open at once → grid / over-exposure (minor)."""
    if not {"open_time", "close_time"}.issubset(trades_df.columns):
        return None
    df = trades_df[["open_time", "close_time"]].dropna()
    if df.empty:
        return None
    events = pd.concat([
        pd.DataFrame({"t": df["open_time"], "d": 1}),
        pd.DataFrame({"t": df["close_time"], "d": -1}),
    ]).sort_values(["t", "d"])  # closes before opens at the same instant
    peak = int(events["d"].cumsum().max())
    if peak > MAX_SIMULTANEOUS_POSITIONS:
        return RedFlag(2, MINOR, "overexposure",
                       f"Up to {peak} positions open at once (> {MAX_SIMULTANEOUS_POSITIONS}): grid / over-exposure")
    return None


def _sample_days(trades_df: pd.DataFrame) -> int | None:
    times = []
    for col in ("open_time", "close_time"):
        if col in trades_df.columns:
            times.append(trades_df[col].dropna())
    if not times:
        return None
    t = pd.concat(times)
    if t.empty:
        return None
    return int((t.max() - t.min()).days)
