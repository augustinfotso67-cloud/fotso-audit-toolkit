"""
Backtest report parsers.

Supports:
- CSV trade history (most reliable, recommended)
- MT5 Strategy Tester HTML export
- MT5 Strategy Tester Excel export (.xlsx)

All parsers return a normalized pandas DataFrame with columns:
- open_time : pd.Timestamp
- close_time : pd.Timestamp
- symbol : str
- direction : str ('buy' or 'sell')
- lots : float
- profit : float (in account currency, net of commission and swap if available)

Additional source-specific columns may be present.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fotso_audit.exceptions import ParserError


# ──────────────────────────────────────────────────────────────────────
# CSV — the recommended fallback
# ──────────────────────────────────────────────────────────────────────

def parse_csv_trades(filepath: str | Path) -> pd.DataFrame:
    """
    Parse a generic CSV of trades.

    Expected columns (case-insensitive, flexible):
      open_time, close_time, symbol, direction (buy/sell), lots, profit

    Returns
    -------
    pd.DataFrame
        Normalised trade-level DataFrame.
    """
    path = Path(filepath)
    if not path.exists():
        raise ParserError(f"File not found: {filepath}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ParserError(f"Failed to read CSV: {exc}") from exc

    df = _normalise_columns(df)
    df = _coerce_types(df)
    _validate(df)
    return df


# ──────────────────────────────────────────────────────────────────────
# MT5 HTML export
# ──────────────────────────────────────────────────────────────────────

def parse_mt5_htm(filepath: str | Path) -> pd.DataFrame:
    """
    Parse a MetaTrader 5 Strategy Tester HTML report.

    MT5 exports a complex HTML with multiple tables:
      - Settings (skipped)
      - Results summary (skipped — re-computed by metrics module)
      - Deals (used here)
      - Orders (skipped)

    Returns the deals table as a normalised DataFrame.
    """
    path = Path(filepath)
    if not path.exists():
        raise ParserError(f"File not found: {filepath}")

    try:
        # MT5 reports are usually cp1252 or utf-16; try the common ones.
        for enc in ("utf-16", "utf-8", "cp1252", "latin-1"):
            try:
                tables = pd.read_html(path, encoding=enc)
                break
            except (ValueError, UnicodeDecodeError):
                continue
        else:
            raise ParserError("Could not decode MT5 HTML file (tried utf-16, utf-8, cp1252).")
    except Exception as exc:
        raise ParserError(f"Failed to parse MT5 HTML: {exc}") from exc

    # Find the deals table — typically the largest table with a 'Time' or
    # 'Symbol' column among the headers.
    deals_table = None
    best_size = 0
    for t in tables:
        cols = [str(c).lower() for c in t.columns]
        if any("time" in c or "symbol" in c or "type" in c for c in cols) and len(t) > best_size:
            deals_table = t
            best_size = len(t)
    if deals_table is None:
        raise ParserError("No deals table found in MT5 HTML report.")

    df = _normalise_columns(deals_table)
    df = _coerce_types(df)
    _validate(df)
    return df


# ──────────────────────────────────────────────────────────────────────
# MT5 XLSX export
# ──────────────────────────────────────────────────────────────────────

def parse_mt5_xlsx(filepath: str | Path) -> pd.DataFrame:
    """
    Parse a MetaTrader 5 Strategy Tester Excel (.xlsx) report.

    Best-effort parser: MT5 .xlsx structure can vary by version/build.
    Searches for a sheet containing trade history and extracts it.
    """
    path = Path(filepath)
    if not path.exists():
        raise ParserError(f"File not found: {filepath}")

    try:
        xls = pd.ExcelFile(path, engine="openpyxl")
    except Exception as exc:
        raise ParserError(f"Failed to open Excel: {exc}") from exc

    # Try each sheet, find the one with the longest trade-like table.
    best_df = None
    best_size = 0
    for sheet in xls.sheet_names:
        try:
            df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
        except Exception:
            continue
        # Heuristic: look for sheets with deal-like columns.
        cols = [str(c).lower() for c in df.columns]
        if any("time" in c or "symbol" in c or "type" in c or "profit" in c for c in cols):
            if len(df) > best_size:
                best_df = df
                best_size = len(df)

    if best_df is None:
        raise ParserError("No trade table found in any sheet of the .xlsx file.")

    df = _normalise_columns(best_df)
    df = _coerce_types(df)
    _validate(df)
    return df


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

_COLUMN_ALIASES = {
    "open_time": ["open_time", "opentime", "open time", "time_open", "entry_time", "entry time", "time"],
    "close_time": ["close_time", "closetime", "close time", "time_close", "exit_time", "exit time"],
    "symbol": ["symbol", "instrument", "pair", "ticker", "asset"],
    "direction": ["direction", "type", "side", "order_type", "deal_type"],
    "lots": ["lots", "volume", "size", "quantity", "qty"],
    "profit": ["profit", "p&l", "pnl", "net_profit", "result"],
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to the canonical FOTSO schema where possible."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename_map = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            alias = alias.lower()
            if alias in df.columns and canonical not in rename_map.values():
                rename_map[alias] = canonical
                break
    return df.rename(columns=rename_map)


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce known columns to expected types where possible."""
    df = df.copy()
    for col in ("open_time", "close_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("lots", "profit"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "direction" in df.columns:
        df["direction"] = df["direction"].astype(str).str.lower().str.strip()
        df["direction"] = df["direction"].replace({
            "0": "buy", "1": "sell",
            "long": "buy", "short": "sell",
            "achat": "buy", "vente": "sell",
        })
    return df


def _validate(df: pd.DataFrame) -> None:
    """Basic sanity check — must have at least 'profit' column to be useful."""
    if "profit" not in df.columns:
        raise ParserError(
            "Parsed dataframe has no 'profit' column. "
            f"Got columns: {list(df.columns)}"
        )
    if df["profit"].isna().all():
        raise ParserError(
            "All values in the 'profit' column are NaN. "
            "Check the source file format."
        )
