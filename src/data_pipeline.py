"""Data ingestion, cleaning, calendar alignment, CIP, and EMP Index pipeline.

Builds two processed datasets from the 13 raw CSV files in ``data/raw/``:
1. ``data/processed/daily_fx_treasury.parquet`` (and ``.csv``)
2. ``data/processed/monthly_emp_macro.parquet`` (and ``.csv``)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INVESTING_FILES: Dict[str, str] = {
    "usdidr": "Data Historis USD_IDR (7).csv",
    "dxy": "Data Historis US Dollar Index.csv",
    "vix": "Data Historis CBOE Volatility Index.csv",
    "brent": "Data Historis Minyak Brent Berjangka.csv",
    "gold": "Data Historis Emas Berjangka.csv",
    "coal": "Data Historis Newcastle Coal Futures.csv",
    "ihsg": "Data Historis Jakarta Stock Exchange Composite.csv",
}

FRED_FILES: Dict[str, tuple[str, str]] = {
    "ust_3m": ("DGS3MO.csv", "DGS3MO"),
    "ust_2y": ("DGS2.csv", "DGS2"),
    "ust_10y": ("DGS10 (1).csv", "DGS10"),
}

CIP_TENORS_DAYS: Dict[str, int] = {
    "1m": 30,
    "3m": 90,
    "6m": 180,
    "12m": 360,
}


def _detect_delimiter(filepath: Path) -> str:
    """Detect tab vs comma delimiter from the first line of a UTF-8/BOM CSV."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        sample = f.readline()
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        return dialect.delimiter
    except csv.Error:
        return "\t" if "\t" in sample else ","


def _parse_id_number(series: pd.Series) -> pd.Series:
    """Convert Indonesian-formatted numbers (e.g. '18.433,3') to float."""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_investing_series(filepath: Path, col_name: str) -> pd.Series:
    """Load an Investing.com Indonesian-format CSV and return a named daily Series."""
    sep = _detect_delimiter(filepath)
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

    dates = pd.to_datetime(df["Tanggal"].astype(str).str.strip(), format="%d/%m/%Y")
    values = _parse_id_number(df["Terakhir"])

    s = pd.Series(values.values, index=dates, name=col_name, dtype="float64")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def load_fred_series(filepath: Path, raw_col: str, col_name: str) -> pd.Series:
    """Load a FRED CSV (YYYY-MM-DD, '.' -> NaN) and return a named daily Series."""
    sep = _detect_delimiter(filepath)
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

    dates = pd.to_datetime(df["observation_date"].astype(str).str.strip(), format="%Y-%m-%d")
    values = pd.to_numeric(df[raw_col], errors="coerce")

    s = pd.Series(values.values, index=dates, name=col_name, dtype="float64")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def load_nyfed_rates(filepath: Path) -> pd.DataFrame:
    """Load NY Fed Reference Rates CSV and pivot EFFR and SOFR columns."""
    sep = _detect_delimiter(filepath)
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

    df = df[df["Rate Type"].isin(["EFFR", "SOFR"])].copy()
    df["Effective Date"] = pd.to_datetime(
        df["Effective Date"].astype(str).str.strip(), format="%m/%d/%Y"
    )
    df["Rate (%)"] = pd.to_numeric(df["Rate (%)"], errors="coerce")
    df = df.dropna(subset=["Effective Date", "Rate Type"])
    df = df.drop_duplicates(subset=["Effective Date", "Rate Type"], keep="last")

    pivoted = df.pivot(index="Effective Date", columns="Rate Type", values="Rate (%)")
    pivoted = pivoted.rename(columns={"EFFR": "effr", "SOFR": "sofr"})
    for col in ("effr", "sofr"):
        if col not in pivoted.columns:
            pivoted[col] = np.nan
    return pivoted[["effr", "sofr"]].sort_index()


def load_indonia(filepath: Path) -> pd.Series:
    """Load Bank Indonesia IndONIA CSV and return a named daily Series."""
    sep = _detect_delimiter(filepath)
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

    dates = pd.to_datetime(
        df["Publication Date"].astype(str).str.strip(), format="%d-%b-%y"
    )
    values = pd.to_numeric(df["INDONIA(%)"], errors="coerce")

    s = pd.Series(values.values, index=dates, name="indonia", dtype="float64")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def load_fx_reserves(filepath: Path) -> pd.Series:
    """Load Bank Indonesia Cadangan Devisa CSV as a month-end Series."""
    sep = _detect_delimiter(filepath)
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

    dates = pd.to_datetime(df["TANGGAL"].astype(str).str.strip(), format="%d %B %Y")
    # Preserve decimal point (e.g., 114.250); do not strip dots.
    values = pd.to_numeric(df["CADANGAN DEVISA"], errors="coerce")

    s = pd.Series(values.values, index=dates, name="fx_reserves", dtype="float64")
    s = s.sort_index()
    # Align publication dates (last business day of month) to calendar month-end (ME).
    s.index = s.index.to_period("M").to_timestamp("M")
    s = s[~s.index.duplicated(keep="last")]
    return s


def build_daily_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Ingest all daily sources, align to business-day calendar, and compute features."""
    series_list = []

    for col_name, filename in INVESTING_FILES.items():
        series_list.append(load_investing_series(raw_dir / filename, col_name))

    for col_name, (filename, raw_col) in FRED_FILES.items():
        series_list.append(load_fred_series(raw_dir / filename, raw_col, col_name))

    nyfed_df = load_nyfed_rates(raw_dir / "Effective Federal Funds Rate.csv")
    indonia_s = load_indonia(raw_dir / "INDONIA.csv")

    combined = pd.concat([*series_list, nyfed_df, indonia_s], axis=1).sort_index()

    # Align onto a continuous business-day ('B') calendar and ffill up to 5 days
    # to bridge US vs Indonesia market holidays.
    bday_index = pd.date_range(start=combined.index.min(), end=combined.index.max(), freq="B")
    daily = combined.reindex(bday_index).ffill(limit=5)
    daily.index.name = "date"

    # Daily log returns
    for asset in ("usdidr", "dxy", "brent", "ihsg", "gold", "coal"):
        daily[f"ret_{asset}"] = np.log(daily[asset] / daily[asset].shift(1))

    # 21-day annualized realized volatility
    daily["vol21_usdidr"] = daily["ret_usdidr"].rolling(window=21).std() * np.sqrt(252)
    daily["vol21_dxy"] = daily["ret_dxy"].rolling(window=21).std() * np.sqrt(252)

    # Interest rate differentials (in percentage points)
    daily["spread_idr_effr"] = daily["indonia"] - daily["effr"]
    daily["spread_idr_sofr"] = daily["indonia"] - daily["sofr"]
    daily["ust_slope_10y2y"] = daily["ust_10y"] - daily["ust_2y"]

    # Theoretical FX Forward & Swap Points via Covered Interest Parity (CIP):
    # F = S * (1 + i_IDR * t/360) / (1 + i_USD * t/360), Swap Points = F - S
    # Using EFFR as i_USD for full 2015-2026 coverage alongside IndONIA as i_IDR.
    i_idr = daily["indonia"] / 100.0
    i_usd = daily["effr"] / 100.0
    spot = daily["usdidr"]

    for tenor_label, days in CIP_TENORS_DAYS.items():
        fwd = spot * (1.0 + i_idr * (days / 360.0)) / (1.0 + i_usd * (days / 360.0))
        daily[f"fwd_{tenor_label}"] = fwd
        daily[f"swap_pts_{tenor_label}"] = fwd - spot

    return daily


def build_monthly_emp_dataset(
    daily: pd.DataFrame, fx_reserves: pd.Series
) -> pd.DataFrame:
    """Resample daily dataset to month-end, merge FX reserves, and compute EMP Index."""
    level_cols = [
        "usdidr",
        "dxy",
        "vix",
        "brent",
        "gold",
        "coal",
        "ihsg",
        "ust_3m",
        "ust_2y",
        "ust_10y",
        "effr",
        "sofr",
        "indonia",
        "spread_idr_effr",
        "spread_idr_sofr",
        "ust_slope_10y2y",
        "vol21_usdidr",
        "vol21_dxy",
        "fwd_1m",
        "fwd_3m",
        "fwd_6m",
        "fwd_12m",
        "swap_pts_1m",
        "swap_pts_3m",
        "swap_pts_6m",
        "swap_pts_12m",
    ]
    monthly = daily[level_cols].resample("ME").last()
    monthly = monthly.join(fx_reserves, how="outer")
    monthly.index.name = "date"

    # EMP Index components (Eichengreen, Rose & Wyplosz):
    # EMP_t = d_e / sigma_e - d_Res / sigma_Res + d_(i - i*) / sigma_(i - i*)
    monthly["d_fx_log"] = np.log(monthly["usdidr"] / monthly["usdidr"].shift(1))
    monthly["d_res_log"] = np.log(
        monthly["fx_reserves"] / monthly["fx_reserves"].shift(1)
    )
    monthly["d_spread"] = monthly["spread_idr_effr"].diff()

    # Standardize using sample std over valid observations
    sigma_fx = monthly["d_fx_log"].std(ddof=1)
    sigma_res = monthly["d_res_log"].std(ddof=1)
    sigma_spread = monthly["d_spread"].std(ddof=1)

    monthly["emp_fx_comp"] = monthly["d_fx_log"] / sigma_fx
    monthly["emp_res_comp"] = -monthly["d_res_log"] / sigma_res
    monthly["emp_rate_comp"] = monthly["d_spread"] / sigma_spread

    monthly["emp_index"] = (
        monthly["emp_fx_comp"] + monthly["emp_res_comp"] + monthly["emp_rate_comp"]
    )

    # BI Intervention Regime indicator:
    # Triggered when EMP_t > 1.0 OR reserves drop sharply (z < -1.0) while spot FX is relatively stable (|z| < 0.5)
    high_emp = monthly["emp_index"] > 1.0
    reserve_defense = (monthly["d_res_log"] / sigma_res < -1.0) & (
        monthly["emp_fx_comp"].abs() < 0.5
    )
    monthly["bi_intervention_regime"] = (high_emp | reserve_defense).fillna(False)

    monthly["regime_label"] = np.select(
        [
            high_emp.fillna(False),
            reserve_defense.fillna(False),
        ],
        [
            "High Pressure / BI Intervention",
            "Reserve Defense (FX Stabilized)",
        ],
        default="Normal",
    )
    monthly.loc[monthly["emp_index"].isna(), "regime_label"] = "Insufficient Data"

    return monthly


def run_pipeline(
    raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full Step 1 data pipeline and persist Parquet + CSV outputs."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    daily = build_daily_dataset(raw_dir)
    fx_reserves = load_fx_reserves(raw_dir / "CadanganDevisa.csv")
    monthly = build_monthly_emp_dataset(daily, fx_reserves)

    daily.to_parquet(processed_dir / "daily_fx_treasury.parquet")
    daily.to_csv(processed_dir / "daily_fx_treasury.csv")

    monthly.to_parquet(processed_dir / "monthly_emp_macro.parquet")
    monthly.to_csv(processed_dir / "monthly_emp_macro.csv")

    return daily, monthly


def _print_summary(daily: pd.DataFrame, monthly: pd.DataFrame) -> None:
    """Print row counts, date ranges, and summary statistics for verification."""
    print("=== DAILY FX TREASURY DATASET ===")
    print(f"Shape: {daily.shape[0]} rows x {daily.shape[1]} columns")
    print(f"Date range: {daily.index.min().date()} to {daily.index.max().date()}")
    print("Non-null counts (key columns):")
    key_daily = [
        "usdidr",
        "dxy",
        "vix",
        "brent",
        "gold",
        "coal",
        "ihsg",
        "ust_3m",
        "ust_2y",
        "ust_10y",
        "effr",
        "sofr",
        "indonia",
        "spread_idr_effr",
        "fwd_3m",
        "swap_pts_3m",
    ]
    print(daily[key_daily].notna().sum().to_string())
    print("\nSummary statistics (selected daily columns):")
    print(
        daily[["usdidr", "dxy", "vix", "indonia", "effr", "spread_idr_effr", "swap_pts_3m"]]
        .describe()
        .round(4)
        .to_string()
    )

    print("\n=== MONTHLY EMP MACRO DATASET ===")
    print(f"Shape: {monthly.shape[0]} rows x {monthly.shape[1]} columns")
    print(f"Date range: {monthly.index.min().date()} to {monthly.index.max().date()}")
    valid_emp = monthly["emp_index"].dropna()
    print(
        f"Valid EMP observations: {len(valid_emp)} "
        f"({valid_emp.index.min().date()} to {valid_emp.index.max().date()})"
    )
    print("\nBI Intervention Regime breakdown:")
    print(monthly["regime_label"].value_counts().to_string())
    print("\nSummary statistics (selected monthly columns):")
    print(
        monthly[["usdidr", "fx_reserves", "spread_idr_effr", "emp_index"]]
        .describe()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    daily_df, monthly_df = run_pipeline()
    _print_summary(daily_df, monthly_df)
