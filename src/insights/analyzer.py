"""Pandas-based logic for anomaly detection and metric computation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _numeric_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    """Return validated numeric column names from *df*.

    Args:
        df: Source DataFrame.
        columns: Explicit list of columns to use, or ``None`` to auto-detect.

    Returns:
        List of numeric column names present in *df*.
    """
    if columns:
        return [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    return df.select_dtypes(include="number").columns.tolist()


def compute_metrics(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute descriptive KPI statistics for numeric columns.

    Args:
        df: Preprocessed DataFrame.
        columns: Columns to analyse. If ``None``, all numeric columns are used.

    Returns:
        Nested dict ``{column: {metric: value}}``.
    """
    cols = _numeric_columns(df, columns)
    result: dict[str, dict[str, float]] = {}
    for col in cols:
        series = df[col].dropna()
        result[col] = {
            "count": float(series.count()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "p25": float(series.quantile(0.25)),
            "p75": float(series.quantile(0.75)),
            "p95": float(series.quantile(0.95)),
        }
    return result


def detect_anomalies(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    z_threshold: float = 3.0,
) -> dict[str, list[dict]]:
    """Flag rows whose values deviate more than *z_threshold* standard deviations.

    Uses the modified Z-score method (based on the median and MAD) for
    robustness against existing outliers.

    Args:
        df: Preprocessed DataFrame.
        columns: Columns to check. If ``None``, all numeric columns are used.
        z_threshold: Z-score cutoff above which a value is considered anomalous.

    Returns:
        Dict ``{column: [{"index": ..., "value": ..., "z_score": ...}]}``.
    """
    cols = _numeric_columns(df, columns)
    anomalies: dict[str, list[dict]] = {}
    for col in cols:
        series = df[col].dropna()
        median = series.median()
        mad = (series - median).abs().median()
        if mad == 0:
            continue
        modified_z = 0.6745 * (series - median) / mad
        flagged = modified_z[modified_z.abs() > z_threshold]
        if not flagged.empty:
            anomalies[col] = [
                {"index": int(idx), "value": float(series[idx]), "z_score": float(modified_z[idx])}
                for idx in flagged.index
            ]
    return anomalies


def compute_time_series_metrics(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    freq: str = "D",
) -> pd.DataFrame:
    """Aggregate a numeric column over time at the requested frequency.

    Args:
        df: Preprocessed DataFrame with at least *date_col* and *value_col*.
        date_col: Name of the datetime column to group by.
        value_col: Numeric column to aggregate.
        freq: Pandas offset alias (e.g. ``"D"`` for daily, ``"W"`` for weekly).

    Returns:
        DataFrame with columns ``[date_col, "mean", "sum", "count"]``.
    """
    df = df[[date_col, value_col]].dropna()
    df[date_col] = pd.to_datetime(df[date_col])
    grouped = (
        df.groupby(pd.Grouper(key=date_col, freq=freq))[value_col]
        .agg(mean="mean", sum="sum", count="count")
        .reset_index()
    )
    return grouped
