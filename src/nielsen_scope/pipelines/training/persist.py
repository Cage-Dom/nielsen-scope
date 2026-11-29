"""Persist walk-forward results to Postgres: the forecasts and model_metrics tables."""

import logging

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from nielsen_scope.db import current_run_id, db_url

logger = logging.getLogger(__name__)

DATA_VERSION = "nielsen_raw"
KIND_BACKTEST = "backtest"
KIND_FUTURE = "future"
WEEK = pd.Timedelta(days=7)
TABLE_KEYS = {
    "forecasts": ["isbn", "model_type", "run_id", "kind"],
    "model_metrics": ["isbn", "model_type", "run_id"],
}
# cross_validate metrics dict key -> model_metrics.metric (fold NULL)
AGGREGATE_METRICS = {
    "mae_mean": "mae",
    "mae_std": "mae_std",
    "rmse_mean": "rmse",
    "rmse_std": "rmse_std",
    "mape_mean": "mape",
    "mape_std": "mape_std",
    "relative_mae": "rel_mae",
    "mape_excluded_rows": "mape_excluded_rows",
}
# cross_validate fold_metrics column -> model_metrics.metric (one row per fold)
FOLD_METRICS = ["mae", "rmse", "mape", "rel_mae", "mape_excluded_rows"]


def build_forecast_rows(predictions: pd.DataFrame, params: dict, run_id: str) -> pd.DataFrame:
    """Backtest rows for the forecasts table, from cross_validate's predictions.

    Negative y_true is accepted on purpose (A-070): volume is modelled as recorded.
    """
    cv = params["cv"]
    expected = cv["n_splits"] * cv["test_horizon"]
    if len(predictions) != expected:
        raise ValueError(f"expected {expected} backtest rows, got {len(predictions)}")
    if predictions["end_date"].isna().any():
        raise ValueError("backtest rows need end_date: pass dates to cross_validate")
    if not predictions["end_date"].is_unique:
        raise ValueError("backtest end_date values are not unique")
    if not np.isfinite(predictions["y_pred"]).all():
        raise ValueError("y_pred has NaN or infinite values")
    if (predictions["y_true"] % 1 != 0).any():
        raise ValueError("y_true has non-integer values")

    return pd.DataFrame(
        {
            "isbn": str(params["isbn"]),
            "model_type": params["model_type"],
            "run_id": run_id,
            "kind": KIND_BACKTEST,
            "fold": predictions["fold"].astype("int16"),
            "end_date": pd.to_datetime(predictions["end_date"]).dt.date,
            "y_true": predictions["y_true"].astype("int64"),
            "y_pred": predictions["y_pred"].astype(float),
            "lo_95": predictions["lo_95"].astype(float),
            "hi_95": predictions["hi_95"].astype(float),
            "data_version": DATA_VERSION,
        }
    )


def build_metric_rows(
    metrics: dict, fold_metrics: pd.DataFrame, params: dict, run_id: str
) -> pd.DataFrame:
    """Long-format rows for the model_metrics table: one per fold and metric, plus
    the aggregates (fold NULL). fell_back is the fold's flag on fold rows and
    'any fold fell back' on aggregate rows; NULL when the model cannot fall back."""
    keys = {
        "isbn": str(params["isbn"]),
        "model_type": params["model_type"],
        "run_id": run_id,
        "data_version": DATA_VERSION,
    }
    rows = []
    for fold_row in fold_metrics.itertuples(index=False):
        for metric in FOLD_METRICS:
            rows.append(
                keys
                | {
                    "metric": metric,
                    "fold": int(fold_row.fold),
                    "value": float(getattr(fold_row, metric)),
                    "fell_back": fold_row.fell_back,
                }
            )
    flags = fold_metrics["fell_back"]
    any_fell_back = pd.NA if flags.isna().all() else bool(flags.fillna(False).any())
    aggregates = {name: metrics[key] for key, name in AGGREGATE_METRICS.items()}
    if params.get("min_lag") is None:
        aggregates["one_step_mae"] = metrics["mae_mean"]
    for metric, value in aggregates.items():
        rows.append(
            keys
            | {
                "metric": metric,
                "fold": pd.NA,
                "value": float(value),
                "fell_back": any_fell_back,
            }
        )
    out = pd.DataFrame(rows)
    out["fold"] = out["fold"].astype("Int16")
    out["fell_back"] = out["fell_back"].astype("boolean")
    return out


def ensure_book_exists(conn: Connection, isbn: str) -> None:
    """Raise unless isbn is in books.

    forecasts and model_metrics have no foreign key to books (a full ingestion
    truncates books with CASCADE, which would empty them), so this is the check.
    """
    found = conn.execute(text("SELECT 1 FROM books WHERE isbn = :isbn"), {"isbn": isbn}).first()
    if found is None:
        raise ValueError(f"ISBN {isbn} is not in the books table: nothing was written")


def replace_rows(conn: Connection, table: str, rows: pd.DataFrame) -> None:
    """Delete the rows matching this batch's TABLE_KEYS from table, then insert rows.

    forecasts is also keyed by kind, so the backtest and the future rows of one run
    are replaced independently.
    """
    key_cols = TABLE_KEYS[table]
    key = {col: rows[col].iloc[0] for col in key_cols}
    for col in key_cols:
        if rows[col].nunique() != 1:
            raise ValueError(f"rows for {table} span more than one {col}")
    where = " AND ".join(f"{col} = :{col}" for col in key_cols)
    conn.execute(text(f"DELETE FROM {table} WHERE {where}"), key)
    rows.to_sql(table, conn, if_exists="append", index=False, method="multi")


def write_results(
    predictions: pd.DataFrame,
    metrics: dict,
    fold_metrics: pd.DataFrame,
    params: dict,
) -> str:
    """Kedro node: write the active MLflow run's backtest forecasts and metrics in one
    transaction, so a failed metrics insert leaves no orphan forecast rows."""
    run_id = current_run_id()
    forecast_rows = build_forecast_rows(predictions, params, run_id)
    metric_rows = build_metric_rows(metrics, fold_metrics, params, run_id)
    isbn = forecast_rows["isbn"].iloc[0]
    engine = create_engine(db_url())
    try:
        with engine.begin() as conn:
            ensure_book_exists(conn, isbn)
            replace_rows(conn, "forecasts", forecast_rows)
            replace_rows(conn, "model_metrics", metric_rows)
    finally:
        engine.dispose()
    logger.info(
        "write_results: %d forecast rows, %d metric rows for %s/%s",
        len(forecast_rows), len(metric_rows), isbn, params["model_type"],
    )
    return "results_written"


def check_future_end_dates(
    end_dates: pd.Series, last_train_end_date: pd.Timestamp, horizon: int
) -> None:
    """Raise unless end_dates are `horizon` consecutive weeks whose first is exactly
    7 days after last_train_end_date.

    WEEK is this module's own constant, not nodes.FUTURE_STEP, so a wrong step in the
    forecaster fails here instead of being checked against itself. A raise, not an
    assert, so `python -O` cannot strip it.
    """
    dates = pd.Series(pd.to_datetime(end_dates)).reset_index(drop=True)
    if len(dates) != horizon:
        raise ValueError(f"expected {horizon} future rows, got {len(dates)}")
    last_train = pd.Timestamp(last_train_end_date)
    expected_first = last_train + WEEK
    if dates.iloc[0] != expected_first:
        raise ValueError(
            f"first future end_date {dates.iloc[0].date()} is not the last training "
            f"end_date {last_train.date()} + 7 days ({expected_first.date()})"
        )
    if not (dates.diff().iloc[1:] == WEEK).all():
        raise ValueError("future end_date values are not consecutive weeks")


def build_future_rows(
    future: pd.DataFrame,
    last_train_end_date: pd.Timestamp,
    params: dict,
    run_id: str,
) -> pd.DataFrame:
    """Future rows for the forecasts table from refit_and_register's frame
    (end_date, y_pred, lo_95, hi_95): kind 'future', fold and y_true NULL."""
    future = future.reset_index(drop=True)
    check_future_end_dates(
        future["end_date"], last_train_end_date, params["cv"]["test_horizon"]
    )
    if not np.isfinite(future["y_pred"]).all():
        raise ValueError("y_pred has NaN or infinite values")
    n_rows = len(future)
    return pd.DataFrame(
        {
            "isbn": str(params["isbn"]),
            "model_type": params["model_type"],
            "run_id": run_id,
            "kind": KIND_FUTURE,
            "fold": pd.array([pd.NA] * n_rows, dtype="Int16"),
            "end_date": pd.to_datetime(future["end_date"]).dt.date,
            "y_true": pd.array([pd.NA] * n_rows, dtype="Int64"),
            "y_pred": future["y_pred"].astype(float),
            "lo_95": future["lo_95"].astype(float),
            "hi_95": future["hi_95"].astype(float),
            "data_version": DATA_VERSION,
        }
    )


def write_future_forecasts(future: pd.DataFrame, dates: pd.Series, params: dict) -> str:
    """Kedro node: write one series' future rows under the active MLflow run.

    The dates are checked first (check_future_end_dates): unless the first future
    end_date is the last training end_date + 7 days, nothing is written.
    """
    run_id = current_run_id()
    rows = build_future_rows(future, dates.max(), params, run_id)
    isbn = rows["isbn"].iloc[0]
    engine = create_engine(db_url())
    try:
        with engine.begin() as conn:
            ensure_book_exists(conn, isbn)
            replace_rows(conn, "forecasts", rows)
    finally:
        engine.dispose()
    logger.info(
        "write_future_forecasts: %d future rows for %s/%s, %s to %s",
        len(rows), isbn, params["model_type"],
        rows["end_date"].min(), rows["end_date"].max(),
    )
    return "future_written"
