import logging
import re

import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow.models.model import ModelInfo
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

from .models import (
    INTERVAL_LEVEL,
    NAIVE_LAG_COLUMN,
    FittedStatsForecast,
    get_interval_predictor,
    get_model,
)
from .persist import check_future_end_dates
from .pyfunc import log_statsforecast_model

logger = logging.getLogger(__name__)


LAG_COLUMN = re.compile(r".+_lag_(\d+)$")


def apply_feature_policy(X: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Drop columns that are excluded by config or unavailable at forecast time.

    min_lag=None keeps every column (one-step-ahead).
    min_lag=L keeps *_lag_N only when N >= L, drops every *_roll_* column (their
    windows include lag 1) and keeps calendar/static columns. L below
    cv.test_horizon raises, because the lags would read actuals inside the test
    window.
    """
    min_lag = params.get("min_lag")
    exclude = list(params.get("exclude_features") or [])

    missing = [c for c in exclude if c not in X.columns]
    if missing:
        raise ValueError(f"exclude_features not in feature bank: {missing}")

    drop = set(exclude)
    if min_lag is not None:
        test_horizon = params["cv"]["test_horizon"]
        if min_lag < test_horizon:
            raise ValueError(
                f"min_lag={min_lag} < cv.test_horizon={test_horizon}: lag "
                "features would read actuals inside the test window"
            )
        for col in X.columns:
            match = LAG_COLUMN.match(col)
            if "_roll_" in col or (match and int(match.group(1)) < min_lag):
                drop.add(col)
    return X.drop(columns=sorted(drop))


def select_book_features(
    features: pd.DataFrame, params: dict
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Filter Feature Bank to one ISBN ref for the modelling window,
    returning features (X), target (y) and the week-ending dates. String
    datatypes are dropped; params min_lag / exclude_features then apply the
    feature policy (see apply_feature_policy).
    """
    isbn = str(params['isbn'])
    start = pd.Timestamp(params["model_start_date"])

    #create feature slice for isbn
    df = features[features['isbn'] == isbn].copy()
    df['end_date'] = pd.to_datetime(df["end_date"])
    df = df[df['end_date'] >= start]
    df = df.sort_values('end_date').reset_index(drop=True)

    #create the splits and check against required minimum
    n_splits = params["cv"]["n_splits"]
    test_horizon = params["cv"]["test_horizon"]
    min_rows = n_splits * test_horizon + 1
    if len(df) < min_rows:
        raise ValueError(
            f"ISBN {isbn}: {len(df)} in-window rows < required {min_rows} "
            f"(n_splits={n_splits} * test_horizon={test_horizon} + 1)"
        )

    #assign features and target
    y = df['volume']
    X = df.select_dtypes(include="number").drop(columns=["volume"])
    X = apply_feature_policy(X, params)
    logger.info("select_book_features: ISBN=%s rows=%d features=%d", isbn, len(X), X.shape[1])

    return X, y, df['end_date']


def _score_fold(actual: np.ndarray, pred: np.ndarray) -> dict:
    """MAE, RMSE, MAPE (non-zero actuals only) and the zero-actual row count of a fold."""
    nz = actual != 0
    mape = float("nan")
    if nz.any():
        mape = float(mean_absolute_percentage_error(actual[nz], pred[nz]))
    return {
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "mape": mape,
        "mape_excluded_rows": int((~nz).sum()),
    }


def _log_fold(row: dict, prefix: str) -> None:
    """Log one fold's metrics to the active MLflow run and the module logger.

    prefix is "<isbn>.<model_type>." so that books and models sharing one MLflow
    run keep separate metric keys.
    """
    fold = row["fold"]
    mlflow.log_metric(f"{prefix}fold_mae", row["mae"], step=fold)
    mlflow.log_metric(f"{prefix}fold_rmse", row["rmse"], step=fold)
    mlflow.log_metric(f"{prefix}fold_mape_excluded_rows", row["mape_excluded_rows"], step=fold)
    if np.isfinite(row["mape"]):
        mlflow.log_metric(f"{prefix}fold_mape", row["mape"], step=fold)
    if np.isfinite(row["rel_mae"]):
        mlflow.log_metric(f"{prefix}fold_relative_mae", row["rel_mae"], step=fold)


def cross_validate(  # noqa: PLR0915 — walk-forward CV reads clearer as one block than split helpers
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    dates: pd.Series | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    TimeSeriesSplit cross validation, model chosen by params['model_type'] via
    models.get_model. Logs per-fold and aggregate MAE/RMSE/MAPE to the active
    MLflow run. MAE is primary; MAPE is computed over non-zero actuals only and
    mape_excluded_rows counts the zero-actual rows left out. relative_mae is
    mae_mean divided by the seasonal-naive mae (volume_lag_52 over the same folds);
    NaN when that column is not in X, has NaN in a test window, or the naive error is 0.
    Returns (metrics, predictions, fold_metrics). predictions has one row per test
    week (fold, end_date, y_true, y_pred, lo_95, hi_95); end_date is NaT when dates is
    None and lo_95/hi_95 are NaN for models without an interval function.
    fold_metrics has one row per fold (fold, mae, rmse, mape, mape_excluded_rows,
    naive_mae, rel_mae, fell_back); fell_back is <NA> for models that cannot fall back.
    When params['min_lag'] is None the figure is one-step-ahead (A-055) and
    mae_mean is also logged as one_step_mae.
    """
    cv = params['cv']
    model_type = params['model_type']
    prefix = f"{params['isbn']}.{model_type}."
    model_params = params['model_params'].get(model_type, {})
    fit, predict = get_model(model_type)
    interval_predict = get_interval_predictor(model_type)
    splitter = TimeSeriesSplit(n_splits=cv["n_splits"], test_size=cv["test_horizon"])
    has_naive_ref = NAIVE_LAG_COLUMN in X.columns

    #perform k fold CV
    fold_rows, fold_preds = [], []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X)):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        model = fit(X_tr, y_tr, model_params)
        pred = predict(model, X_te)
        if interval_predict is None:
            lower = upper = np.full(len(pred), np.nan)
        else:
            lower, upper = interval_predict(model, X_te)

        #score the fold against the actuals and the seasonal naive
        actual = y_te.to_numpy()
        naive_mae = float("nan")
        if has_naive_ref:
            naive_pred = X_te[NAIVE_LAG_COLUMN].to_numpy(dtype=float)
            if np.isnan(naive_pred).any():
                logger.warning(
                    "fold %d: %s has NaN in the test window; naive_mae undefined",
                    fold, NAIVE_LAG_COLUMN
                )
            else:
                naive_mae = float(mean_absolute_error(actual, naive_pred))
        scores = _score_fold(actual, pred)
        row = {"fold": fold} | scores | {
            "naive_mae": naive_mae,
            "rel_mae": scores["mae"] / naive_mae if naive_mae > 0 else float("nan"),
            "fell_back": getattr(model, "fell_back", None),
        }
        fold_rows.append(row)
        fold_preds.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "end_date": dates.iloc[test_idx].to_numpy() if dates is not None else pd.NaT,
                    "y_true": actual,
                    "y_pred": pred,
                    "lo_95": lower,
                    "hi_95": upper,
                }
            )
        )
        _log_fold(row, prefix)

    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics["fell_back"] = fold_metrics["fell_back"].astype("boolean")
    fold_mae = fold_metrics["mae"].to_numpy()
    fold_rmse = fold_metrics["rmse"].to_numpy()
    fold_mape = fold_metrics["mape"].to_numpy()
    fold_naive_mae = fold_metrics["naive_mae"].to_numpy()

    mae_mean = float(np.mean(fold_mae))
    relative_mae = float("nan")
    if not has_naive_ref:
        logger.warning("relative_mae undefined: %s is not in the features", NAIVE_LAG_COLUMN)
    elif np.isnan(fold_naive_mae).any():
        logger.warning("relative_mae undefined: %s has NaN in a test window", NAIVE_LAG_COLUMN)
    elif np.mean(fold_naive_mae) > 0:
        relative_mae = mae_mean / float(np.mean(fold_naive_mae))
    else:
        logger.warning("relative_mae undefined: naive MAE is 0 over all folds")

    metrics = {
        "mae_mean": mae_mean,
        "mae_std": float(np.std(fold_mae)),
        "rmse_mean": float(np.mean(fold_rmse)),
        "rmse_std": float(np.std(fold_rmse)),
        "mape_mean": float(np.nanmean(fold_mape)),
        "mape_std": float(np.nanstd(fold_mape)),
        "relative_mae": relative_mae,
        "mape_excluded_rows": int(fold_metrics["mape_excluded_rows"].sum()),
        "n_folds": splitter.n_splits,
    }
    mlflow.log_metrics({f"{prefix}{k}": v for k, v in metrics.items() if np.isfinite(v)})
    if params.get("min_lag") is None:
        mlflow.log_metric(f"{prefix}one_step_mae", metrics["mae_mean"])
    logger.info("walk_forward aggregate: %s", metrics)

    return metrics, pd.concat(fold_preds, ignore_index=True), fold_metrics


def objective(trial, params: dict, X: pd.DataFrame, y: pd.Series, model_type: str) -> float:
    """Optuna objective: sample xgboost hyperparams, score via cross_validate's
    walk-forward MAE."""
    if model_type != 'xgboost':
        raise NotImplementedError(f"Hyperparam tuning for {model_type} not implemented")

    #assign param limits for xgboost models
    tuning_cfg = params['hyperparam_tuning'][model_type]
    trial_params = dict(params)
    trial_params['model_type'] = model_type

    #set the model params for the trial
    trial_params['model_params'] = {
        model_type: {
            **params['model_params'].get(model_type, {}),
            "n_estimators": trial.suggest_int(
                "n_estimators",
                tuning_cfg['n_estimators']['lower'],
                tuning_cfg['n_estimators']['upper'],
                log=True,
            ),
            "max_depth": trial.suggest_int(
                "max_depth",
                tuning_cfg['max_depth']['lower'],
                tuning_cfg['max_depth']['upper'],
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                tuning_cfg['learning_rate']['lower'],
                tuning_cfg['learning_rate']['upper'],
                log=True,
            ),
        }
    }

    metrics, _, _ = cross_validate(X, y, trial_params)
    return metrics["mae_mean"]

def optuna_hyperparam_tune_xgb(X: pd.DataFrame, y: pd.Series, params: dict) -> dict:
    """Optuna search over the XGBoost grid in params['hyperparam_tuning'], scored by
    cross_validate's walk-forward mae_mean. Returns the best trial's params, shaped for
    params['model_params']['xgboost']. Expects a merged dict: the 'training' block
    plus the top-level 'hyperparam_tuning' block."""
    tuning_cfg = params["hyperparam_tuning"]["optuna"]
    seed = params["model_params"]["xgboost"].get("random_state", 42)
    study = optuna.create_study(
        direction=tuning_cfg["direction"],
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(
        lambda trial: objective(trial, params, X, y, "xgboost"),
        n_trials=tuning_cfg["n_trials"],
    )
    logger.info("optuna best_value=%.3f best_params=%s", study.best_value, study.best_params)

    return study.best_params


FUTURE_STEP = pd.Timedelta(weeks=1)
# Calendar parts exactly as sql/features.sql:28-31 computes them
CALENDAR_FEATURES = {
    "week_of_year": lambda d: (d.dayofyear - 1) // 7 + 1,
    "month": lambda d: d.month,
    "quarter": lambda d: d.quarter,
    "year": lambda d: d.year,
}
# Static book metadata: the last training row's value carries forward
STATIC_FEATURES = {"rrp"}
# Model types that are refit and registered. Naive has no fit: never registered
REGISTERED_MODEL_TYPES = ("xgboost", "catboost", "autoarima", "crostonsba")


def future_end_dates(dates: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """The `horizon` week-ending dates after the last training week, FUTURE_STEP apart."""
    last = pd.Timestamp(dates.iloc[-1])
    return pd.DatetimeIndex(
        [last + FUTURE_STEP * step for step in range(1, horizon + 1)]
    )


def build_future_features(
    X: pd.DataFrame, y: pd.Series, end_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Feature rows for the weeks in end_dates, with X's columns, order and dtypes.

    *_lag_N reads y N weeks back, which is known history only while N >= the horizon
    (the min_lag rule); calendar columns come from the date; static columns repeat
    the last training row. Any other column raises: it has no known future value.
    """
    horizon = len(end_dates)
    history = y.to_numpy(dtype=float)
    columns = {}
    for col in X.columns:
        match = LAG_COLUMN.match(col)
        if match:
            lag = int(match.group(1))
            if lag < horizon or lag > len(history):
                raise ValueError(
                    f"{col}: lag {lag} cannot fill a {horizon}-week horizon from "
                    f"{len(history)} weeks of history"
                )
            start = len(history) - lag
            columns[col] = history[start : start + horizon]
        elif col in CALENDAR_FEATURES:
            columns[col] = np.asarray(CALENDAR_FEATURES[col](end_dates))
        elif col in STATIC_FEATURES:
            columns[col] = np.full(horizon, X[col].iloc[-1])
        else:
            raise ValueError(f"no rule to build future values of feature {col!r}")
    return pd.DataFrame(columns, columns=list(X.columns)).astype(X.dtypes.to_dict())


def forecast_future(
    model: object, X: pd.DataFrame, y: pd.Series, dates: pd.Series, params: dict
) -> pd.DataFrame:
    """Point forecast, and the 95% interval where the model has one, for the
    cv.test_horizon weeks after the last training week. Returns end_date, y_pred,
    lo_95, hi_95. The backtest horizon is reused so that min_lag >= cv.test_horizon
    also guarantees the future lag features are known history."""
    model_type = params["model_type"]
    horizon = params["cv"]["test_horizon"]
    end_dates = future_end_dates(dates, horizon)
    X_future = build_future_features(X, y, end_dates)
    _, predict = get_model(model_type)
    interval_predict = get_interval_predictor(model_type)
    y_pred = np.asarray(predict(model, X_future), dtype=float)
    if interval_predict is None:
        lower = upper = np.full(horizon, np.nan)
    else:
        lower, upper = interval_predict(model, X_future)
    return pd.DataFrame(
        {"end_date": end_dates, "y_pred": y_pred, "lo_95": lower, "hi_95": upper}
    )


def registered_model_name(model_type: str, isbn: str) -> str:
    """nielsen_<model_type>_<isbn>. Raises for naive and any other unregistered type."""
    if model_type not in REGISTERED_MODEL_TYPES:
        raise ValueError(
            f"{model_type!r} is not a registered model type {REGISTERED_MODEL_TYPES}: "
            "naive has no fit and is never registered"
        )
    return f"nielsen_{model_type}_{isbn}"


def _log_fitted_model(model: object, model_type: str, name: str) -> ModelInfo:
    """Log a fitted model to the active MLflow run: the native flavour for the trees,
    the T27 pyfunc wrapper for statsforecast, with the 95% interval only where the
    backtest has one (models.INTERVALS)."""
    if model_type == "xgboost":
        return mlflow.xgboost.log_model(model, name=name)
    if model_type == "catboost":
        return mlflow.catboost.log_model(model, name=name)
    has_interval = get_interval_predictor(model_type) is not None
    return log_statsforecast_model(
        model, name, level=INTERVAL_LEVEL if has_interval else None
    )


def refit_and_register(
    X: pd.DataFrame, y: pd.Series, dates: pd.Series, params: dict
) -> pd.DataFrame:
    """Kedro node: fit params['model_type'] on the book's whole history, forecast the
    next cv.test_horizon weeks, then log the model to the active MLflow run and
    register it as nielsen_<model_type>_<isbn>. Every run adds a version (A-053);
    no alias is set. Returns the forecast frame for write_future_forecasts.

    The forecast dates are checked before registering, so a wrong offset fails
    before any registry write; the writer checks them again before writing.
    """
    model_type = params["model_type"]
    isbn = str(params["isbn"])
    name = registered_model_name(model_type, isbn)
    fit, _ = get_model(model_type)
    model = fit(X, y, params["model_params"].get(model_type, {}))
    future = forecast_future(model, X, y, dates, params)
    check_future_end_dates(future["end_date"], dates.max(), params["cv"]["test_horizon"])

    tags = {
        "isbn": isbn,
        "model_type": model_type,
        "features": ",".join(X.columns),
        "train_end_date": str(pd.Timestamp(dates.max()).date()),
    }
    if isinstance(model, FittedStatsForecast):
        tags["fell_back"] = str(model.fell_back).lower()
        if model.fell_back:
            logger.warning(
                "%s fell back to AutoETS; registered as %s with tag fell_back=true",
                model_type, name,
            )
    info = _log_fitted_model(model, model_type, name)
    version = mlflow.register_model(info.model_uri, name, tags=tags)
    logger.info(
        "refit_and_register: %s version %s, %d training rows to %s",
        name, version.version, len(X), tags["train_end_date"],
    )
    return future
