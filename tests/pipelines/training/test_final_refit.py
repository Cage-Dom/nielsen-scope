import re

import mlflow
import numpy as np
import pandas as pd
import pytest

from nielsen_scope.pipelines.training.models import get_model
from nielsen_scope.pipelines.training.nodes import (
    REGISTERED_MODEL_TYPES,
    build_future_features,
    forecast_future,
    future_end_dates,
    refit_and_register,
    registered_model_name,
)
from nielsen_scope.pipelines.training.persist import KIND_FUTURE, build_future_rows
from nielsen_scope.pipelines.training.pipeline import (
    REFIT_NAMESPACE,
    create_final_refit_pipeline,
    load_grid,
)

ISBN = "9780722532935"
OTHER_ISBN = "9780241003008"
RUN_ID = "f" * 32
HORIZON = 32
N_WEEKS = 200
LAST_TRAIN_END = pd.Timestamp("2024-07-21")
FIRST_FUTURE = pd.Timestamp("2024-07-28")
LAST_FUTURE = pd.Timestamp("2025-03-02")
EXPECTED_REGISTRATIONS = 40
REFIT_NODES = 4
RERUNS = 2
LEGACY_NAME = "nielsen_xgb_alchemist"
NAME_PATTERN = re.compile(r"^nielsen_(xgboost|catboost|autoarima|crostonsba)_\d{13}$")
FUTURE_STEP_TARGET = "nielsen_scope.pipelines.training.nodes.FUTURE_STEP"
LOAD_GRID_TARGET = "nielsen_scope.pipelines.training.pipeline.load_grid"
MODEL_PARAMS = {
    "xgboost": {"n_estimators": 10, "max_depth": 3, "random_state": 42},
    "catboost": {"iterations": 10, "random_seed": 42, "verbose": 0},
    "autoarima": {
        "season_length": 4,
        "max_p": 2,
        "max_q": 2,
        "max_P": 1,
        "max_Q": 1,
        "stepwise": True,
        "ic": "aic",
        "fit_timeout_seconds": 600,
    },
    "crostonsba": {},
}


@pytest.fixture(autouse=True)
def temp_mlflow_store(tmp_path):
    """Log and register in a throwaway store, never the project's mlflow.db or mlruns (A-053)."""
    previous_tracking = mlflow.get_tracking_uri()
    previous_registry = mlflow.get_registry_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment_id = mlflow.create_experiment(
        "final-refit-test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment_id)
    assert mlflow.get_registry_uri() == uri
    yield
    mlflow.set_tracking_uri(previous_tracking)
    mlflow.set_registry_uri(previous_registry)


def _book(n: int = N_WEEKS) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """A weekly series ending 2024-07-21 with the direct-feature columns of T25."""
    dates = pd.Series(pd.date_range(end=LAST_TRAIN_END, periods=n, freq="W-SUN"))
    rng = np.random.default_rng(42)
    y = pd.Series(
        np.round(50 + 10 * np.sin(np.arange(n) * np.pi / 2) + rng.integers(0, 5, n))
    ).astype("int64")
    X = pd.DataFrame(
        {
            "volume_lag_52": y.shift(52).to_numpy(dtype=float),
            "week_of_year": ((dates.dt.dayofyear - 1) // 7 + 1).to_numpy(),
            "month": dates.dt.month.to_numpy(),
            "quarter": dates.dt.quarter.to_numpy(),
            "rrp": 7.99,
        }
    )
    return X, y, dates


def _params(model_type: str) -> dict:
    return {
        "isbn": ISBN,
        "model_type": model_type,
        "cv": {"n_splits": 5, "test_horizon": HORIZON},
        "model_params": MODEL_PARAMS,
    }


def _future(model_type: str = "xgboost") -> pd.DataFrame:
    X, y, dates = _book()
    fit, _ = get_model(model_type)
    model = fit(X, y, MODEL_PARAMS[model_type])
    return forecast_future(model, X, y, dates, _params(model_type))


def _registered_names() -> list[str]:
    return sorted(m.name for m in mlflow.MlflowClient().search_registered_models())


def _fake_grid(refit_models: list[str]) -> dict:
    return {
        "isbns": [ISBN, OTHER_ISBN],
        "models": ["naive", "xgboost"],
        "refit_models": refit_models,
    }


def test_future_features_reproduce_the_feature_bank_rows():
    """Built from the first N-32 weeks, the 32 future rows equal the in-sample rows."""
    X, y, dates = _book()
    cut = N_WEEKS - HORIZON
    built = build_future_features(
        X.iloc[:cut], y.iloc[:cut], pd.DatetimeIndex(dates.iloc[cut:])
    )
    pd.testing.assert_frame_equal(built, X.iloc[cut:].reset_index(drop=True))


@pytest.mark.parametrize(
    ("column", "message"),
    [("volume_lag_1", "lag 1 cannot"), ("volume_roll_4", "no rule")],
)
def test_future_features_refuse_columns_unknown_at_forecast_time(column, message):
    X, y, dates = _book()
    with pytest.raises(ValueError, match=message):
        build_future_features(
            X.assign(**{column: 1.0}), y, future_end_dates(dates, HORIZON)
        )


@pytest.mark.parametrize("model_type", REGISTERED_MODEL_TYPES)
def test_forecast_covers_the_32_weeks_after_the_last_training_week(model_type):
    future = _future(model_type)
    assert len(future) == HORIZON
    assert future["end_date"].iloc[0] == FIRST_FUTURE
    assert future["end_date"].iloc[-1] == LAST_FUTURE
    assert np.isfinite(future["y_pred"]).all()
    assert future["lo_95"].notna().all() == (model_type == "autoarima")


def test_future_rows_have_the_table_shape():
    rows = build_future_rows(_future(), LAST_TRAIN_END, _params("xgboost"), RUN_ID)
    assert len(rows) == HORIZON
    assert (rows["kind"] == KIND_FUTURE).all()
    assert rows["y_true"].isna().all()
    assert rows["fold"].isna().all()
    assert rows["end_date"].min() == FIRST_FUTURE.date()
    assert rows["end_date"].max() == LAST_FUTURE.date()


@pytest.mark.parametrize("offset_days", [0, 6, 8, 14])
def test_writer_rejects_a_first_week_other_than_last_training_week_plus_7_days(
    offset_days,
):
    future = _future()
    shift = pd.Timedelta(days=offset_days) - pd.Timedelta(days=7)
    shifted = future.assign(end_date=future["end_date"] + shift)
    with pytest.raises(ValueError, match="first future end_date"):
        build_future_rows(shifted, LAST_TRAIN_END, _params("xgboost"), RUN_ID)


def test_writer_rejects_a_gap_or_a_wrong_row_count():
    future = _future()
    gapped = future.copy()
    gapped.loc[HORIZON - 1, "end_date"] = gapped.loc[HORIZON - 1, "end_date"] + pd.Timedelta(days=7)
    with pytest.raises(ValueError, match="consecutive weeks"):
        build_future_rows(gapped, LAST_TRAIN_END, _params("xgboost"), RUN_ID)
    with pytest.raises(ValueError, match="future rows"):
        build_future_rows(future.iloc[:-1], LAST_TRAIN_END, _params("xgboost"), RUN_ID)


def test_a_mutated_forecast_step_fails_the_writer_check(monkeypatch):
    """The writer's +7-day rule is its own constant, so a wrong step cannot pass it."""
    monkeypatch.setattr(FUTURE_STEP_TARGET, pd.Timedelta(days=14))
    with pytest.raises(ValueError, match="first future end_date"):
        build_future_rows(_future(), LAST_TRAIN_END, _params("xgboost"), RUN_ID)


def test_a_mutated_forecast_step_stops_before_registration(monkeypatch):
    monkeypatch.setattr(FUTURE_STEP_TARGET, pd.Timedelta(days=14))
    X, y, dates = _book()
    with mlflow.start_run(), pytest.raises(ValueError, match="first future end_date"):
        refit_and_register(X, y, dates, _params("xgboost"))
    assert _registered_names() == []


def test_refit_registers_one_name_per_model_type_and_no_alias():
    X, y, dates = _book()
    with mlflow.start_run():
        for model_type in REGISTERED_MODEL_TYPES:
            refit_and_register(X, y, dates, _params(model_type))
    models = mlflow.MlflowClient().search_registered_models()
    names = sorted(m.name for m in models)
    assert names == sorted(f"nielsen_{m}_{ISBN}" for m in REGISTERED_MODEL_TYPES)
    assert all(NAME_PATTERN.match(name) for name in names)
    assert LEGACY_NAME not in names
    assert all(not m.aliases for m in models)


def test_naive_is_never_fitted_or_registered():
    X, y, dates = _book()
    with mlflow.start_run(), pytest.raises(ValueError, match="naive"):
        refit_and_register(X, y, dates, _params("naive"))
    assert _registered_names() == []
    with pytest.raises(ValueError, match="naive"):
        registered_model_name("naive", ISBN)


def test_a_rerun_adds_a_version_and_tags_it():
    X, y, dates = _book()
    for _ in range(RERUNS):
        with mlflow.start_run():
            refit_and_register(X, y, dates, _params("crostonsba"))
    name = registered_model_name("crostonsba", ISBN)
    versions = mlflow.MlflowClient().search_model_versions(f"name='{name}'")
    assert len(versions) == RERUNS
    tags = versions[0].tags
    assert tags["isbn"] == ISBN
    assert tags["model_type"] == "crostonsba"
    assert tags["fell_back"] == "false"
    assert tags["train_end_date"] == str(LAST_TRAIN_END.date())


def test_refit_pipeline_has_four_namespaced_nodes_per_instance_and_no_naive(monkeypatch):
    grid = _fake_grid(list(REGISTERED_MODEL_TYPES))
    monkeypatch.setattr(LOAD_GRID_TARGET, lambda: grid)
    pipe = create_final_refit_pipeline()
    names = [n.name for n in pipe.nodes]
    assert len(names) == len(grid["isbns"]) * len(REGISTERED_MODEL_TYPES) * REFIT_NODES
    assert all(name.startswith(f"{REFIT_NAMESPACE}.") for name in names)
    assert not any(".naive." in name for name in names)
    assert pipe.inputs() == {"feature_table", "params:training"}


def test_refit_pipeline_refuses_naive(monkeypatch):
    monkeypatch.setattr(LOAD_GRID_TARGET, lambda: _fake_grid(["naive", "xgboost"]))
    with pytest.raises(ValueError, match="naive"):
        create_final_refit_pipeline()


def test_project_grid_registers_forty_models_and_no_naive():
    grid = load_grid()
    assert "naive" not in grid["refit_models"]
    assert set(grid["refit_models"]) == set(REGISTERED_MODEL_TYPES)
    assert len(grid["isbns"]) * len(grid["refit_models"]) == EXPECTED_REGISTRATIONS
