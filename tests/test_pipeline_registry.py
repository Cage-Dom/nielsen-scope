import yaml
from kedro.pipeline import Pipeline

from nielsen_scope.pipeline_registry import (
    DESTRUCTIVE_PIPELINES,
    DOCS_ONLY_PIPELINES,
    REGISTRY_PIPELINES,
    default_pipeline,
)
from nielsen_scope.pipelines.feature_engineering.pipeline import (
    create_pipeline as feature_engineering_pipeline,
)
from nielsen_scope.pipelines.ingestion.pipeline import (
    create_pipeline as ingestion_pipeline,
)
from nielsen_scope.pipelines.training.pipeline import (
    REFIT_NAMESPACE,
    create_final_refit_pipeline,
    instance_pipeline,
    load_grid,
)
from nielsen_scope.pipelines.training.pipeline import (
    create_pipeline as training_pipeline,
)

INSTANCE_NODES = [
    "bind_run_params_node",
    "select_book_features_node",
    "walk_forward_evaluate_node",
    "write_results_node",
]


def _pipelines() -> dict:
    return {
        "ingestion": ingestion_pipeline(),
        "feature_engineering": feature_engineering_pipeline(),
        "training": training_pipeline(),
    }


def _names(pipeline) -> list[str]:
    return [node.name for node in pipeline.nodes]


def test_ingestion_is_the_destructive_pipeline_and_really_truncates():
    assert "ingestion" in DESTRUCTIVE_PIPELINES
    assert "reload_tables_node" in _names(_pipelines()["ingestion"])


def test_default_pipeline_leaves_out_ingestion():
    names = _names(default_pipeline(_pipelines()))
    assert "reload_tables_node" not in names
    assert not any("truncate" in name or "drop" in name or "reload" in name for name in names)
    assert set(_names(_pipelines()["training"])) <= set(names)
    assert set(_names(_pipelines()["feature_engineering"])) <= set(names)


def test_instance_pipeline_is_namespaced_and_registers_no_model():
    pipe = instance_pipeline("9780722532935", "xgboost")
    namespace = "9780722532935.xgboost"
    assert sorted(_names(pipe)) == sorted(f"{namespace}.{name}" for name in INSTANCE_NODES)
    assert not any("book_xgb_model" in output for output in pipe.outputs())
    assert not any("train_final" in name for name in _names(pipe))


def test_instances_share_the_feature_table_and_the_shared_params():
    pipe = instance_pipeline("9780722532935", "naive")
    assert pipe.inputs() == {"feature_table", "params:training"}


def test_training_pipeline_has_one_instance_per_isbn_and_model():
    grid = load_grid()
    expected = len(grid["isbns"]) * len(grid["models"]) * len(INSTANCE_NODES)
    assert len(training_pipeline().nodes) == expected
    one = training_pipeline().only_nodes_with_namespaces(
        [f"{grid['isbns'][0]}.{grid['models'][0]}"]
    )
    assert len(one.nodes) == len(INSTANCE_NODES)


def _write_grid(conf_env_dir, isbns: list[str]) -> None:
    conf_env_dir.mkdir(parents=True, exist_ok=True)
    (conf_env_dir / "parameters.yml").write_text(
        yaml.safe_dump({"training_grid": {"isbns": isbns, "models": ["naive"]}})
    )


def _kedro_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[tool.kedro]\npackage_name = "nielsen_scope"\n')
    _write_grid(tmp_path / "conf" / "base", ["9780000000001"])
    (tmp_path / "conf" / "local").mkdir()
    return tmp_path


def test_load_grid_applies_the_local_override(tmp_path, monkeypatch):
    project = _kedro_project(tmp_path)
    _write_grid(project / "conf" / "local", ["9780000000002"])
    monkeypatch.chdir(project)
    monkeypatch.delenv("KEDRO_ENV", raising=False)
    assert load_grid()["isbns"] == ["9780000000002"]


def test_load_grid_follows_kedro_env(tmp_path, monkeypatch):
    project = _kedro_project(tmp_path)
    _write_grid(project / "conf" / "ci", ["9780000000003"])
    monkeypatch.chdir(project)
    monkeypatch.setenv("KEDRO_ENV", "ci")
    assert load_grid()["isbns"] == ["9780000000003"]


def test_default_pipeline_leaves_out_viz_all():
    """register_pipelines sums every pipeline into viz_all before building the
    default; the default must not pull ingestion back in through that name."""
    pipelines = _pipelines()
    pipelines["viz_all"] = sum(pipelines.values(), start=Pipeline([]))
    names = _names(default_pipeline(pipelines))
    assert "viz_all" in DOCS_ONLY_PIPELINES
    assert "reload_tables_node" not in names
    assert set(_names(pipelines["training"])) <= set(names)


def test_default_pipeline_leaves_out_viz_all_and_the_registry_pipeline():
    """register_pipelines adds viz_all (which holds ingestion) before it builds the
    default; the default must still hold no ingestion and no registration node."""
    pipelines = _pipelines() | {"final_refit": create_final_refit_pipeline()}
    pipelines["viz_all"] = sum(pipelines.values(), start=Pipeline([]))
    names = _names(default_pipeline(pipelines))
    assert "final_refit" in REGISTRY_PIPELINES
    assert "reload_tables_node" not in names
    assert not any(name.startswith(f"{REFIT_NAMESPACE}.") for name in names)
    assert set(_names(pipelines["training"])) <= set(names)
