"""Project pipelines."""
from __future__ import annotations

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline

from nielsen_scope.pipelines.training.pipeline import create_final_refit_pipeline

# Pipelines that delete data. A bare `kedro run` must never include them, so they
# run only when named: `kedro run --pipelines=ingestion`.
DESTRUCTIVE_PIPELINES = {"ingestion"}

# Pipelines that write to the MLflow model registry: every run adds a version to each
# name (A-053), so they run only when named: `kedro run --pipelines=final_refit`.
REGISTRY_PIPELINES = {"final_refit"}

# Aggregates for kedro-viz only. viz_all holds every pipeline, ingestion included.
DOCS_ONLY_PIPELINES = {"viz_all"}
NOT_IN_DEFAULT = DESTRUCTIVE_PIPELINES | REGISTRY_PIPELINES | DOCS_ONLY_PIPELINES


def default_pipeline(pipelines: dict[str, Pipeline]) -> Pipeline:
    """Every pipeline except the destructive, registry-writing and docs-only ones."""
    return sum(
        (pipe for name, pipe in pipelines.items() if name not in NOT_IN_DEFAULT),
        start=Pipeline([]),
    )


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    pipelines = find_pipelines(raise_errors=True)
    pipelines["final_refit"] = create_final_refit_pipeline()
    pipelines["viz_all"] = sum(pipelines.values(), start=Pipeline([]))  # docs only: includes ingestion and registration, never `kedro run` it
    pipelines["__default__"] = default_pipeline(pipelines)
    return pipelines
