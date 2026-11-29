"""Thin wrapper so `find_pipelines()` discovers `final_refit` as a directory
pipeline — required for `kedro run --pipelines=final_refit` (S9, S11) to work at
all; a pipeline only ever added by hand inside `register_pipelines()` cannot be
targeted by `--pipelines=<name>` (see Fix-2's root-cause note, above)."""

from nielsen_scope.pipelines.training.pipeline import create_final_refit_pipeline


def create_pipeline(**kwargs) -> "Pipeline":
    return create_final_refit_pipeline(**kwargs)