"""Summarize the feature names seen by each fitted pipeline step."""

from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.text import Text
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def make_fs_summary(pipeline: Pipeline) -> pd.DataFrame:
    """Return a feature-by-step table for a fitted pipeline.

    Rows follow first-seen feature order. Columns are the pipeline steps that
    return output names from ``get_feature_names_out``. A value of 1 means the
    feature appears in the output, 0 means the step dropped it, and NA means it
    was absent.
    Features created by a step appear in that step's output and are absent
    from earlier steps.

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.datasets import make_regression
    >>> from sklearn.pipeline import Pipeline
    >>> from arfs.feature_selection import (
    ...     MissingValueThreshold, VariableImportance, make_fs_summary)
    >>> X, y = make_regression(n_samples=80, n_features=4,
    ...                        n_informative=2, random_state=1)
    >>> X = pd.DataFrame(X, columns=['a', 'b', 'c', 'd'])
    >>> pipeline = Pipeline([
    ...     ('missing', MissingValueThreshold()),
    ...     ('lowimp', VariableImportance(fastshap=False, verbose=-1,
    ...         lgb_kwargs={'objective': 'rmse', 'metric': 'rmse',
    ...                     'n_estimators': 10, 'num_threads': 1}))])
    >>> _ = pipeline.fit(X, y)
    >>> fs_summary_df = make_fs_summary(pipeline)
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline must be a scikit-learn Pipeline.")
    check_is_fitted(pipeline)

    features = {}
    step_values = {}
    previous_output = None
    previous_aliases = {}
    for name, step in pipeline.steps:
        if step is None or isinstance(step, str) and step == "passthrough":
            continue
        fitted_names = getattr(step, "feature_names_in_", None)
        incoming = fitted_names if fitted_names is not None else previous_output
        aliases = {}
        if fitted_names is not None and previous_aliases and all(
            feature in previous_aliases for feature in fitted_names
        ):
            aliases = previous_aliases
            incoming = [aliases[feature] for feature in fitted_names]
        elif (
            fitted_names is not None
            and previous_output is not None
            and len(fitted_names) == len(previous_output)
            and set(fitted_names) != set(previous_output)
        ):
            # An array-returning step can replace logical names with placeholders.
            incoming = previous_output
            aliases = dict(zip(fitted_names, previous_output, strict=True))
        if incoming is not None:
            features.update(dict.fromkeys(incoming))
        try:
            outgoing = (
                step.get_feature_names_out(previous_output)
                if fitted_names is None and previous_output is not None
                else step.get_feature_names_out()
            )
        except NotFittedError:
            raise
        except AttributeError:
            previous_output = None
            previous_aliases = {}
            continue
        if incoming is None:
            incoming = [f"x{i}" for i in range(getattr(step, "n_features_in_", 0))]
            features.update(dict.fromkeys(incoming))
        outgoing = list(outgoing)
        output_names = outgoing
        if fitted_names is None and previous_output is not None:
            try:
                # The next step's fitted names can match names the adapter generated.
                output_names = list(step.get_feature_names_out())
            except (TypeError, ValueError):
                # Some transformers can report names only with explicit input names.
                pass
        outgoing = [aliases.get(feature, feature) for feature in outgoing]
        previous_aliases = (
            dict(zip(output_names, outgoing, strict=True))
            if len(output_names) == len(outgoing)
            else {}
        )
        values = dict.fromkeys(incoming, 0)
        values.update(dict.fromkeys(outgoing, 1))
        step_values[name] = values
        features.update(dict.fromkeys(outgoing))
        previous_output = outgoing

    return pd.DataFrame(
        {
            name: pd.array(
                [values.get(feature, pd.NA) for feature in features], dtype="Int8"
            )
            for name, values in step_values.items()
        },
        index=pd.Index(list(features), name="feature", tupleize_cols=False),
    )


def print_fs_summary(
    summary_or_pipeline: pd.DataFrame | Pipeline, console: Console | None = None
) -> None:
    """Print the feature summary to a Rich console using distinct state labels."""
    summary = (
        summary_or_pipeline
        if isinstance(summary_or_pipeline, pd.DataFrame)
        else make_fs_summary(summary_or_pipeline)
    )
    console = Console() if console is None else console
    table = Table(padding=(0, 1))
    states = {0: Text("dropped", style="red"), 1: Text("kept", style="green")}
    absent = Text("absent", style="dim")
    state_width = max(text.cell_len for text in (*states.values(), absent))
    headers = [Text(str(name)) for name in summary.columns]
    feature_header = "Feature"
    table.add_column(feature_header, min_width=len(feature_header), overflow="fold")
    for header in headers:
        table.add_column(header, min_width=state_width, overflow="fold")
    feature_width = len(feature_header)
    for feature, *values in summary.itertuples(name=None):
        label = Text(str(feature))
        feature_width = max(feature_width, label.cell_len)
        table.add_row(
            label,
            *(absent if pd.isna(value) else states[value] for value in values),
        )
    # Allow two padding cells per column and a border at each boundary.
    frame_width = 3 * len(table.columns) + 1
    minimum_width = len(feature_header) + state_width * len(headers) + frame_width
    if not console.is_terminal or console.width < minimum_width:
        table.width = (
            feature_width
            + sum(max(state_width, header.cell_len) for header in headers)
            + frame_width
        )
    console.print(table, crop=False)
