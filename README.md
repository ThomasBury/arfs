# ARFS feature selection

<img src="logo.png" alt="ARFS logo" width="200" />

[Web documentation](https://arfs.readthedocs.io/en/latest/) ·
[PyPI](https://pypi.org/project/arfs/) ·
[Downloads](https://pepy.tech/project/arfs) ·
[Support ARFS on Ko-fi](https://ko-fi.com/V7V72SOHX)

## Installation

Add ARFS to a uv project that supports Python 3.11 or later.

```sh
uv add arfs
```

If you use pip, run this in your Python environment.

```sh
python -m pip install arfs
```

## First fit with GrootCV

This offline example uses one strong predictor and two noise columns. Split the
rows before fitting so selection sees only the training data.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from arfs.feature_selection import GrootCV

rng = np.random.default_rng(42)
X = pd.DataFrame(rng.normal(size=(240, 3)), columns=["signal", "noise_a", "noise_b"])
y = 5 * X["signal"] + rng.normal(scale=0.1, size=len(X))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

selector = GrootCV(
    objective="rmse",
    n_folds=3,
    n_iter=1,
    n_jobs=1,
    random_state=42,
    lgbm_params={"num_iterations": 40},
).fit(X_train, y_train)

X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

print(selector.selected_features_.tolist())  # ['signal']
print(X_train_selected.shape, X_test_selected.shape)  # (180, 1) (60, 1)
```

GrootCV uses LightGBM to compare each predictor's importance with shuffled
copies of the predictors. The selected columns depend on the data, the model
and the training split. Use the held-out rows to evaluate a downstream model
after selection.

Start with the [method chooser](https://arfs.readthedocs.io/en/latest/) to pick
a selector for your task. See the [upgrade notes](./CHANGELOG.md) for migration
steps and the [contributor guide](./docs/workflows.rst) to run the tutorials and
build the docs.

## A reproducible selection pipeline

Fit the encoder, both selectors, and the model on the training rows. The fitted
pipeline applies the same transformations to new rows. Cloning the pipeline
lets you refit it from the same configuration and seed.

```python
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from arfs.feature_selection import (
    MinRedundancyMaxRelevance,
    MissingValueThreshold,
    print_fs_summary,
)
from arfs.preprocessing import OrdinalEncoderPandas

rng = np.random.default_rng(42)
X = pd.DataFrame(
    {
        "signal": rng.normal(size=160),
        "segment": rng.choice(["a", "b"], size=160),
        "empty": np.nan,
        "constant": 1,
    }
)
y = 3 * X["signal"] + (X["segment"] == "b") + rng.normal(0, 0.1, len(X))
X_train, X_test = X.iloc[:120], X.iloc[120:]
y_train = y.iloc[:120]

pipeline = Pipeline(
    [
        ("encode", OrdinalEncoderPandas(return_pandas_categorical=True)),
        ("missing", MissingValueThreshold()),
        (
            "select",
            MinRedundancyMaxRelevance(
                2, sample_size=100, random_state=42, show_progress=False
            ),
        ),
        (
            "model",
            LGBMRegressor(n_estimators=30, random_state=42, n_jobs=1, verbosity=-1),
        ),
    ]
).set_output(transform="pandas")

first = clone(pipeline).fit(X_train, y_train)
second = clone(pipeline).fit(X_train, y_train)
predictions = first.predict(X_test)
np.testing.assert_array_equal(
    first["select"].get_support(), second["select"].get_support()
)
np.testing.assert_array_equal(predictions, second.predict(X_test))
print_fs_summary(first)
```

Read the summary from left to right. The missing-value step drops `empty`, so
MRMR shows it as absent. MRMR uses a seeded sample of the training rows to
select `signal` and `segment`. The fitted model uses those two columns.

## Tutorials

- Apply explicit rules or a quick LightGBM importance screen with [basic feature selection](./docs/notebooks/basic_feature_selection.ipynb). See how the rules measure [mixed-type associations](./docs/notebooks/association_and_feature_selection.ipynb).
- Compare signals with shuffled predictors using GrootCV for [regression](./docs/notebooks/arfs_regression.ipynb) or [classification](./docs/notebooks/arfs_classification.ipynb).
- Keep a fixed number of features with [MRMR](./docs/notebooks/mrmr_feature_selection.ipynb), or select individual terms in an encoded GLM with [Lasso](./docs/notebooks/lasso_feature_selection.ipynb). To keep or drop a categorical variable as a whole, use [stepwise selection or the group lasso](./docs/Methods%20overview.rst).
- Learn numeric bins and categorical groups with [tree preprocessing](./docs/notebooks/preprocessing.ipynb).

### Advanced tutorials

- [MRMR versus all-relevant selection](./docs/notebooks/mrmr_fs_VS_arfs.ipynb)
- [Categorical predictors](./docs/notebooks/issue_categoricals.ipynb) and [collinearity](./docs/notebooks/issue_collinearity.ipynb)
- [GrootCV parameters](./docs/notebooks/arfs_grootcv_custom_params.ipynb)
- [Time-series evaluation](./docs/notebooks/arfs_timeseries.ipynb) and [row sampling](./docs/notebooks/arfs_large_data_sampling.ipynb)
- [Poisson loss and exposure weights](./docs/notebooks/arfs_non_normal_loss_and_sample_weight.ipynb)

## Method origins

Leshy builds on [Boruta](https://doi.org/10.18637/jss.v036.i11) and
[BorutaPy](https://github.com/scikit-learn-contrib/boruta_py).
BoostAGroota builds on [BoostARoota](https://github.com/chasedehan/BoostARoota).
GrootCV compares LightGBM SHAP contributions across folds.
[Methods overview](./docs/Methods%20overview.rst) describes how ARFS implements
these methods, MRMR and Lasso.
