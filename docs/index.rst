ARFS feature selection
======================

ARFS provides feature selection and preprocessing for pandas data. Start with
the `offline GrootCV example <https://github.com/ThomasBury/arfs#first-fit-with-grootcv>`_
to fit a selector and reuse it on held-out rows. See
`Upgrading to 9.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-90>`_
for migration steps. If you are coming from 6.0.1, first read
`Upgrading to 7.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-70>`_ and
`Upgrading to 8.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-80>`_.
From 5.x, start with `Upgrading to 6.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-60>`_.
From 4.x, start with `Upgrading to 5.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-50>`_.
From 3.x or earlier, start with the `4.0.0 migration notes <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#400--2026-10-16>`_.

Choose a method
---------------

* **Apply explicit screening rules.** Remove columns by missingness, distinct
  values, cardinality or association. See :doc:`notebooks/basic_feature_selection`.
* **Quickly screen by model importance.** Fit ``VariableImportance`` to rank
  predictors from a single LightGBM fit. See :doc:`notebooks/basic_feature_selection`.
* **Look for signals against shuffled controls.** Start with GrootCV for
  :doc:`regression <notebooks/arfs_regression>` or
  :doc:`classification <notebooks/arfs_classification>`. Both tutorials compare
  a downstream model with all features and show Leshy and BoostAGroota.
  Download the :download:`regression notebook <notebooks/arfs_regression.ipynb>`
  or :download:`classification notebook <notebooks/arfs_classification.ipynb>`
  from this build. The recommendation stays with GrootCV, but the benchmark
  has no overall winner. With default settings and the same LightGBM
  parameters, both had the same recall. GrootCV kept fewer noise features
  (0.62 per fit against 0.85 for Leshy) and took less than half the time. At
  equal tree budgets with the benchmark's shallow trees, Leshy kept fewer
  (0.26 against 0.59 at 96 trees, 0.31 against 0.64 at 192), with recall within
  the 0.05 margin.
  `Equal-compute decision report
  <https://github.com/ThomasBury/arfs/blob/main/benchmarks/results/m04-458fedf/decision/summary.md>`_.
  GrootCV keeps LightGBM's default ``min_data_in_leaf`` of 20 rows, so it can
  miss signals confined to fewer training rows per fold. With that same
  default, Leshy also missed the rare regression signal in all 20 fits. When
  rare rows matter, set a smaller ``min_data_in_leaf`` in ``lgbm_params``: with
  3, GrootCV recovered the rare regression signal in 20 of 20 development fits.
  `Learner ablation report
  <https://github.com/ThomasBury/arfs/blob/512cc625e7a8ad2cb7c075d317682f2f9b28b30c/benchmarks/results/m03-23a0fa9/ablation/summary.md>`_.
* **Keep a fixed feature budget.** MRMR balances relevance to the target and
  redundancy with selected predictors. See :doc:`notebooks/mrmr_feature_selection`.
* **Select terms in an encoded GLM.** Lasso selects individual terms and
  refits the surviving terms without a penalty. See :doc:`notebooks/lasso_feature_selection`.
* **Select whole variables in a GLM.** ``StepwiseFeatureSelection`` and
  ``LassoFeatureSelection`` can take the original table, and keep or drop each
  categorical variable as a whole. With ``groups``, they do the same for encoded
  columns and splines. See :doc:`Methods overview`.
* **Change the feature representation.** Use ``TreeDiscretizer`` for numeric
  bins and ``TreeGrouper`` for categorical groups. See :doc:`notebooks/preprocessing`.

Selections depend on the training rows, predictor dtypes and encodings, and
any model, importance method or observation weights used. Fit learned steps
inside each training split and reuse them to transform held-out rows. Use
:doc:`arfs.feature_selection` for signatures and fitted attributes.

.. toctree::
   :maxdepth: 2
   :caption: User's guide

   Introduction
   Methods overview
   statistical_spec
   workflows
   modules


.. toctree::
   :maxdepth: 2
   :caption: Core tutorials

   notebooks/arfs_regression.ipynb
   notebooks/arfs_classification.ipynb
   notebooks/basic_feature_selection.ipynb
   notebooks/association_and_feature_selection.ipynb
   notebooks/preprocessing.ipynb
   notebooks/lasso_feature_selection.ipynb
   notebooks/mrmr_feature_selection.ipynb

.. toctree::
   :maxdepth: 2
   :caption: Advanced tutorials

   notebooks/mrmr_fs_VS_arfs.ipynb
   notebooks/issue_categoricals.ipynb
   notebooks/issue_collinearity.ipynb
   notebooks/arfs_grootcv_custom_params.ipynb
   notebooks/arfs_timeseries.ipynb
   notebooks/arfs_large_data_sampling.ipynb
   notebooks/arfs_non_normal_loss_and_sample_weight.ipynb

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
