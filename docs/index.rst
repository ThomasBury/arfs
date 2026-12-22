ARFS feature selection
======================

ARFS provides feature selection and preprocessing for pandas data. Start with
the `offline GrootCV example <https://github.com/ThomasBury/arfs#first-fit-with-grootcv>`_
to fit a selector and reuse it on held-out rows. See
`Upgrading to 5.0 <https://github.com/ThomasBury/arfs/blob/main/CHANGELOG.md#upgrading-to-50>`_
for migration steps.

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
  from this build. GrootCV was favored under default settings. Some fits
  missed the registered tree budgets, leaving both tree-budget comparisons
  inconclusive. The feature-selection recommendation stays with GrootCV.
  In rare-signal regression under defaults, GrootCV recovered the signal
  in 0 of 20 fits, compared with 20 of 20 for Leshy.
  `Decision benchmark report
  <https://github.com/ThomasBury/arfs/blob/main/benchmarks/results/m02-b5500ee/decision/summary.md>`_.
  GrootCV keeps LightGBM's default ``min_data_in_leaf`` of 20 rows, so it can
  miss signals confined to fewer training rows per fold. When rare rows
  matter, set a smaller ``min_data_in_leaf`` in ``lgbm_params``: with 3, GrootCV
  recovered the rare regression signal in 20 of 20 development fits.
  `Learner ablation report
  <https://github.com/ThomasBury/arfs/blob/512cc625e7a8ad2cb7c075d317682f2f9b28b30c/benchmarks/results/m03-23a0fa9/ablation/summary.md>`_.
* **Keep a fixed feature budget.** MRMR balances relevance to the target and
  redundancy with selected predictors. See :doc:`notebooks/mrmr_feature_selection`.
* **Select terms in an encoded GLM.** Lasso selects individual terms and
  refits the surviving terms without a penalty. See :doc:`notebooks/lasso_feature_selection`.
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
