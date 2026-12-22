# GrootCV learner ablation (M03-B B1)

ARFS 8.1.1 wheel `f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a`, harness `23a0fa9e91cd504cea0253b6e1df1aa37be1c1d3`. 2300 fits over 23 scenario-task pairs and seeds 0–19. Every arm uses GrootCV's default settings with the task objective, the fit and learner seeds and one thread.

| Panel | lgbm_params | Feature recall | Rare-signal recall | False features | Loss | All-features loss | Normalized loss | Trees | Seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| defaults | `{}` | 0.9048 | 0 | 0.7609 | 1.027 | 1.076 | 1.034 | 1234 | 23.29 | 269.9 |
| leaf3 | `{"min_data_in_leaf": 3}` | 0.9619 | 0.6 | 0.7043 | 0.9603 | 1.076 | 0.9695 | 1168 | 22.7 | 269.6 |
| leaf10 | `{"min_data_in_leaf": 10}` | 0.9595 | 0.575 | 0.737 | 0.9536 | 1.076 | 0.9687 | 1185 | 23.07 | 269.7 |
| leaf3_bin1 | `{"min_data_in_leaf": 3, "min_data_in_bin": 1}` | 0.9619 | 0.6 | 0.7065 | 0.9602 | 1.076 | 0.9695 | 1168 | 22.71 | 269.7 |
| leaf10_bin1 | `{"min_data_in_leaf": 10, "min_data_in_bin": 1}` | 0.9595 | 0.575 | 0.7457 | 0.9537 | 1.076 | 0.9687 | 1185 | 22.64 | 269.8 |

Feature recall omits null designs. Rare-signal recall averages the rare regression and rare classification fits. Normalized loss divides each held-out loss by the all-feature loss of the same fit.

## Paired differences from the 8.1.1 defaults

Each interval is arm minus defaults, paired by scenario, task and seed. Scenario-task differences are averaged within each seed before bootstrapping (2,000 draws, RNG seed 42). Loss differences are divided by the common all-feature loss. Missing or unmatched rows print NA.

| Panel | Scope | Recall | False features | Normalized loss |
| --- | --- | --- | --- | --- |
| leaf3 | all 23 pairs | 0.0571 [0.05, 0.0667] | -0.0565 [-0.15, 0.0414] | -0.0643 [-0.0678, -0.0607] |
| leaf3 | rare regression | 1 [1, 1] | -0.8 [-1.5, -0.25] | -1.47 [-1.53, -1.41] |
| leaf3 | rare classification | 0.2 [0.05, 0.4] | -0.2 [-0.7, 0.15] | -0.00362 [-0.00903, 0.00163] |
| leaf3 | ordinary regression | 0.143 [0.143, 0.143] | -0.131 [-0.256, -0.025] | -0.184 [-0.194, -0.175] |
| leaf3 | ordinary classification | 0.0286 [0.00714, 0.0571] | -0.0187 [-0.194, 0.138] | -0.000635 [-0.00144, 0.000239] |
| leaf3 | weighted | 0 [0, 0] | -0.0333 [-0.2, 0.15] | 8.04e-05 [-0.000911, 0.00133] |
| leaf3 | clustered | 0 [0, 0] | -0.025 [-0.375, 0.325] | -0.000274 [-0.00147, 0.000755] |
| leaf3 | temporal | 0 [0, 0] | 0.025 [-0.2, 0.25] | 0.00134 [2.46e-05, 0.00289] |
| leaf10 | all 23 pairs | 0.0548 [0.0476, 0.0643] | -0.0239 [-0.109, 0.0674] | -0.0651 [-0.0684, -0.0619] |
| leaf10 | rare regression | 1 [1, 1] | -0.65 [-1.35, -0.1] | -1.47 [-1.53, -1.41] |
| leaf10 | rare classification | 0.15 [0, 0.35] | -0.25 [-0.7, 0.05] | -0.00247 [-0.00746, 0.00248] |
| leaf10 | ordinary regression | 0.143 [0.143, 0.143] | -0.0938 [-0.225, 0.0312] | -0.188 [-0.196, -0.179] |
| leaf10 | ordinary classification | 0.0214 [0, 0.05] | 0.025 [-0.0938, 0.138] | 0.000289 [-0.00143, 0.00229] |
| leaf10 | weighted | 0 [0, 0] | 0.15 [0.0167, 0.3] | -8.95e-06 [-0.000897, 0.00118] |
| leaf10 | clustered | 0 [0, 0] | -0.175 [-0.525, 0.175] | -0.000531 [-0.00177, 0.000432] |
| leaf10 | temporal | 0 [0, 0] | -0.05 [-0.275, 0.15] | 0.00108 [-7.71e-05, 0.00238] |
| leaf3_bin1 | all 23 pairs | 0.0571 [0.05, 0.0667] | -0.0543 [-0.15, 0.0435] | -0.0643 [-0.0678, -0.0607] |
| leaf3_bin1 | rare regression | 1 [1, 1] | -0.8 [-1.5, -0.25] | -1.47 [-1.53, -1.41] |
| leaf3_bin1 | rare classification | 0.2 [0.05, 0.4] | -0.2 [-0.7, 0.15] | -0.00362 [-0.00903, 0.00163] |
| leaf3_bin1 | ordinary regression | 0.143 [0.143, 0.143] | -0.131 [-0.256, -0.025] | -0.184 [-0.194, -0.175] |
| leaf3_bin1 | ordinary classification | 0.0286 [0.00714, 0.0571] | -0.0187 [-0.194, 0.138] | -0.000635 [-0.00144, 0.000239] |
| leaf3_bin1 | weighted | 0 [0, 0] | -0.0333 [-0.2, 0.15] | 8.04e-05 [-0.000911, 0.00133] |
| leaf3_bin1 | clustered | 0 [0, 0] | -0.025 [-0.375, 0.325] | -0.000274 [-0.00147, 0.000755] |
| leaf3_bin1 | temporal | 0 [0, 0] | 0.05 [-0.175, 0.275] | 0.00113 [-0.000203, 0.00274] |
| leaf10_bin1 | all 23 pairs | 0.0548 [0.0476, 0.0643] | -0.0152 [-0.104, 0.0783] | -0.0651 [-0.0684, -0.0619] |
| leaf10_bin1 | rare regression | 1 [1, 1] | -0.65 [-1.35, -0.1] | -1.47 [-1.53, -1.41] |
| leaf10_bin1 | rare classification | 0.15 [0, 0.35] | -0.25 [-0.7, 0.05] | -0.00247 [-0.00746, 0.00248] |
| leaf10_bin1 | ordinary regression | 0.143 [0.143, 0.143] | -0.0938 [-0.225, 0.0312] | -0.188 [-0.196, -0.179] |
| leaf10_bin1 | ordinary classification | 0.0214 [0, 0.05] | 0.025 [-0.0938, 0.138] | 0.000289 [-0.00143, 0.00229] |
| leaf10_bin1 | weighted | 0 [0, 0] | 0.15 [0.0167, 0.3] | -8.95e-06 [-0.000897, 0.00118] |
| leaf10_bin1 | clustered | 0 [0, 0] | -0.175 [-0.525, 0.175] | -0.000531 [-0.00177, 0.000432] |
| leaf10_bin1 | temporal | 0 [0, 0] | 0.05 [-0.175, 0.3] | 0.00133 [8.67e-06, 0.0029] |

## Recall and false features by scenario

| Scenario | Task | defaults recall / false | leaf3 recall / false | leaf10 recall / false | leaf3_bin1 recall / false | leaf10_bin1 recall / false |
| --- | --- | --- | --- | --- | --- | --- |
| clustered | classification | 1 / 0.85 | 1 / 0.6 | 1 / 0.55 | 1 / 0.6 | 1 / 0.55 |
| clustered | regression | 1 / 1.05 | 1 / 1.25 | 1 / 1 | 1 / 1.25 | 1 / 1 |
| correlated | classification | 1 / 1.1 | 1 / 1.05 | 1 / 1.15 | 1 / 1.05 | 1 / 1.15 |
| correlated | regression | 1 / 0.75 | 1 / 0.65 | 1 / 0.55 | 1 / 0.65 | 1 / 0.55 |
| high_cardinality_noise | classification | 1 / 0.85 | 1 / 0.8 | 1 / 0.85 | 1 / 0.8 | 1 / 0.85 |
| high_cardinality_noise | regression | 1 / 0.9 | 1 / 0.85 | 1 / 0.85 | 1 / 0.85 | 1 / 0.85 |
| interaction | classification | 1 / 0.4 | 1 / 0.4 | 1 / 0.4 | 1 / 0.4 | 1 / 0.4 |
| interaction | regression | 1 / 0.7 | 1 / 0.65 | 1 / 0.5 | 1 / 0.65 | 1 / 0.5 |
| mixed | classification | 1 / 0.6 | 1 / 0.85 | 1 / 0.75 | 1 / 0.85 | 1 / 0.75 |
| mixed | regression | 1 / 0.4 | 1 / 0.4 | 1 / 0.45 | 1 / 0.4 | 1 / 0.45 |
| null | classification | NA / 0.9 | NA / 0.9 | NA / 0.9 | NA / 0.9 | NA / 0.9 |
| null | regression | NA / 1 | NA / 0.65 | NA / 1 | NA / 0.65 | NA / 1 |
| poisson | poisson | 1 / 0.5 | 1 / 0.35 | 1 / 0.65 | 1 / 0.35 | 1 / 0.65 |
| rare | classification | 0 / 1.35 | 0.2 / 1.15 | 0.15 / 1.1 | 0.2 / 1.15 | 0.15 / 1.1 |
| rare | regression | 0 / 1.15 | 1 / 0.35 | 1 / 0.5 | 1 / 0.35 | 1 / 0.5 |
| signal | classification | 1 / 0.75 | 1 / 0.75 | 1 / 0.95 | 1 / 0.75 | 1 / 0.95 |
| signal | regression | 1 / 0.75 | 1 / 0.8 | 1 / 0.8 | 1 / 0.8 | 1 / 0.8 |
| temporal | classification | 1 / 0.5 | 1 / 0.45 | 1 / 0.5 | 1 / 0.55 | 1 / 0.55 |
| temporal | regression | 1 / 0.4 | 1 / 0.5 | 1 / 0.3 | 1 / 0.45 | 1 / 0.45 |
| weak | classification | 1 / 0.6 | 1 / 0.5 | 1 / 0.65 | 1 / 0.5 | 1 / 0.65 |
| weak | regression | 1 / 0.55 | 1 / 0.8 | 1 / 0.8 | 1 / 0.8 | 1 / 0.8 |
| weighted | classification | 1 / 0.6 | 1 / 0.8 | 1 / 0.85 | 1 / 0.8 | 1 / 0.85 |
| weighted | regression | 1 / 0.85 | 1 / 0.7 | 1 / 0.9 | 1 / 0.7 | 1 / 0.9 |

## Exploratory conditions

| Scenario | Reason |
| --- | --- |
| clustered | GrootCV uses custom folds. Row exchangeability is unverified. |
| clustered | row-wise perturbations do not preserve group or time dependence |
| poisson | Non-uniform observation weights can change the effect of row shuffling. |
| temporal | GrootCV uses custom folds. Row exchangeability is unverified. |
| temporal | row-wise perturbations do not preserve group or time dependence |
| weighted | Non-uniform observation weights can change the effect of row shuffling. |
