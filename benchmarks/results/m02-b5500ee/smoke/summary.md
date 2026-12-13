# Feature selection benchmark

Profile `smoke` on ARFS source `b5500eec34defe0867b25ee7f5d0a47255552ea1`. 126 cells recorded.
CPU Intel(R) Core(TM) i5-7300U CPU @ 2.60GHz. Target 96 trees per cell. One estimator thread and up to 1 concurrent cells.

GrootCV and VariableImportance use fixed LightGBM boosting rounds. The benchmark disables their early-stopping callbacks to match fitted tree counts. The Exploratory column flags results with caveats described below.

Each cell reports the mean and 95% percentile bootstrap interval across seeds. Classification uses log loss, regression uses mean squared error, and Poisson uses exposure-weighted mean deviance. Compare losses within a scenario and task.

## Matched trees

| Scenario | Task | Method | Seeds | Exploratory | Recall | Group recall | False selections | Held-out loss | All features loss | True features loss | Seconds | Peak RSS MiB | Trees fitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed | classification | BoostAGroota | 2 |  | 1 [1, 1] | 1 [1, 1] | 0.5 [0, 1] | 0.353 [0.349, 0.356] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.289 [0.253, 0.325] | 239 [239, 239] | 96 [96, 96] |
| mixed | classification | BorutaPy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.347 [0.346, 0.349] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.308 [0.261, 0.355] | 239 [239, 239] | 96 [96, 96] |
| mixed | classification | GrootCV | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 0.5 [0, 1] | 0.351 [0.349, 0.354] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.238 [0.224, 0.251] | 240 [240, 240] | 96 [96, 96] |
| mixed | classification | Leshy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.347 [0.346, 0.349] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.415 [0.408, 0.421] | 239 [239, 240] | 96 [96, 96] |
| mixed | classification | PermutationImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 1 [0, 2] | 0.351 [0.346, 0.356] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.81 [0.779, 0.841] | 239 [239, 239] | 96 [96, 96] |
| mixed | classification | PowerShap | 2 |  | 1 [1, 1] | 1 [1, 1] | 0.5 [0, 1] | 0.351 [0.349, 0.354] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 1.63 [1.56, 1.69] | 266 [266, 267] | 96 [96, 96] |
| mixed | classification | ProbeFeatureSelection | 2 |  | 1 [1, 1] | 1 [1, 1] | 4 [4, 4] | 0.364 [0.363, 0.365] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.22 [0.194, 0.246] | 240 [240, 240] | 96 [96, 96] |
| mixed | classification | VariableImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 10 [10, 10] | 0.363 [0.357, 0.368] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.303 [0.197, 0.409] | 238 [238, 239] | 96 [96, 96] |
| mixed | regression | BoostAGroota | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.25 [1.24, 1.25] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.206 [0.184, 0.227] | 239 [238, 239] | 96 [96, 96] |
| mixed | regression | BorutaPy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.25 [1.24, 1.25] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.213 [0.199, 0.226] | 238 [238, 238] | 96 [96, 96] |
| mixed | regression | GrootCV | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1.27 [1.26, 1.28] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.216 [0.211, 0.22] | 239 [239, 239] | 96 [96, 96] |
| mixed | regression | Leshy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.25 [1.24, 1.25] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.373 [0.321, 0.425] | 239 [239, 239] | 96 [96, 96] |
| mixed | regression | PermutationImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 1.5 [1, 2] | 1.26 [1.24, 1.28] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.637 [0.578, 0.695] | 238 [238, 238] | 96 [96, 96] |
| mixed | regression | PowerShap | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.25 [1.24, 1.25] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 1.49 [1.46, 1.51] | 266 [263, 268] | 96 [96, 96] |
| mixed | regression | ProbeFeatureSelection | 2 |  | 1 [1, 1] | 1 [1, 1] | 6 [6, 6] | 1.28 [1.27, 1.3] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.18 [0.139, 0.221] | 239 [239, 239] | 96 [96, 96] |
| mixed | regression | VariableImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 8.5 [8, 9] | 1.28 [1.28, 1.29] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.177 [0.159, 0.194] | 238 [238, 238] | 96 [96, 96] |
| null | classification | BorutaPy | 2 |  | NA | NA | 0 [0, 0] | 0.696 [0.694, 0.697] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.229 [0.171, 0.287] | 239 [239, 239] | 96 [96, 96] |
| null | classification | GrootCV | 2 | Yes | NA | NA | 1 [0, 2] | 0.704 [0.697, 0.711] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.199 [0.19, 0.208] | 240 [240, 240] | 96 [96, 96] |
| null | classification | Leshy | 2 |  | NA | NA | 0.5 [0, 1] | 0.714 [0.697, 0.73] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.45 [0.376, 0.523] | 239 [239, 239] | 96 [96, 96] |
| null | classification | PermutationImportance | 2 |  | NA | NA | 2.5 [1, 4] | 0.727 [0.722, 0.732] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 1.11 [0.993, 1.24] | 238 [238, 238] | 96 [96, 96] |
| null | classification | PowerShap | 2 |  | NA | NA | 1 [0, 2] | 0.704 [0.697, 0.711] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 1.89 [1.45, 2.33] | 271 [271, 271] | 96 [96, 96] |
| null | classification | ProbeFeatureSelection | 2 |  | NA | NA | 6 [5, 7] | 0.721 [0.712, 0.729] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.379 [0.375, 0.383] | 240 [240, 240] | 96 [96, 96] |
| null | classification | VariableImportance | 2 |  | NA | NA | 12 [12, 12] | 0.741 [0.734, 0.748] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.214 [0.212, 0.216] | 238 [238, 238] | 96 [96, 96] |
| null | regression | BorutaPy | 2 |  | NA | NA | 0 [0, 0] | 1.12 [1.11, 1.14] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.254 [0.241, 0.266] | 238 [238, 238] | 96 [96, 96] |
| null | regression | GrootCV | 2 | Yes | NA | NA | 2.5 [0, 5] | 1.16 [1.14, 1.18] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.278 [0.2, 0.355] | 239 [239, 239] | 96 [96, 96] |
| null | regression | Leshy | 2 |  | NA | NA | 0 [0, 0] | 1.12 [1.11, 1.14] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.379 [0.256, 0.502] | 239 [239, 239] | 96 [96, 96] |
| null | regression | PermutationImportance | 2 |  | NA | NA | 2 [2, 2] | 1.16 [1.15, 1.17] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.529 [0.394, 0.663] | 237 [237, 237] | 96 [96, 96] |
| null | regression | PowerShap | 2 |  | NA | NA | 1 [1, 1] | 1.16 [1.14, 1.19] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 1.89 [1.88, 1.91] | 271 [271, 271] | 96 [96, 96] |
| null | regression | ProbeFeatureSelection | 2 |  | NA | NA | 1.5 [1, 2] | 1.19 [1.16, 1.22] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.326 [0.153, 0.499] | 239 [238, 239] | 96 [96, 96] |
| null | regression | VariableImportance | 2 |  | NA | NA | 12 [12, 12] | 1.18 [1.18, 1.18] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.198 [0.175, 0.222] | 237 [237, 237] | 96 [96, 96] |
| poisson | poisson | BoostAGroota | 2 |  | 1 [1, 1] | 1 [1, 1] | 0.5 [0, 1] | 0.682 [0.605, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.174 [0.17, 0.177] | 239 [238, 239] | 96 [96, 96] |
| poisson | poisson | BorutaPy | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.671 [0.584, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.234 [0.177, 0.291] | 238 [238, 238] | 96 [96, 96] |
| poisson | poisson | GrootCV | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.671 [0.584, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.251 [0.195, 0.307] | 239 [239, 239] | 96 [96, 96] |
| poisson | poisson | Leshy | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.683 [0.605, 0.761] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.396 [0.367, 0.424] | 239 [239, 239] | 96 [96, 96] |
| poisson | poisson | PermutationImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 0.5 [0, 1] | 0.673 [0.587, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.38 [0.363, 0.397] | 237 [237, 237] | 96 [96, 96] |
| poisson | poisson | PowerShap | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.671 [0.584, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 1.23 [1.2, 1.25] | 266 [266, 266] | 96 [96, 96] |
| poisson | poisson | ProbeFeatureSelection | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 4.5 [0, 9] | 0.692 [0.626, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.171 [0.14, 0.202] | 239 [239, 240] | 96 [96, 96] |
| poisson | poisson | VariableImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 9 [9, 9] | 0.71 [0.634, 0.786] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.21 [0.201, 0.22] | 238 [237, 238] | 96 [96, 96] |
| signal | classification | BoostAGroota | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.267 [0.212, 0.322] | 239 [239, 239] | 96 [96, 96] |
| signal | classification | BorutaPy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.235 [0.203, 0.266] | 239 [238, 239] | 96 [96, 96] |
| signal | classification | GrootCV | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.285 [0.24, 0.33] | 239 [239, 240] | 96 [96, 96] |
| signal | classification | Leshy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.562 [0.36, 0.765] | 239 [239, 239] | 96 [96, 96] |
| signal | classification | PermutationImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 1 [0, 2] | 0.325 [0.318, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.947 [0.811, 1.08] | 238 [237, 238] | 96 [96, 96] |
| signal | classification | PowerShap | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 1.52 [1.38, 1.66] | 269 [269, 269] | 96 [96, 96] |
| signal | classification | ProbeFeatureSelection | 2 |  | 1 [1, 1] | 1 [1, 1] | 1.5 [0, 3] | 0.327 [0.316, 0.337] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.219 [0.194, 0.244] | 240 [239, 240] | 96 [96, 96] |
| signal | classification | VariableImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 9 [9, 9] | 0.329 [0.324, 0.334] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.21 [0.203, 0.218] | 238 [238, 238] | 96 [96, 96] |
| signal | regression | BoostAGroota | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.46 [1.38, 1.55] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.347 [0.204, 0.49] | 239 [239, 239] | 96 [96, 96] |
| signal | regression | BorutaPy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.46 [1.38, 1.55] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.249 [0.228, 0.27] | 238 [238, 239] | 96 [96, 96] |
| signal | regression | GrootCV | 2 | Yes | 1 [1, 1] | 1 [1, 1] | 2.5 [2, 3] | 1.49 [1.4, 1.57] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.232 [0.214, 0.251] | 239 [239, 240] | 96 [96, 96] |
| signal | regression | Leshy | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.46 [1.38, 1.55] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.613 [0.561, 0.666] | 239 [239, 239] | 96 [96, 96] |
| signal | regression | PermutationImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 1.5 [1, 2] | 1.47 [1.38, 1.56] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.459 [0.429, 0.489] | 237 [237, 237] | 96 [96, 96] |
| signal | regression | PowerShap | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.46 [1.38, 1.55] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 2.29 [1.91, 2.67] | 269 [268, 270] | 96 [96, 96] |
| signal | regression | ProbeFeatureSelection | 2 |  | 1 [1, 1] | 1 [1, 1] | 6 [5, 7] | 1.49 [1.41, 1.57] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.316 [0.265, 0.367] | 239 [239, 239] | 96 [96, 96] |
| signal | regression | VariableImportance | 2 |  | 1 [1, 1] | 1 [1, 1] | 8 [8, 8] | 1.49 [1.41, 1.57] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.216 [0.205, 0.228] | 237 [237, 237] | 96 [96, 96] |

## Unmatched

| Scenario | Task | Method | Seeds | Exploratory | Recall | Group recall | False selections | Held-out loss | All features loss | True features loss | Seconds | Peak RSS MiB | Trees fitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| null | classification | BoostAGroota | 2 |  | NA | NA | 0.5 [0, 1] | 0.714 [0.697, 0.73] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 0.163 [0.128, 0.198] | 239 [239, 239] | 72 [48, 96] |
| null | regression | BoostAGroota | 2 |  | NA | NA | 0 [0, 0] | 1.12 [1.11, 1.14] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 0.221 [0.118, 0.325] | 239 [239, 239] | 72 [48, 96] |

## Fixed budget

| Scenario | Task | Method | Seeds | Exploratory | Recall | Group recall | False selections | Held-out loss | All features loss | True features loss | Seconds | Peak RSS MiB | Trees fitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed | classification | MRMR | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.347 [0.346, 0.349] | 0.363 [0.357, 0.368] | 0.347 [0.346, 0.349] | 0.0475 [0.041, 0.054] | 234 [233, 234] | 0 [0, 0] |
| mixed | regression | MRMR | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.25 [1.24, 1.25] | 1.28 [1.28, 1.28] | 1.25 [1.24, 1.25] | 0.0305 [0.0297, 0.0313] | 233 [233, 234] | 0 [0, 0] |
| null | classification | MRMR | 2 |  | NA | NA | 0 [0, 0] | 0.696 [0.694, 0.697] | 0.741 [0.734, 0.748] | 0.696 [0.694, 0.697] | 3.86e-06 [3.68e-06, 4.04e-06] | 233 [232, 233] | 0 [0, 0] |
| null | regression | MRMR | 2 |  | NA | NA | 0 [0, 0] | 1.12 [1.11, 1.14] | 1.18 [1.18, 1.18] | 1.12 [1.11, 1.14] | 3.48e-06 [3.44e-06, 3.53e-06] | 232 [232, 232] | 0 [0, 0] |
| poisson | poisson | MRMR | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.671 [0.584, 0.759] | 0.707 [0.634, 0.78] | 0.671 [0.584, 0.759] | 0.0339 [0.0269, 0.0409] | 233 [233, 233] | 0 [0, 0] |
| signal | classification | MRMR | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0.324 [0.316, 0.332] | 0.328 [0.32, 0.336] | 0.324 [0.316, 0.332] | 0.0293 [0.0279, 0.0307] | 233 [233, 233] | 0 [0, 0] |
| signal | regression | MRMR | 2 |  | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 1.46 [1.38, 1.55] | 1.49 [1.41, 1.57] | 1.46 [1.38, 1.55] | 0.0569 [0.0544, 0.0593] | 233 [233, 233] | 0 [0, 0] |

## Exploratory results

- mixed, GrootCV — GrootCV uses custom folds. Row exchangeability is unverified.
- null, GrootCV — GrootCV uses custom folds. Row exchangeability is unverified.
- poisson, BorutaPy — selector does not consume observation weights
- poisson, GrootCV — GrootCV uses custom folds. Row exchangeability is unverified.
- poisson, GrootCV — Non-uniform observation weights can change the effect of row shuffling.
- poisson, Leshy — Non-uniform observation weights can change the effect of row shuffling.
- poisson, PowerShap — selector does not consume observation weights
- poisson, ProbeFeatureSelection — selector does not consume observation weights
- signal, GrootCV — GrootCV uses custom folds. Row exchangeability is unverified.

## Null runs with a selection

| Panel | Scenario | Task | Method | Runs with a selection | Runs | Share |
| --- | --- | --- | --- | --- | --- | --- |
| Established | null | classification | BoostAGroota | 1 | 2 | 50.0% |
| Established | null | classification | BorutaPy | 0 | 2 | 0.0% |
| Established | null | classification | GrootCV | 1 | 2 | 50.0% |
| Established | null | classification | Leshy | 1 | 2 | 50.0% |
| Established | null | classification | MRMR | 0 | 2 | 0.0% |
| Established | null | classification | PermutationImportance | 2 | 2 | 100.0% |
| Established | null | classification | PowerShap | 1 | 2 | 50.0% |
| Established | null | classification | ProbeFeatureSelection | 2 | 2 | 100.0% |
| Established | null | classification | VariableImportance | 2 | 2 | 100.0% |
| Established | null | regression | BoostAGroota | 0 | 2 | 0.0% |
| Established | null | regression | BorutaPy | 0 | 2 | 0.0% |
| Established | null | regression | GrootCV | 1 | 2 | 50.0% |
| Established | null | regression | Leshy | 0 | 2 | 0.0% |
| Established | null | regression | MRMR | 0 | 2 | 0.0% |
| Established | null | regression | PermutationImportance | 2 | 2 | 100.0% |
| Established | null | regression | PowerShap | 2 | 2 | 100.0% |
| Established | null | regression | ProbeFeatureSelection | 2 | 2 | 100.0% |
| Established | null | regression | VariableImportance | 2 | 2 | 100.0% |
