# Shadow selection decisions

ARFS source `b5500eec34defe0867b25ee7f5d0a47255552ea1`. 4720 recorded fits across seeds 100–119.
Report SHA-256 `bc37ceeff97c213f6bd95f8f3096bea3f21f04f3b921509045b7682ab7de20e8`.
Evaluator SHA-256 `0a04668dd5a9b831f13746e0416817c0fe2a3858f43d679b6d751fd7744539cb`.

**R1 recommendation** Retain GrootCV (inconclusive comparison).

Each interval is paired by scenario, task and seed. Scenario-task differences are averaged within each seed before bootstrapping. Differences are Leshy minus GrootCV. Loss differences are divided by the common all-feature loss for each fit.

| Panel | Decision | Recall | False features | Normalized loss | Serial seconds |
| --- | --- | --- | --- | --- | --- |
| 96 | unmatched | NA | NA | NA | NA |
| 192 | unmatched | NA | NA | NA | NA |
| defaults | GrootCV | 0.0476 [0.0476, 0.0476] | 0.346 [0.17, 0.496] | NA | NA |

## R2 BoostAGroota

Keep BoostAGroota (R1 inconclusive).


## Singleton recall beside a large noise group

Differences are grouped minus individual at 192 trees. The lower bound must reach −0.05.

| Method | Paired interval | Decision |
| --- | --- | --- |
| Leshy | NA | Inconclusive |
| GrootCV | 0 [0, 0] | Pass |

## Unmatched or missing cohorts

- 192 / clustered / classification / Leshy
- 192 / clustered / regression / Leshy
- 192 / correlated / classification / Leshy
- 192 / correlated / regression / Leshy
- 192 / high_cardinality_noise / classification / Leshy
- 192 / high_cardinality_noise / regression / Leshy
- 192 / mixed / regression / Leshy
- 192 / poisson / poisson / Leshy
- 192 / signal / regression / Leshy
- 192 / temporal / regression / Leshy
- 192 / weighted / regression / Leshy
- 96 / clustered / classification / Leshy
- 96 / clustered / regression / Leshy
- 96 / correlated / classification / Leshy
- 96 / correlated / regression / Leshy
- 96 / high_cardinality_noise / classification / Leshy
- 96 / high_cardinality_noise / regression / Leshy
- 96 / interaction / regression / Leshy
- 96 / mixed / classification / Leshy
- 96 / mixed / regression / Leshy
- 96 / poisson / poisson / Leshy
- 96 / signal / classification / Leshy
- 96 / signal / regression / Leshy
- 96 / temporal / classification / Leshy
- 96 / temporal / regression / Leshy
- 96 / weak / classification / Leshy
- 96 / weak / regression / Leshy
- 96 / weighted / classification / Leshy
- 96 / weighted / regression / Leshy
- group_features / group_singletons / regression / Leshy
- groups / group_singletons / classification / Leshy
- groups / group_singletons / regression / Leshy

## Scenario and method results

Grouped permutation takes the same number of ranked groups as the named SHAP fit. Its runtime includes repeated validation scoring. Held-out losses use task-specific units.

| Panel | Scenario | Task | Method | Seeds | Exploratory | Feature recall | Group recall | Singleton recall | False features | False groups | Loss | Seconds | Peak MiB | Trees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 192 | clustered | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.55, 1.25] | NA | 0.343 [0.334, 0.353] | 0.648 [0.605, 0.695] | 238 [238, 239] | 192 [192, 192] |
| 192 | clustered | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.5, 1.55] | NA | 0.343 [0.334, 0.353] | 0.714 [0.666, 0.764] | 239 [239, 240] | 192 [192, 192] |
| 192 | clustered | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.2, 0.6] | NA | 0.342 [0.333, 0.352] | 0.828 [0.77, 0.885] | 239 [239, 239] | 189 [182, 192] |
| 192 | clustered | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.4, 1.15] | NA | 1.48 [1.44, 1.52] | 0.576 [0.523, 0.631] | 238 [238, 238] | 192 [192, 192] |
| 192 | clustered | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.2, 1.25] | NA | 1.48 [1.43, 1.51] | 0.704 [0.653, 0.754] | 239 [239, 239] | 192 [192, 192] |
| 192 | clustered | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.48 [1.43, 1.51] | 0.607 [0.558, 0.664] | 239 [239, 239] | 128 [128, 128] |
| 192 | clustered_noise | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.3, 1.35] | NA | 0.342 [0.333, 0.352] | 0.535 [0.509, 0.564] | 238 [238, 238] | 192 [192, 192] |
| 192 | clustered_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.45, 1.5] | NA | 0.342 [0.333, 0.353] | 0.624 [0.596, 0.656] | 239 [239, 239] | 192 [192, 192] |
| 192 | clustered_noise | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.35, 1] | NA | 0.342 [0.332, 0.352] | 0.689 [0.645, 0.736] | 239 [239, 239] | 186 [176, 192] |
| 192 | clustered_noise | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.4] | NA | 1.48 [1.44, 1.52] | 0.593 [0.55, 0.642] | 238 [238, 238] | 192 [192, 192] |
| 192 | clustered_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.3 [0.9, 1.7] | NA | 1.48 [1.44, 1.52] | 0.681 [0.653, 0.712] | 239 [239, 239] | 192 [192, 192] |
| 192 | clustered_noise | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.48 [1.43, 1.51] | 0.572 [0.515, 0.636] | 238 [238, 238] | 128 [128, 128] |
| 192 | correlated | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.3, 1.1] | NA | 0.337 [0.329, 0.346] | 0.846 [0.684, 1.03] | 240 [240, 240] | 192 [192, 192] |
| 192 | correlated | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.2, 1.1] | NA | 0.337 [0.329, 0.346] | 0.813 [0.718, 0.915] | 241 [241, 241] | 192 [192, 192] |
| 192 | correlated | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.2 [0.05, 0.4] | NA | 0.337 [0.329, 0.346] | 0.936 [0.825, 1.05] | 240 [240, 240] | 182 [173, 192] |
| 192 | correlated | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.7] | NA | 1.23 [1.2, 1.27] | 0.818 [0.669, 0.987] | 240 [240, 240] | 192 [192, 192] |
| 192 | correlated | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.15, 0.55] | NA | 1.23 [1.2, 1.27] | 0.992 [0.803, 1.21] | 241 [241, 241] | 192 [192, 192] |
| 192 | correlated | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.23 [1.2, 1.27] | 0.85 [0.71, 1.01] | 240 [240, 240] | 128 [128, 128] |
| 192 | high_cardinality_noise | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.55, 1.55] | NA | 0.328 [0.318, 0.336] | 0.67 [0.596, 0.751] | 241 [241, 241] | 192 [192, 192] |
| 192 | high_cardinality_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.05 [0.55, 1.65] | NA | 0.328 [0.318, 0.337] | 0.758 [0.676, 0.86] | 242 [242, 242] | 192 [192, 192] |
| 192 | high_cardinality_noise | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.05, 0.5] | NA | 0.327 [0.317, 0.335] | 0.902 [0.756, 1.09] | 242 [241, 242] | 186 [176, 192] |
| 192 | high_cardinality_noise | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.5, 1] | NA | 1.22 [1.19, 1.25] | 0.595 [0.51, 0.71] | 241 [241, 241] | 192 [192, 192] |
| 192 | high_cardinality_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.55 [0.2, 0.9] | NA | 1.22 [1.19, 1.25] | 0.842 [0.732, 0.959] | 242 [242, 242] | 192 [192, 192] |
| 192 | high_cardinality_noise | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.727 [0.628, 0.842] | 241 [241, 241] | 128 [128, 128] |
| 192 | interaction | classification | BoostAGroota | 20 |  | 0.85 [0.7, 1] | 0.85 [0.7, 1] | NA | 1.05 [0.55, 1.5] | NA | 0.554 [0.525, 0.586] | 0.721 [0.605, 0.859] | 240 [240, 240] | 192 [192, 192] |
| 192 | interaction | classification | GrootCV | 20 | Yes | 0.9 [0.75, 1] | 0.9 [0.75, 1] | NA | 0.55 [0.25, 0.9] | NA | 0.531 [0.507, 0.563] | 0.77 [0.668, 0.88] | 241 [241, 241] | 192 [192, 192] |
| 192 | interaction | classification | Leshy | 20 |  | 0.275 [0.1, 0.45] | 0.275 [0.1, 0.45] | NA | 0.45 [0.15, 0.8] | NA | 0.66 [0.623, 0.691] | 1.21 [0.958, 1.49] | 240 [240, 240] | 192 [192, 192] |
| 192 | interaction | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.4, 1.3] | NA | 3.11 [2.73, 3.59] | 0.574 [0.525, 0.633] | 239 [239, 239] | 192 [192, 192] |
| 192 | interaction | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.45] | NA | 2.91 [2.66, 3.22] | 0.774 [0.697, 0.855] | 241 [241, 241] | 192 [192, 192] |
| 192 | interaction | regression | Leshy | 20 |  | 0.975 [0.925, 1] | 0.975 [0.925, 1] | NA | 0.65 [0.35, 0.95] | NA | 3.47 [2.82, 4.5] | 0.794 [0.73, 0.867] | 240 [240, 240] | 192 [192, 192] |
| 192 | mixed | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.4, 0.9] | NA | 0.33 [0.32, 0.34] | 0.663 [0.553, 0.839] | 240 [240, 240] | 192 [192, 192] |
| 192 | mixed | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.35, 0.95] | NA | 0.329 [0.32, 0.34] | 0.774 [0.665, 0.936] | 241 [241, 241] | 192 [192, 192] |
| 192 | mixed | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.5 [0.15, 0.95] | NA | 0.328 [0.318, 0.339] | 0.874 [0.77, 1.02] | 241 [240, 241] | 192 [192, 192] |
| 192 | mixed | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.15, 0.55] | NA | 1.07 [1.04, 1.1] | 0.698 [0.583, 0.826] | 240 [240, 240] | 192 [192, 192] |
| 192 | mixed | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.15, 0.55] | NA | 1.07 [1.04, 1.1] | 0.919 [0.702, 1.18] | 241 [241, 241] | 192 [192, 192] |
| 192 | mixed | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.07 [1.04, 1.1] | 0.742 [0.642, 0.857] | 240 [240, 240] | 128 [128, 128] |
| 192 | null | classification | BoostAGroota | 20 |  | NA | NA | NA | 0.75 [0.3, 1.3] | NA | 0.697 [0.694, 0.7] | 0.902 [0.735, 1.09] | 240 [240, 240] | 192 [192, 192] |
| 192 | null | classification | GrootCV | 20 | Yes | NA | NA | NA | 1.05 [0.45, 1.85] | NA | 0.697 [0.695, 0.699] | 0.796 [0.698, 0.924] | 241 [241, 241] | 192 [192, 192] |
| 192 | null | classification | Leshy | 20 |  | NA | NA | NA | 0.45 [0.2, 0.7] | NA | 0.696 [0.694, 0.699] | 1.22 [0.995, 1.48] | 240 [240, 240] | 192 [192, 192] |
| 192 | null | regression | BoostAGroota | 20 |  | NA | NA | NA | 1 [0.6, 1.4] | NA | 1.01 [0.991, 1.04] | 0.682 [0.595, 0.78] | 239 [239, 239] | 192 [192, 192] |
| 192 | null | regression | GrootCV | 20 | Yes | NA | NA | NA | 0.45 [0.15, 0.8] | NA | 1.01 [0.984, 1.03] | 0.799 [0.684, 0.938] | 241 [241, 241] | 192 [192, 192] |
| 192 | null | regression | Leshy | 20 |  | NA | NA | NA | 0.6 [0.3, 0.9] | NA | 1.01 [0.984, 1.04] | 0.807 [0.673, 0.974] | 240 [240, 240] | 192 [192, 192] |
| 192 | poisson | poisson | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.3, 1.3] | NA | 0.675 [0.661, 0.69] | 0.584 [0.533, 0.633] | 238 [238, 238] | 192 [192, 192] |
| 192 | poisson | poisson | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.45, 1.55] | NA | 0.675 [0.661, 0.689] | 0.709 [0.655, 0.769] | 239 [239, 239] | 192 [192, 192] |
| 192 | poisson | poisson | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.05, 0.45] | NA | 0.675 [0.66, 0.689] | 0.66 [0.609, 0.717] | 239 [239, 239] | 170 [157, 182] |
| 192 | rare | classification | BoostAGroota | 20 |  | 0.35 [0.15, 0.55] | 0.35 [0.15, 0.55] | NA | 1.45 [0.8, 2.15] | NA | 0.583 [0.574, 0.591] | 0.557 [0.514, 0.61] | 238 [238, 239] | 192 [192, 192] |
| 192 | rare | classification | GrootCV | 20 | Yes | 0 [0, 0] | 0 [0, 0] | NA | 1.4 [0.8, 2.15] | NA | 0.588 [0.58, 0.595] | 0.664 [0.618, 0.712] | 240 [240, 240] | 192 [192, 192] |
| 192 | rare | classification | Leshy | 20 |  | 0.2 [0.05, 0.4] | 0.2 [0.05, 0.4] | NA | 0.85 [0.5, 1.25] | NA | 0.586 [0.576, 0.594] | 0.762 [0.701, 0.831] | 239 [239, 239] | 192 [192, 192] |
| 192 | rare | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.5, 1.6] | NA | 1.01 [0.988, 1.03] | 0.524 [0.49, 0.564] | 238 [238, 239] | 192 [192, 192] |
| 192 | rare | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.35, 1.45] | NA | 1.01 [0.986, 1.03] | 0.674 [0.63, 0.723] | 240 [239, 240] | 192 [192, 192] |
| 192 | rare | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.5, 1.2] | NA | 1.01 [0.989, 1.04] | 0.666 [0.612, 0.728] | 239 [239, 239] | 192 [192, 192] |
| 192 | signal | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.3, 0.95] | NA | 0.331 [0.324, 0.339] | 0.681 [0.584, 0.803] | 240 [240, 240] | 192 [192, 192] |
| 192 | signal | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.4, 1.15] | NA | 0.331 [0.324, 0.339] | 0.83 [0.708, 1] | 241 [241, 241] | 192 [192, 192] |
| 192 | signal | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.15, 0.55] | NA | 0.331 [0.323, 0.339] | 0.845 [0.749, 0.946] | 240 [240, 240] | 192 [192, 192] |
| 192 | signal | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.65, 1.3] | NA | 1.22 [1.19, 1.25] | 0.658 [0.531, 0.833] | 239 [239, 239] | 192 [192, 192] |
| 192 | signal | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.65] | NA | 1.22 [1.19, 1.25] | 0.84 [0.691, 1.02] | 241 [241, 241] | 192 [192, 192] |
| 192 | signal | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.623 [0.539, 0.724] | 240 [240, 240] | 128 [128, 128] |
| 192 | temporal | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.5 [0.15, 0.95] | NA | 0.346 [0.338, 0.353] | 0.689 [0.625, 0.767] | 238 [238, 238] | 192 [192, 192] |
| 192 | temporal | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.4, 1.45] | NA | 0.346 [0.339, 0.354] | 0.725 [0.646, 0.805] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.5 [0.25, 0.8] | NA | 0.346 [0.338, 0.353] | 0.901 [0.832, 0.986] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.7] | NA | 3.02 [2.85, 3.21] | 0.583 [0.537, 0.633] | 238 [238, 238] | 192 [192, 192] |
| 192 | temporal | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.4, 1.25] | NA | 3.02 [2.85, 3.21] | 0.611 [0.562, 0.663] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 3.02 [2.84, 3.21] | 0.531 [0.498, 0.568] | 239 [239, 239] | 128 [128, 128] |
| 192 | temporal_noise | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.45] | NA | 0.352 [0.345, 0.36] | 0.542 [0.507, 0.588] | 238 [238, 238] | 192 [192, 192] |
| 192 | temporal_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.25, 1.35] | NA | 0.351 [0.344, 0.359] | 0.537 [0.516, 0.563] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal_noise | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.2, 0.6] | NA | 0.351 [0.344, 0.359] | 0.673 [0.647, 0.702] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal_noise | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.7 [0.3, 1.15] | NA | 3.02 [2.85, 3.21] | 0.486 [0.466, 0.515] | 238 [238, 238] | 192 [192, 192] |
| 192 | temporal_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.3 [0.75, 1.9] | NA | 3.03 [2.85, 3.22] | 0.502 [0.482, 0.527] | 239 [239, 239] | 192 [192, 192] |
| 192 | temporal_noise | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 3.02 [2.84, 3.21] | 0.468 [0.453, 0.484] | 238 [238, 238] | 128 [128, 128] |
| 192 | weak | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.25, 1.1] | NA | 0.638 [0.633, 0.643] | 0.666 [0.6, 0.738] | 240 [240, 240] | 192 [192, 192] |
| 192 | weak | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.35, 1.2] | NA | 0.639 [0.634, 0.643] | 0.956 [0.773, 1.18] | 241 [241, 241] | 192 [192, 192] |
| 192 | weak | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.15, 1.15] | NA | 0.639 [0.634, 0.643] | 1 [0.87, 1.14] | 240 [240, 240] | 192 [192, 192] |
| 192 | weak | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.4, 1.4] | NA | 1.04 [1.02, 1.06] | 0.71 [0.611, 0.823] | 239 [239, 239] | 192 [192, 192] |
| 192 | weak | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.7] | NA | 1.04 [1.01, 1.06] | 0.844 [0.75, 0.952] | 241 [241, 241] | 192 [192, 192] |
| 192 | weak | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.55 [0.3, 0.85] | NA | 1.04 [1.01, 1.06] | 0.791 [0.68, 0.977] | 240 [240, 240] | 192 [192, 192] |
| 192 | weighted | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.55 [0.25, 0.95] | NA | 0.334 [0.324, 0.344] | 0.642 [0.56, 0.737] | 238 [238, 239] | 192 [192, 192] |
| 192 | weighted | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.55, 1.5] | NA | 0.334 [0.325, 0.344] | 0.713 [0.654, 0.779] | 240 [240, 240] | 192 [192, 192] |
| 192 | weighted | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.05, 0.45] | NA | 0.333 [0.324, 0.344] | 0.87 [0.797, 0.951] | 239 [239, 239] | 192 [192, 192] |
| 192 | weighted | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.15, 1.25] | NA | 1.2 [1.17, 1.24] | 0.684 [0.552, 0.866] | 235 [229, 238] | 192 [192, 192] |
| 192 | weighted | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.7 [0.3, 1.15] | NA | 1.2 [1.17, 1.24] | 0.901 [0.708, 1.13] | 239 [237, 240] | 192 [192, 192] |
| 192 | weighted | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.2 [1.17, 1.24] | 0.659 [0.534, 0.806] | 236 [230, 239] | 128 [128, 128] |
| 96 | clustered | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.35, 1.15] | NA | 0.342 [0.334, 0.352] | 0.825 [0.673, 0.99] | 240 [240, 240] | 96 [96, 96] |
| 96 | clustered | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.45, 1.1] | NA | 0.343 [0.334, 0.353] | 0.855 [0.727, 1] | 240 [240, 241] | 96 [96, 96] |
| 96 | clustered | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.15 [0, 0.3] | NA | 0.342 [0.333, 0.352] | 0.977 [0.756, 1.23] | 240 [240, 240] | 72 [67.2, 78.4] |
| 96 | clustered | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.05 [0, 0.15] | NA | 1.48 [1.43, 1.51] | 0.544 [0.464, 0.626] | 239 [239, 239] | 96 [96, 96] |
| 96 | clustered | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.05 [0, 0.15] | NA | 1.48 [1.43, 1.51] | 0.63 [0.529, 0.744] | 240 [240, 240] | 96 [96, 96] |
| 96 | clustered | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.48 [1.43, 1.51] | 0.584 [0.482, 0.705] | 240 [240, 240] | 64 [64, 64] |
| 96 | clustered_noise | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.3, 0.9] | NA | 0.342 [0.333, 0.352] | 0.448 [0.377, 0.532] | 240 [240, 240] | 96 [96, 96] |
| 96 | clustered_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.2, 0.6] | NA | 0.342 [0.333, 0.352] | 0.435 [0.392, 0.48] | 241 [240, 241] | 96 [96, 96] |
| 96 | clustered_noise | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.15, 0.55] | NA | 0.341 [0.332, 0.352] | 0.561 [0.48, 0.654] | 240 [240, 240] | 70.4 [65.6, 76.8] |
| 96 | clustered_noise | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.05 [0, 0.15] | NA | 1.48 [1.43, 1.51] | 0.421 [0.37, 0.482] | 240 [240, 240] | 96 [96, 96] |
| 96 | clustered_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.2 [0, 0.5] | NA | 1.48 [1.44, 1.52] | 0.494 [0.423, 0.572] | 240 [240, 240] | 96 [96, 96] |
| 96 | clustered_noise | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.48 [1.43, 1.51] | 0.523 [0.455, 0.607] | 240 [240, 240] | 64 [64, 64] |
| 96 | correlated | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.1 [0.6, 1.65] | NA | 0.338 [0.33, 0.346] | 0.686 [0.552, 0.842] | 240 [240, 240] | 96 [96, 96] |
| 96 | correlated | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.3, 1.1] | NA | 0.337 [0.329, 0.346] | 0.62 [0.453, 0.835] | 241 [241, 241] | 96 [96, 96] |
| 96 | correlated | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.05 [0, 0.15] | NA | 0.337 [0.329, 0.346] | 0.659 [0.54, 0.803] | 240 [240, 241] | 68.8 [64, 73.6] |
| 96 | correlated | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.23 [1.2, 1.27] | 0.688 [0.545, 0.845] | 240 [240, 240] | 96 [96, 96] |
| 96 | correlated | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.0988, 0.45] | NA | 1.23 [1.2, 1.27] | 0.725 [0.551, 0.914] | 241 [241, 241] | 96 [96, 96] |
| 96 | correlated | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.23 [1.2, 1.27] | 0.68 [0.545, 0.825] | 240 [240, 240] | 64 [64, 64] |
| 96 | high_cardinality_noise | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.55, 1.25] | NA | 0.327 [0.318, 0.336] | 0.729 [0.582, 0.89] | 241 [241, 241] | 96 [96, 96] |
| 96 | high_cardinality_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.1 [0.65, 1.65] | NA | 0.327 [0.317, 0.337] | 0.823 [0.671, 0.982] | 242 [242, 242] | 96 [96, 96] |
| 96 | high_cardinality_noise | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 0.327 [0.317, 0.335] | 0.716 [0.605, 0.856] | 242 [242, 242] | 65.6 [64, 68.8] |
| 96 | high_cardinality_noise | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.604 [0.487, 0.729] | 241 [241, 241] | 96 [96, 96] |
| 96 | high_cardinality_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 1.22 [1.19, 1.25] | 0.59 [0.467, 0.747] | 241 [241, 241] | 96 [96, 96] |
| 96 | high_cardinality_noise | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.67 [0.561, 0.798] | 242 [242, 242] | 64 [64, 64] |
| 96 | interaction | classification | BoostAGroota | 20 |  | 0.5 [0.3, 0.7] | 0.5 [0.3, 0.7] | NA | 0.8 [0.4, 1.25] | NA | 0.604 [0.562, 0.646] | 0.512 [0.449, 0.581] | 240 [239, 240] | 96 [96, 96] |
| 96 | interaction | classification | GrootCV | 20 | Yes | 0.7 [0.525, 0.85] | 0.7 [0.525, 0.85] | NA | 0.8 [0.4, 1.3] | NA | 0.595 [0.555, 0.636] | 0.496 [0.431, 0.566] | 240 [240, 241] | 96 [96, 96] |
| 96 | interaction | classification | Leshy | 20 |  | 0.15 [0.025, 0.3] | 0.15 [0.025, 0.3] | NA | 0.55 [0.2, 0.9] | NA | 0.681 [0.654, 0.7] | 0.722 [0.639, 0.813] | 240 [240, 240] | 96 [96, 96] |
| 96 | interaction | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.5, 1.4] | NA | 3.13 [2.75, 3.6] | 0.435 [0.367, 0.523] | 239 [239, 239] | 96 [96, 96] |
| 96 | interaction | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.4, 1.45] | NA | 2.96 [2.63, 3.32] | 0.605 [0.475, 0.77] | 240 [240, 241] | 96 [96, 96] |
| 96 | interaction | regression | Leshy | 20 |  | 0.925 [0.85, 1] | 0.925 [0.85, 1] | NA | 0.65 [0.3, 1] | NA | 4.22 [3.1, 5.57] | 0.627 [0.507, 0.813] | 240 [240, 240] | 92.8 [88, 96] |
| 96 | mixed | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.15 [0.65, 1.7] | NA | 0.33 [0.32, 0.34] | 0.574 [0.476, 0.68] | 241 [241, 241] | 96 [96, 96] |
| 96 | mixed | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.4, 1.15] | NA | 0.33 [0.32, 0.34] | 0.732 [0.584, 0.882] | 241 [241, 241] | 96 [96, 96] |
| 96 | mixed | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.65] | NA | 0.327 [0.318, 0.338] | 0.808 [0.67, 0.961] | 241 [241, 241] | 78.4 [72, 84.8] |
| 96 | mixed | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 1.07 [1.04, 1.1] | 0.713 [0.565, 0.868] | 240 [240, 240] | 96 [96, 96] |
| 96 | mixed | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.45 [0.25, 0.65] | NA | 1.07 [1.05, 1.11] | 0.51 [0.433, 0.596] | 241 [241, 241] | 96 [96, 96] |
| 96 | mixed | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.07 [1.04, 1.1] | 0.642 [0.559, 0.734] | 241 [241, 241] | 64 [64, 64] |
| 96 | null | classification | BoostAGroota | 20 |  | NA | NA | NA | 0.75 [0.3, 1.3] | NA | 0.697 [0.695, 0.7] | 0.492 [0.421, 0.569] | 241 [240, 241] | 96 [96, 96] |
| 96 | null | classification | GrootCV | 20 | Yes | NA | NA | NA | 1.3 [0.7, 2] | NA | 0.698 [0.696, 0.7] | 0.615 [0.521, 0.724] | 241 [241, 242] | 96 [96, 96] |
| 96 | null | classification | Leshy | 20 |  | NA | NA | NA | 0.55 [0.25, 0.85] | NA | 0.696 [0.694, 0.699] | 0.784 [0.672, 0.949] | 241 [241, 241] | 96 [96, 96] |
| 96 | null | regression | BoostAGroota | 20 |  | NA | NA | NA | 1 [0.55, 1.5] | NA | 1.01 [0.991, 1.04] | 0.47 [0.376, 0.585] | 239 [239, 239] | 96 [96, 96] |
| 96 | null | regression | GrootCV | 20 | Yes | NA | NA | NA | 0.75 [0.3, 1.25] | NA | 1.01 [0.984, 1.03] | 0.439 [0.393, 0.484] | 240 [240, 241] | 96 [96, 96] |
| 96 | null | regression | Leshy | 20 |  | NA | NA | NA | 0.6 [0.35, 0.85] | NA | 1.01 [0.987, 1.04] | 0.603 [0.555, 0.655] | 240 [239, 240] | 96 [96, 96] |
| 96 | poisson | poisson | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.25, 1.15] | NA | 0.675 [0.661, 0.69] | 0.53 [0.47, 0.589] | 239 [239, 239] | 96 [96, 96] |
| 96 | poisson | poisson | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.35, 1.2] | NA | 0.675 [0.661, 0.689] | 0.647 [0.551, 0.746] | 240 [240, 240] | 96 [96, 96] |
| 96 | poisson | poisson | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.15 [0, 0.3] | NA | 0.675 [0.66, 0.689] | 0.66 [0.535, 0.808] | 240 [240, 240] | 70.4 [65.6, 76.8] |
| 96 | rare | classification | BoostAGroota | 20 |  | 0.5 [0.3, 0.701] | 0.5 [0.3, 0.701] | NA | 1.35 [0.75, 2] | NA | 0.58 [0.57, 0.588] | 0.401 [0.362, 0.444] | 240 [240, 240] | 96 [96, 96] |
| 96 | rare | classification | GrootCV | 20 | Yes | 0.15 [0, 0.3] | 0.15 [0, 0.3] | NA | 1.3 [0.65, 2.05] | NA | 0.585 [0.578, 0.593] | 0.414 [0.36, 0.471] | 241 [240, 241] | 96 [96, 96] |
| 96 | rare | classification | Leshy | 20 |  | 0.65 [0.45, 0.85] | 0.65 [0.45, 0.85] | NA | 0.9 [0.55, 1.3] | NA | 0.579 [0.569, 0.588] | 0.689 [0.623, 0.759] | 240 [240, 240] | 96 [96, 96] |
| 96 | rare | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.45, 1.3] | NA | 1.01 [0.987, 1.03] | 0.379 [0.326, 0.455] | 240 [239, 240] | 96 [96, 96] |
| 96 | rare | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.5, 1.55] | NA | 1.01 [0.986, 1.03] | 0.446 [0.398, 0.502] | 240 [240, 240] | 96 [96, 96] |
| 96 | rare | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.45, 1.1] | NA | 1.01 [0.988, 1.04] | 0.604 [0.52, 0.7] | 240 [240, 240] | 96 [96, 96] |
| 96 | signal | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.55, 1.5] | NA | 0.331 [0.324, 0.339] | 0.542 [0.473, 0.624] | 240 [240, 241] | 96 [96, 96] |
| 96 | signal | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.5, 1.2] | NA | 0.332 [0.323, 0.339] | 0.559 [0.488, 0.63] | 241 [241, 242] | 96 [96, 96] |
| 96 | signal | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.2 [0, 0.45] | NA | 0.331 [0.323, 0.339] | 0.622 [0.513, 0.743] | 241 [241, 241] | 70.4 [65.6, 76.8] |
| 96 | signal | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.411 [0.353, 0.483] | 240 [240, 240] | 96 [96, 96] |
| 96 | signal | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.2 [0.05, 0.4] | NA | 1.22 [1.19, 1.25] | 0.49 [0.422, 0.569] | 241 [241, 241] | 96 [96, 96] |
| 96 | signal | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.22 [1.19, 1.25] | 0.505 [0.442, 0.575] | 241 [241, 241] | 64 [64, 64] |
| 96 | temporal | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.55, 1.5] | NA | 0.346 [0.339, 0.354] | 0.557 [0.458, 0.702] | 240 [240, 240] | 96 [96, 96] |
| 96 | temporal | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.4, 1.6] | NA | 0.346 [0.339, 0.354] | 0.434 [0.376, 0.498] | 240 [240, 241] | 96 [96, 96] |
| 96 | temporal | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.1, 0.6] | NA | 0.346 [0.339, 0.353] | 0.647 [0.57, 0.739] | 240 [240, 240] | 72 [67.2, 78.4] |
| 96 | temporal | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.2 [0, 0.45] | NA | 3.02 [2.84, 3.21] | 0.457 [0.387, 0.548] | 239 [239, 239] | 96 [96, 96] |
| 96 | temporal | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.4] | NA | 3.02 [2.85, 3.21] | 0.577 [0.474, 0.707] | 240 [240, 240] | 96 [96, 96] |
| 96 | temporal | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 3.02 [2.84, 3.21] | 0.581 [0.499, 0.674] | 240 [240, 240] | 64 [64, 64] |
| 96 | temporal_noise | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.2, 1.05] | NA | 0.351 [0.344, 0.359] | 0.498 [0.438, 0.577] | 240 [240, 240] | 96 [96, 96] |
| 96 | temporal_noise | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.4, 1.25] | NA | 0.351 [0.344, 0.359] | 0.425 [0.357, 0.509] | 240 [240, 240] | 96 [96, 96] |
| 96 | temporal_noise | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.1 [0, 0.25] | NA | 0.351 [0.344, 0.358] | 0.627 [0.545, 0.714] | 240 [240, 240] | 70.4 [65.6, 76.8] |
| 96 | temporal_noise | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.05, 0.5] | NA | 3.02 [2.84, 3.21] | 0.479 [0.392, 0.577] | 239 [239, 239] | 96 [96, 96] |
| 96 | temporal_noise | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.45, 1.2] | NA | 3.02 [2.84, 3.21] | 0.373 [0.335, 0.412] | 240 [240, 240] | 96 [96, 96] |
| 96 | temporal_noise | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 3.02 [2.84, 3.21] | 0.482 [0.416, 0.562] | 240 [240, 240] | 64 [64, 64] |
| 96 | weak | classification | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.55, 1.45] | NA | 0.639 [0.634, 0.644] | 0.945 [0.739, 1.16] | 240 [240, 240] | 96 [96, 96] |
| 96 | weak | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.45, 1.25] | NA | 0.639 [0.634, 0.644] | 0.807 [0.607, 1.06] | 241 [241, 241] | 96 [96, 96] |
| 96 | weak | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.25 [0.05, 0.5] | NA | 0.638 [0.633, 0.643] | 1.16 [0.855, 1.53] | 241 [241, 241] | 94.4 [91.2, 96] |
| 96 | weak | regression | BoostAGroota | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.3, 1.5] | NA | 1.04 [1.01, 1.06] | 0.641 [0.49, 0.812] | 240 [240, 240] | 96 [96, 96] |
| 96 | weak | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.35, 1.2] | NA | 1.04 [1.02, 1.06] | 0.659 [0.524, 0.814] | 241 [241, 241] | 96 [96, 96] |
| 96 | weak | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.3 [0.1, 0.5] | NA | 1.04 [1.01, 1.06] | 0.783 [0.617, 0.981] | 240 [240, 240] | 76.8 [70.4, 83.2] |
| 96 | weighted | classification | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.2, 1] | NA | 0.332 [0.323, 0.342] | 0.641 [0.541, 0.747] | 240 [240, 240] | 96 [96, 96] |
| 96 | weighted | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.4, 1.25] | NA | 0.334 [0.325, 0.344] | 0.697 [0.603, 0.797] | 241 [241, 241] | 96 [96, 96] |
| 96 | weighted | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.3 [0.0988, 0.55] | NA | 0.333 [0.324, 0.344] | 0.812 [0.678, 0.971] | 240 [240, 240] | 84.8 [76.8, 91.2] |
| 96 | weighted | regression | BoostAGroota | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.05 [0, 0.15] | NA | 1.2 [1.17, 1.24] | 0.478 [0.417, 0.543] | 239 [239, 239] | 96 [96, 96] |
| 96 | weighted | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.35 [0.1, 0.65] | NA | 1.2 [1.17, 1.24] | 0.592 [0.507, 0.678] | 240 [240, 240] | 96 [96, 96] |
| 96 | weighted | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0 [0, 0] | NA | 1.2 [1.17, 1.24] | 0.548 [0.466, 0.642] | 240 [240, 240] | 64 [64, 64] |
| defaults | clustered | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.45 [0.2, 0.7] | NA | 0.342 [0.334, 0.352] | 2.06 [1.95, 2.17] | 242 [242, 242] | 151 [147, 155] |
| defaults | clustered | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.6, 1.3] | NA | 0.343 [0.334, 0.352] | 7.76 [6.4, 9] | 240 [240, 240] | 7.72e+03 [6.12e+03, 9.14e+03] |
| defaults | clustered | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.4 [0.15, 0.7] | NA | 1.48 [1.43, 1.51] | 2.9 [2.8, 3.01] | 243 [243, 243] | 189 [185, 192] |
| defaults | clustered | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.05 [0.65, 1.45] | NA | 1.48 [1.43, 1.51] | 8.37 [7.33, 9.17] | 240 [240, 240] | 8.92e+03 [7.69e+03, 1e+04] |
| defaults | correlated | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.3, 0.95] | NA | 0.337 [0.329, 0.346] | 18.2 [17.3, 19.1] | 243 [243, 243] | 1.29e+03 [1.26e+03, 1.31e+03] |
| defaults | correlated | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.7 [0.4, 1] | NA | 0.337 [0.329, 0.346] | 11.5 [9.5, 13.5] | 240 [240, 240] | 7.98e+03 [6.53e+03, 9.29e+03] |
| defaults | correlated | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.5, 1.3] | NA | 1.23 [1.2, 1.27] | 22.8 [21.8, 23.7] | 243 [242, 243] | 1.67e+03 [1.64e+03, 1.7e+03] |
| defaults | correlated | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.599, 1.25] | NA | 1.23 [1.2, 1.27] | 9.54 [7.47, 11.5] | 240 [240, 240] | 7.58e+03 [5.86e+03, 9.14e+03] |
| defaults | high_cardinality_noise | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.5, 1.45] | NA | 0.327 [0.318, 0.336] | 16.7 [15.8, 17.6] | 243 [243, 243] | 1.3e+03 [1.28e+03, 1.32e+03] |
| defaults | high_cardinality_noise | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.15 [0.75, 1.55] | NA | 0.327 [0.317, 0.336] | 10.4 [8.27, 12.3] | 241 [241, 241] | 7.44e+03 [5.87e+03, 8.91e+03] |
| defaults | high_cardinality_noise | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.45, 1.35] | NA | 1.22 [1.19, 1.25] | 21.6 [20.7, 22.4] | 243 [243, 243] | 1.67e+03 [1.65e+03, 1.7e+03] |
| defaults | high_cardinality_noise | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.55, 1.35] | NA | 1.22 [1.19, 1.25] | 9.49 [7.67, 11.2] | 241 [241, 241] | 7.52e+03 [6.01e+03, 8.85e+03] |
| defaults | interaction | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.3] | NA | 0.524 [0.507, 0.542] | 32.6 [30.8, 34.4] | 243 [243, 243] | 1.92e+03 [1.84e+03, 1.99e+03] |
| defaults | interaction | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.65, 1.35] | NA | 0.535 [0.516, 0.555] | 9.35 [7.4, 11.1] | 240 [240, 240] | 7.33e+03 [5.68e+03, 8.74e+03] |
| defaults | interaction | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.25, 1.05] | NA | 2.85 [2.62, 3.11] | 102 [90.4, 116] | 247 [246, 248] | 4.89e+03 [4.43e+03, 5.43e+03] |
| defaults | interaction | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.6, 1.35] | NA | 3.19 [2.89, 3.52] | 8.89 [7.09, 10.7] | 240 [240, 240] | 7.23e+03 [5.7e+03, 8.82e+03] |
| defaults | mixed | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.05 [0.6, 1.55] | NA | 0.33 [0.32, 0.341] | 14.2 [13.6, 14.8] | 242 [242, 242] | 1.23e+03 [1.22e+03, 1.25e+03] |
| defaults | mixed | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.15 [0.85, 1.5] | NA | 0.33 [0.321, 0.341] | 6.76 [5.14, 8.51] | 240 [240, 241] | 4.88e+03 [3.55e+03, 6.24e+03] |
| defaults | mixed | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.3, 0.95] | NA | 1.07 [1.04, 1.11] | 14.7 [14.2, 15.1] | 242 [242, 242] | 1.43e+03 [1.41e+03, 1.44e+03] |
| defaults | mixed | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.05 [0.85, 1.3] | NA | 1.08 [1.05, 1.11] | 4.01 [3.12, 5.05] | 240 [240, 240] | 2.98e+03 [2.16e+03, 3.96e+03] |
| defaults | null | classification | GrootCV | 20 |  | NA | NA | NA | 0.75 [0.4, 1.2] | NA | 0.696 [0.694, 0.699] | 4.81 [4.61, 5.01] | 243 [243, 243] | 561 [554, 568] |
| defaults | null | classification | Leshy | 20 |  | NA | NA | NA | 1.1 [0.6, 1.65] | NA | 0.699 [0.696, 0.702] | 9.05 [8.02, 9.86] | 240 [240, 240] | 8.96e+03 [7.81e+03, 1e+04] |
| defaults | null | regression | GrootCV | 20 |  | NA | NA | NA | 0.7 [0.2, 1.3] | NA | 1.01 [0.985, 1.03] | 5.11 [4.73, 5.52] | 243 [243, 243] | 564 [556, 574] |
| defaults | null | regression | Leshy | 20 |  | NA | NA | NA | 1.1 [0.65, 1.6] | NA | 1.02 [0.991, 1.04] | 8.01 [6.89, 8.99] | 239 [239, 240] | 8.02e+03 [6.59e+03, 9.31e+03] |
| defaults | poisson | poisson | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.35, 1.5] | NA | 0.675 [0.661, 0.69] | 26.3 [25.3, 27.3] | 243 [243, 243] | 1.96e+03 [1.92e+03, 2e+03] |
| defaults | poisson | poisson | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.3 [0.8, 1.9] | NA | 0.675 [0.661, 0.689] | 9.66 [7.67, 11.5] | 240 [240, 240] | 7.15e+03 [5.57e+03, 8.63e+03] |
| defaults | rare | classification | GrootCV | 20 |  | 0 [0, 0] | 0 [0, 0] | NA | 0.85 [0.5, 1.2] | NA | 0.587 [0.58, 0.595] | 4.3 [4.08, 4.53] | 243 [243, 243] | 553 [547, 560] |
| defaults | rare | classification | Leshy | 20 |  | 0 [0, 0] | 0 [0, 0] | NA | 1.3 [0.999, 1.65] | NA | 0.59 [0.582, 0.598] | 8.5 [7.39, 9.4] | 240 [240, 240] | 8.63e+03 [7.29e+03, 9.72e+03] |
| defaults | rare | regression | GrootCV | 20 |  | 0 [0, 0] | 0 [0, 0] | NA | 0.85 [0.4, 1.4] | NA | 2.45 [2.4, 2.49] | 4.94 [4.57, 5.34] | 243 [243, 243] | 563 [554, 574] |
| defaults | rare | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.45 [1.1, 1.8] | NA | 1.02 [0.992, 1.04] | 8.14 [6.95, 9.11] | 240 [240, 240] | 8.6e+03 [7.2e+03, 9.72e+03] |
| defaults | signal | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.75 [0.35, 1.25] | NA | 0.332 [0.323, 0.34] | 17.5 [16.4, 18.6] | 243 [243, 243] | 1.28e+03 [1.26e+03, 1.3e+03] |
| defaults | signal | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.4 [0.9, 1.95] | NA | 0.332 [0.325, 0.34] | 11.5 [9.39, 13.4] | 240 [240, 240] | 7.76e+03 [6.34e+03, 9.01e+03] |
| defaults | signal | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.65 [0.4, 0.95] | NA | 1.22 [1.19, 1.25] | 22.3 [21.2, 23.3] | 242 [242, 242] | 1.68e+03 [1.66e+03, 1.71e+03] |
| defaults | signal | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.55, 1.4] | NA | 1.22 [1.19, 1.25] | 8.77 [6.81, 10.7] | 239 [239, 239] | 6.9e+03 [5.24e+03, 8.38e+03] |
| defaults | temporal | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.4, 1.3] | NA | 0.346 [0.339, 0.353] | 1.46 [1.37, 1.55] | 242 [241, 242] | 149 [145, 152] |
| defaults | temporal | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.2 [0.65, 1.8] | NA | 0.347 [0.34, 0.354] | 8.21 [7.23, 9.03] | 240 [240, 240] | 8.54e+03 [7.37e+03, 9.5e+03] |
| defaults | temporal | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.95 [0.4, 1.55] | NA | 3.03 [2.85, 3.21] | 1.92 [1.75, 2.11] | 242 [242, 242] | 172 [166, 179] |
| defaults | temporal | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.45 [1.05, 1.75] | NA | 3.03 [2.85, 3.22] | 6.98 [5.59, 8.17] | 240 [240, 240] | 7.18e+03 [5.43e+03, 8.66e+03] |
| defaults | weak | classification | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.8 [0.4, 1.25] | NA | 0.638 [0.633, 0.644] | 10.5 [9.73, 11.2] | 243 [243, 243] | 824 [801, 849] |
| defaults | weak | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1.25 [0.75, 1.8] | NA | 0.639 [0.634, 0.644] | 8.94 [6.99, 10.9] | 240 [240, 240] | 6.94e+03 [5.33e+03, 8.57e+03] |
| defaults | weak | regression | GrootCV | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 0.9 [0.45, 1.45] | NA | 1.04 [1.02, 1.06] | 14.2 [13.4, 14.9] | 243 [242, 243] | 1.06e+03 [1.05e+03, 1.08e+03] |
| defaults | weak | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | NA | 1 [0.65, 1.4] | NA | 1.04 [1.02, 1.06] | 8.82 [6.62, 10.8] | 239 [239, 240] | 6.93e+03 [5.24e+03, 8.44e+03] |
| defaults | weighted | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.7 [0.299, 1.25] | NA | 0.332 [0.323, 0.342] | 16.6 [16, 17.2] | 243 [243, 243] | 1.22e+03 [1.21e+03, 1.24e+03] |
| defaults | weighted | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.85 [0.45, 1.25] | NA | 0.333 [0.325, 0.343] | 12.2 [10.2, 13.9] | 240 [240, 240] | 8.6e+03 [7.18e+03, 9.8e+03] |
| defaults | weighted | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 0.6 [0.25, 1] | NA | 1.2 [1.17, 1.24] | 23.4 [22.4, 24.3] | 243 [243, 243] | 1.72e+03 [1.7e+03, 1.75e+03] |
| defaults | weighted | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | NA | 1.25 [0.75, 1.75] | NA | 1.2 [1.17, 1.24] | 9.03 [7.06, 10.9] | 240 [240, 240] | 7.08e+03 [5.53e+03, 8.56e+03] |
| group_features | group_singletons | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.75 [0.4, 1.15] | 0.3 [0.1, 0.5] | 0.331 [0.324, 0.339] | 1.01 [0.916, 1.1] | 241 [240, 241] | 192 [192, 192] |
| group_features | group_singletons | classification | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.35 [0.15, 0.55] | 0 [0, 0] | 0.331 [0.323, 0.339] | 1.1 [0.995, 1.2] | 240 [240, 240] | 192 [192, 192] |
| group_features | group_singletons | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.4 [0.15, 0.65] | 0.1 [0, 0.25] | 1.22 [1.19, 1.25] | 1.12 [1.03, 1.21] | 240 [240, 240] | 192 [192, 192] |
| group_features | group_singletons | regression | Leshy | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0 [0, 0] | 1.22 [1.19, 1.25] | 0.762 [0.685, 0.837] | 240 [240, 240] | 128 [128, 128] |
| groups | group_correlated | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.75 [0.35, 1.2] | 0.75 [0.35, 1.2] | 0.338 [0.329, 0.346] | 0.649 [0.599, 0.722] | 239 [239, 240] | 192 [192, 192] |
| groups | group_correlated | classification | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.75 [0.35, 1.2] | 0.75 [0.35, 1.2] | 0.337 [0.329, 0.346] | 1.81 [1.75, 1.88] | 238 [238, 238] | NA |
| groups | group_correlated | classification | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.2 [0.05, 0.4] | 0.2 [0.05, 0.4] | 0.337 [0.329, 0.346] | 1.81 [1.75, 1.88] | 238 [238, 238] | NA |
| groups | group_correlated | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.2 [0.05, 0.4] | 0.2 [0.05, 0.4] | 0.337 [0.329, 0.346] | 0.991 [0.903, 1.09] | 240 [240, 240] | 186 [176, 192] |
| groups | group_correlated | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.35 [0.1, 0.65] | 0.35 [0.1, 0.65] | 1.23 [1.2, 1.27] | 0.601 [0.571, 0.641] | 239 [239, 239] | 192 [192, 192] |
| groups | group_correlated | regression | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.35 [0.1, 0.65] | 0.35 [0.1, 0.65] | 1.23 [1.2, 1.27] | 1.09 [1.07, 1.11] | 238 [238, 238] | NA |
| groups | group_correlated | regression | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0 [0, 0] | 1.23 [1.2, 1.27] | 1.09 [1.07, 1.11] | 238 [238, 238] | NA |
| groups | group_correlated | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0 [0, 0] | 1.23 [1.2, 1.27] | 0.646 [0.616, 0.677] | 240 [240, 240] | 128 [128, 128] |
| groups | group_mixed | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3.5 [2.9, 4.15] | 1.1 [0.6, 1.7] | 0.333 [0.325, 0.341] | 0.575 [0.544, 0.596] | 239 [239, 239] | 192 [192, 192] |
| groups | group_mixed | classification | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3.45 [2.85, 4.15] | 1.1 [0.6, 1.7] | 0.333 [0.325, 0.34] | 1.46 [1.44, 1.48] | 238 [238, 238] | NA |
| groups | group_mixed | classification | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 2.3 [2.05, 2.6] | 0.2 [0.05, 0.4] | 0.332 [0.324, 0.34] | 1.46 [1.44, 1.48] | 238 [238, 238] | NA |
| groups | group_mixed | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 2.3 [2.05, 2.6] | 0.2 [0.05, 0.4] | 0.333 [0.324, 0.34] | 1.14 [1.09, 1.19] | 242 [242, 242] | 179 [166, 189] |
| groups | group_mixed | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3.75 [3.2, 4.35] | 1.2 [0.8, 1.65] | 1.22 [1.19, 1.25] | 0.557 [0.545, 0.569] | 239 [239, 239] | 192 [192, 192] |
| groups | group_mixed | regression | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3.35 [2.9, 3.85] | 1.2 [0.8, 1.65] | 1.22 [1.19, 1.25] | 1.01 [0.94, 1.11] | 237 [237, 238] | NA |
| groups | group_mixed | regression | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 2 [2, 2] | 0 [0, 0] | 1.22 [1.19, 1.25] | 1.01 [0.94, 1.11] | 237 [237, 238] | NA |
| groups | group_mixed | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 2 [2, 2] | 0 [0, 0] | 1.22 [1.19, 1.25] | 0.864 [0.849, 0.881] | 241 [241, 242] | 128 [128, 128] |
| groups | group_null | classification | GrootCV | 20 | Yes | NA | NA | NA | 3.25 [1.55, 5.15] | 1.15 [0.7, 1.6] | 0.7 [0.698, 0.703] | 0.577 [0.557, 0.6] | 239 [239, 239] | 192 [192, 192] |
| groups | group_null | classification | GroupedPermutation (GrootCV count) | 20 |  | NA | NA | NA | 3.95 [2.25, 5.8] | 1.15 [0.7, 1.6] | 0.7 [0.697, 0.703] | 0.9 [0.887, 0.915] | 238 [238, 238] | NA |
| groups | group_null | classification | GroupedPermutation (Leshy count) | 20 |  | NA | NA | NA | 0.5 [0, 1.35] | 0.15 [0, 0.3] | 0.695 [0.693, 0.698] | 0.9 [0.887, 0.915] | 238 [238, 238] | NA |
| groups | group_null | classification | Leshy | 20 | Yes | NA | NA | NA | 0.15 [0, 0.3] | 0.15 [0, 0.3] | 0.695 [0.693, 0.697] | 1.4 [1.32, 1.48] | 244 [244, 244] | 192 [192, 192] |
| groups | group_null | regression | GrootCV | 20 | Yes | NA | NA | NA | 5.1 [3.3, 7] | 1.6 [1.2, 2] | 1.02 [0.995, 1.04] | 0.664 [0.613, 0.717] | 239 [239, 239] | 192 [192, 192] |
| groups | group_null | regression | GroupedPermutation (GrootCV count) | 20 |  | NA | NA | NA | 5.1 [3.25, 6.9] | 1.6 [1.2, 2] | 1.02 [0.995, 1.04] | 0.601 [0.585, 0.62] | 237 [237, 237] | NA |
| groups | group_null | regression | GroupedPermutation (Leshy count) | 20 |  | NA | NA | NA | 1 [0.1, 2.3] | 0.3 [0.1, 0.55] | 1.01 [0.983, 1.03] | 0.601 [0.585, 0.62] | 237 [237, 237] | NA |
| groups | group_null | regression | Leshy | 20 | Yes | NA | NA | NA | 1 [0.1, 2.3] | 0.3 [0.1, 0.55] | 1.01 [0.982, 1.03] | 1.56 [1.41, 1.72] | 244 [244, 244] | 192 [192, 192] |
| groups | group_singletons | classification | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 4.55 [2.8, 6.3] | 1.05 [0.7, 1.4] | 0.333 [0.325, 0.34] | 1.01 [0.91, 1.1] | 240 [240, 240] | 192 [192, 192] |
| groups | group_singletons | classification | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 4.55 [2.8, 6.25] | 1.05 [0.7, 1.4] | 0.332 [0.324, 0.34] | 1.42 [1.31, 1.53] | 239 [239, 239] | NA |
| groups | group_singletons | classification | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.4 [0, 1.2] | 0.05 [0, 0.15] | 0.331 [0.323, 0.339] | 1.42 [1.31, 1.53] | 239 [239, 239] | NA |
| groups | group_singletons | classification | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0.4 [0, 1.2] | 0.05 [0, 0.15] | 0.331 [0.323, 0.339] | 2.08 [1.84, 2.35] | 245 [245, 245] | 160 [147, 173] |
| groups | group_singletons | regression | GrootCV | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3 [1.45, 4.7] | 0.9 [0.55, 1.25] | 1.22 [1.19, 1.25] | 1.05 [0.967, 1.14] | 240 [240, 240] | 192 [192, 192] |
| groups | group_singletons | regression | GroupedPermutation (GrootCV count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 3.35 [1.7, 5.15] | 0.9 [0.55, 1.25] | 1.22 [1.19, 1.25] | 0.802 [0.745, 0.859] | 238 [238, 238] | NA |
| groups | group_singletons | regression | GroupedPermutation (Leshy count) | 20 |  | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0 [0, 0] | 1.22 [1.19, 1.25] | 0.802 [0.745, 0.859] | 238 [238, 238] | NA |
| groups | group_singletons | regression | Leshy | 20 | Yes | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 0 [0, 0] | 0 [0, 0] | 1.22 [1.19, 1.25] | 1.93 [1.77, 2.1] | 244 [244, 245] | 128 [128, 128] |

## Exploratory conditions

| Panel | Scenario | Task | Method | Source | Reason |
| --- | --- | --- | --- | --- | --- |
| 192 | clustered | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | clustered | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | clustered | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered_noise | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | clustered_noise | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered_noise | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered_noise | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | clustered_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | clustered_noise | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | clustered_noise | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | correlated | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | correlated | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | high_cardinality_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | high_cardinality_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | interaction | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | interaction | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | mixed | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | mixed | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | null | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | null | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | poisson | poisson | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 192 | poisson | poisson | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | poisson | poisson | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 192 | poisson | poisson | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 192 | rare | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | rare | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | signal | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | signal | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | temporal | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | temporal | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | temporal | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal_noise | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | temporal_noise | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal_noise | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal_noise | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | temporal_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | temporal_noise | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 192 | temporal_noise | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 192 | weak | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | weak | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | weighted | classification | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 192 | weighted | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | weighted | classification | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 192 | weighted | classification | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 192 | weighted | regression | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 192 | weighted | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 192 | weighted | regression | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 192 | weighted | regression | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | clustered | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | clustered | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | clustered | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered_noise | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | clustered_noise | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered_noise | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered_noise | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | clustered_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | clustered_noise | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | clustered_noise | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | correlated | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | correlated | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | high_cardinality_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | high_cardinality_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | interaction | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | interaction | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | mixed | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | mixed | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | null | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | null | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | poisson | poisson | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 96 | poisson | poisson | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | poisson | poisson | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | poisson | poisson | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | rare | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | rare | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | signal | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | signal | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | temporal | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | temporal | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | temporal | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | classification | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal_noise | classification | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | temporal_noise | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal_noise | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | regression | BoostAGroota | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal_noise | regression | BoostAGroota | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | temporal_noise | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | temporal_noise | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| 96 | temporal_noise | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| 96 | weak | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | weak | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | weighted | classification | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 96 | weighted | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | weighted | classification | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | weighted | classification | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | weighted | regression | BoostAGroota | Benchmark | shadow columns shuffle feature values across differently weighted rows |
| 96 | weighted | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| 96 | weighted | regression | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| 96 | weighted | regression | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | clustered | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | clustered | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| defaults | clustered | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| defaults | clustered | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | clustered | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | clustered | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| defaults | clustered | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| defaults | clustered | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | poisson | poisson | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | poisson | poisson | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | temporal | classification | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | temporal | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| defaults | temporal | classification | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| defaults | temporal | classification | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | temporal | regression | GrootCV | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | temporal | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| defaults | temporal | regression | Leshy | Benchmark | random internal validation splits do not respect groups or time |
| defaults | temporal | regression | Leshy | Benchmark | row-wise perturbations do not preserve group or time dependence |
| defaults | weighted | classification | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | weighted | classification | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | weighted | regression | GrootCV | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| defaults | weighted | regression | Leshy | Fit | Non-uniform observation weights can change the effect of row shuffling. |
| group_features | group_singletons | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| group_features | group_singletons | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | classification | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_correlated | classification | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_correlated | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | regression | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_correlated | regression | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_mixed | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | classification | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_mixed | classification | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_mixed | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | regression | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_mixed | regression | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_null | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | classification | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_null | classification | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_null | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | regression | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_null | regression | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_singletons | classification | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | classification | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_singletons | classification | Leshy | Fit | Unequal group widths use separate shadow references. |
| groups | group_singletons | regression | GrootCV | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | regression | GrootCV | Fit | Unequal group widths use separate shadow references. |
| groups | group_singletons | regression | Leshy | Fit | Unequal group widths use separate shadow references. |

## Null runs with a selection

| Panel | Scenario | Task | Method | Runs with a selection | Runs | Share |
| --- | --- | --- | --- | --- | --- | --- |
| 192 | null | classification | BoostAGroota | 7 | 20 | 35.0% |
| 192 | null | classification | GrootCV | 11 | 20 | 55.0% |
| 192 | null | classification | Leshy | 8 | 20 | 40.0% |
| 192 | null | regression | BoostAGroota | 13 | 20 | 65.0% |
| 192 | null | regression | GrootCV | 6 | 20 | 30.0% |
| 192 | null | regression | Leshy | 10 | 20 | 50.0% |
| 96 | null | classification | BoostAGroota | 8 | 20 | 40.0% |
| 96 | null | classification | GrootCV | 13 | 20 | 65.0% |
| 96 | null | classification | Leshy | 9 | 20 | 45.0% |
| 96 | null | regression | BoostAGroota | 13 | 20 | 65.0% |
| 96 | null | regression | GrootCV | 8 | 20 | 40.0% |
| 96 | null | regression | Leshy | 11 | 20 | 55.0% |
| defaults | null | classification | GrootCV | 10 | 20 | 50.0% |
| defaults | null | classification | Leshy | 12 | 20 | 60.0% |
| defaults | null | regression | GrootCV | 8 | 20 | 40.0% |
| defaults | null | regression | Leshy | 13 | 20 | 65.0% |
| groups | group_null | classification | GrootCV | 14 | 20 | 70.0% |
| groups | group_null | classification | Leshy | 3 | 20 | 15.0% |
| groups | group_null | regression | GrootCV | 17 | 20 | 85.0% |
| groups | group_null | regression | Leshy | 5 | 20 | 25.0% |
