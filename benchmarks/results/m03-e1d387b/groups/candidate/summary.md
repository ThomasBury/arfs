# GrootCV group references (M03-C C3)

Candidate wheel `45389e44e447b94a42c7807ba124512a7414477b50670f38300a372664189222`, reference 8.1.1 wheel `f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a`, harness `e1d387b4f27f79d456829f2d7b220876b20618f9`. Seeds 200–219. The `groups` panel is matched at 192 trees; `group_defaults` uses GrootCV's default settings and is not matched.

**All gates are met.**

Each interval is candidate minus reference, paired by seed after averaging the two tasks (2,000 bootstrap draws, RNG seed 42).

| Panel | Scenario | Metric | Paired interval | Rule | Outcome |
| --- | --- | --- | --- | --- | --- |
| groups | group_singletons | noise_block_selected | -0.325 [-0.45, -0.2] | upper < 0 | met |
| groups | group_singletons | false_groups | -0.475 [-0.675, -0.275] | upper < 0 | met |
| groups | group_singletons | singleton_recall | 0 [0, 0] | lower >= -0.05 | met |
| groups | group_correlated | group_recall | 0 [0, 0] | lower >= -0.05 | met |
| groups | group_singletons | group_recall | 0 [0, 0] | lower >= -0.05 | met |
| groups | group_mixed | group_recall | 0 [0, 0] | lower >= -0.05 | met |
| group_defaults | group_singletons | noise_block_selected | -0.45 [-0.625, -0.275] | upper < 0 | met |
| group_defaults | group_singletons | false_groups | -0.65 [-0.875, -0.425] | upper < 0 | met |
| group_defaults | group_singletons | singleton_recall | 0 [0, 0] | lower >= -0.05 | met |
| group_defaults | group_correlated | group_recall | 0 [0, 0] | lower >= -0.05 | met |
| group_defaults | group_singletons | group_recall | 0 [0, 0] | lower >= -0.05 | met |
| group_defaults | group_mixed | group_recall | 0 [0, 0] | lower >= -0.05 | met |

## Other paired differences

These carry no gate. Loss is divided by the common all-feature loss. Seconds come from concurrent workers.

| Panel | Scenario | False groups | False features | Normalized loss | Seconds |
| --- | --- | --- | --- | --- | --- |
| groups | group_correlated | 0 [-0.3, 0.3] | 0 [-0.3, 0.3] | 0.000353 [-0.000593, 0.00128] | 0.19 [0.16, 0.221] |
| groups | group_null | -0.725 [-0.975, -0.45] | -4.05 [-5.3, -2.73] | -0.00755 [-0.0114, -0.00415] | 0.515 [0.483, 0.547] |
| groups | group_singletons | -0.475 [-0.675, -0.275] | -2.75 [-3.78, -1.8] | -0.00185 [-0.00297, -0.000944] | 0.573 [0.539, 0.612] |
| groups | group_mixed | -0.6 [-0.9, -0.275] | -1.12 [-1.5, -0.75] | -0.000808 [-0.0019, 0.000341] | 0.326 [0.287, 0.364] |
| group_defaults | group_correlated | 0.05 [-0.175, 0.25] | 0.05 [-0.175, 0.25] | 0.000186 [-0.00062, 0.00106] | 3.98 [3.07, 4.97] |
| group_defaults | group_null | -0.9 [-1.15, -0.675] | -4.05 [-5.28, -2.7] | -0.00738 [-0.0102, -0.00421] | 8.93 [8.32, 9.49] |
| group_defaults | group_singletons | -0.65 [-0.875, -0.425] | -3.8 [-5.25, -2.4] | -0.00304 [-0.005, -0.0013] | 21.9 [21, 23] |
| group_defaults | group_mixed | -0.55 [-0.775, -0.3] | -1 [-1.35, -0.649] | -0.000713 [-0.00166, 0.000355] | 8.28 [7.16, 9.44] |

## Results by wheel

Means over seeds. `Any group kept` is the share of fits that select at least one group. Widths and rows are those of the training matrices.

| Panel | Scenario | Task | Wheel | Fits | Group recall | Singleton recall | False groups | Noise block kept | False features | Any group kept | Loss | Trees | Seconds | Peak MiB | Augmented widths | Training rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| group_defaults | group_correlated | classification | candidate | 20 | 1 | 1 | 1.1 | NA | 1.1 | 1 | 0.3347 | 1291 | 25.18 | 265 | 38 | 1440 |
| group_defaults | group_correlated | classification | reference | 20 | 1 | 1 | 0.9 | NA | 0.9 | 1 | 0.3345 | 1288 | 26.61 | 262.6 | 24 | 1440 |
| group_defaults | group_correlated | regression | candidate | 20 | 1 | 1 | 0.5 | NA | 0.5 | 1 | 1.192 | 1681 | 38.94 | 265.7 | 38 | 1440 |
| group_defaults | group_correlated | regression | reference | 20 | 1 | 1 | 0.6 | NA | 0.6 | 1 | 1.192 | 1661 | 29.54 | 262.7 | 24 | 1440 |
| group_defaults | group_mixed | classification | candidate | 20 | 1 | 1 | 1.35 | 0.25 | 3.6 | 1 | 0.3386 | 1311 | 28.34 | 269.1 | 59 | 1440 |
| group_defaults | group_mixed | classification | reference | 20 | 1 | 1 | 1.9 | 0.75 | 4.65 | 1 | 0.3389 | 1291 | 23.75 | 264.2 | 24 | 1440 |
| group_defaults | group_mixed | regression | candidate | 20 | 1 | 1 | 0.6 | 0.05 | 2.65 | 1 | 1.176 | 1713 | 43.21 | 268.7 | 59 | 1440 |
| group_defaults | group_mixed | regression | reference | 20 | 1 | 1 | 1.15 | 0.45 | 3.6 | 1 | 1.176 | 1677 | 31.24 | 264.1 | 24 | 1440 |
| group_defaults | group_null | classification | candidate | 20 | NA | NA | 0.2 | 0.1 | 0.9 | 0.2 | 0.6958 | 561.1 | 14.06 | 274.9 | 84 | 1440 |
| group_defaults | group_null | classification | reference | 20 | NA | NA | 0.85 | 0.5 | 4.35 | 0.65 | 0.6997 | 558.4 | 4.788 | 262.3 | 24 | 1440 |
| group_defaults | group_null | regression | candidate | 20 | NA | NA | 0.65 | 0.1 | 1.35 | 0.5 | 0.998 | 566.9 | 14.57 | 275.5 | 84 | 1440 |
| group_defaults | group_null | regression | reference | 20 | NA | NA | 1.8 | 0.6 | 6 | 1 | 1.007 | 554.5 | 5.983 | 261.7 | 24 | 1440 |
| group_defaults | group_singletons | classification | candidate | 20 | 1 | 1 | 0.5 | 0.25 | 2.25 | 1 | 0.3372 | 1347 | 35.95 | 275 | 84 | 1440 |
| group_defaults | group_singletons | classification | reference | 20 | 1 | 1 | 1.1 | 0.65 | 5.65 | 1 | 0.3388 | 1313 | 22.38 | 264.5 | 24 | 1440 |
| group_defaults | group_singletons | regression | candidate | 20 | 1 | 1 | 0.4 | 0.05 | 0.75 | 1 | 1.176 | 1757 | 59.33 | 274.4 | 84 | 1440 |
| group_defaults | group_singletons | regression | reference | 20 | 1 | 1 | 1.1 | 0.55 | 4.95 | 1 | 1.177 | 1639 | 29.02 | 262.9 | 24 | 1440 |
| groups | group_correlated | classification | candidate | 20 | 1 | 1 | 0.95 | NA | 0.95 | 1 | 0.3348 | 192 | 0.7852 | 261.3 | 38 | 1200 |
| groups | group_correlated | classification | reference | 20 | 1 | 1 | 0.7 | NA | 0.7 | 1 | 0.3345 | 192 | 0.5836 | 259.9 | 24 | 1200 |
| groups | group_correlated | regression | candidate | 20 | 1 | 1 | 0.75 | NA | 0.75 | 1 | 1.192 | 192 | 0.7613 | 261 | 38 | 1200 |
| groups | group_correlated | regression | reference | 20 | 1 | 1 | 1 | NA | 1 | 1 | 1.192 | 192 | 0.5831 | 259.5 | 24 | 1200 |
| groups | group_mixed | classification | candidate | 20 | 1 | 1 | 1.2 | 0.1 | 3.3 | 1 | 0.338 | 192 | 0.8846 | 262.8 | 59 | 1200 |
| groups | group_mixed | classification | reference | 20 | 1 | 1 | 1.9 | 0.55 | 4.45 | 1 | 0.3385 | 192 | 0.5973 | 259.6 | 24 | 1200 |
| groups | group_mixed | regression | candidate | 20 | 1 | 1 | 0.85 | 0.05 | 2.9 | 1 | 1.176 | 192 | 0.9154 | 262.5 | 59 | 1200 |
| groups | group_mixed | regression | reference | 20 | 1 | 1 | 1.35 | 0.65 | 4 | 1 | 1.176 | 192 | 0.5501 | 259.2 | 24 | 1200 |
| groups | group_null | classification | candidate | 20 | NA | NA | 0.2 | 0.05 | 0.55 | 0.2 | 0.6945 | 192 | 1.103 | 265.1 | 84 | 1200 |
| groups | group_null | classification | reference | 20 | NA | NA | 1 | 0.55 | 4.85 | 0.65 | 0.7011 | 192 | 0.5414 | 259.7 | 24 | 1200 |
| groups | group_null | regression | candidate | 20 | NA | NA | 0.65 | 0.1 | 1.35 | 0.55 | 1 | 192 | 1.049 | 264.1 | 84 | 1200 |
| groups | group_null | regression | reference | 20 | NA | NA | 1.3 | 0.55 | 5.15 | 0.85 | 1.006 | 192 | 0.5808 | 259.3 | 24 | 1200 |
| groups | group_singletons | classification | candidate | 20 | 1 | 1 | 0.2 | 0.15 | 1.25 | 1 | 0.3367 | 192 | 1.116 | 264.9 | 84 | 1200 |
| groups | group_singletons | classification | reference | 20 | 1 | 1 | 0.65 | 0.45 | 3.8 | 1 | 0.3378 | 192 | 0.5684 | 259.7 | 24 | 1200 |
| groups | group_singletons | regression | candidate | 20 | 1 | 1 | 0.4 | 0.1 | 1.1 | 1 | 1.176 | 192 | 1.145 | 264.4 | 84 | 1200 |
| groups | group_singletons | regression | reference | 20 | 1 | 1 | 0.9 | 0.45 | 4.05 | 1 | 1.176 | 192 | 0.5464 | 259.2 | 24 | 1200 |

## Exploratory conditions

| Panel | Scenario | Task | Method | Source | Reason |
| --- | --- | --- | --- | --- | --- |
| group_defaults | group_correlated | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 10 of width 1, 8 of width 2. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_correlated | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_correlated | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 10 of width 1, 8 of width 2. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_correlated | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_mixed | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 7 of width 1, 8 of width 2, 8 of width 3. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_mixed | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_mixed | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 7 of width 1, 8 of width 2, 8 of width 3. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_mixed | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_null | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_null | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_null | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_null | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_singletons | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_singletons | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| group_defaults | group_singletons | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| group_defaults | group_singletons | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_correlated | classification | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 10 of width 1, 8 of width 2. A reference from few shadow groups is weak against chance selection. |
| groups | group_correlated | classification | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_correlated | regression | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 10 of width 1, 8 of width 2. A reference from few shadow groups is weak against chance selection. |
| groups | group_correlated | regression | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_correlated | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_mixed | classification | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 7 of width 1, 8 of width 2, 8 of width 3. A reference from few shadow groups is weak against chance selection. |
| groups | group_mixed | classification | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_mixed | regression | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 7 of width 1, 8 of width 2, 8 of width 3. A reference from few shadow groups is weak against chance selection. |
| groups | group_mixed | regression | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_mixed | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_null | classification | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| groups | group_null | classification | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_null | regression | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| groups | group_null | regression | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_null | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_singletons | classification | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | classification | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| groups | group_singletons | classification | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | classification | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
| groups | group_singletons | regression | candidate | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | regression | candidate | Fit | Unequal group widths use separate shadow references. Shadow groups drawn: 8 of width 1, 8 of width 8. A reference from few shadow groups is weak against chance selection. |
| groups | group_singletons | regression | reference | Fit | GrootCV uses custom folds. Row exchangeability is unverified. |
| groups | group_singletons | regression | reference | Fit | Unequal group widths use separate shadow references. A group that is the only one of its width has only one shadow draw, so a noise group can be selected by chance. |
