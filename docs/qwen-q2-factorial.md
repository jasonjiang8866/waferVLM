# Q2 component count × compactness

**Keep this as a diagnostic.** With the original 8-neighbor rule, adding compactness to count recovered one more `loc` map on balance and doubled false calls from 9 to 18. Switching the joint model to 4 neighbors reduced false calls to 11 and recovered two more hits. That comparison is sensitive to the selected lots and still misses 26 of 37 `loc` maps. It does not justify a hybrid decision rule in inference.

[Per-map predictions](evidence/qwen-q2-factorial/train-oof.csv) · [Confusion matrices](evidence/qwen-q2-factorial/confusion.csv) · [All splits](evidence/qwen-q2-factorial/scores.csv) · [Paired effects](evidence/qwen-q2-factorial/effects.csv) · [Protocol](evidence/qwen-q2-factorial/protocol.json)

## One prediction per training map

This follow-up to [the component screen](qwen-q2-components.md) studies two features selected after looking at that screen. All comparisons below use the same 110 training maps from 107 lots. Each row pools predictions after leaving out each entire lot once. Global uses area, centroid radius and elongation. Each other row adds component count, compactness of the largest component, or both to Global. Four-class macro-F1 gives each class equal weight.

| Neighbors | Added features | Loc hits / 37 | False loc / 73 | Scratch hits / 25 | Edge-loc hits / 32 | Center hits / 16 | Correct / 110 | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Either | Global alone | 6 | 11 | 6 | 17 | 11 | 40 | 0.3534 |
| 8 | Count | 8 | 9 | 10 | 17 | 12 | 47 | 0.4223 |
| 8 | Compactness | 7 | 11 | 14 | 17 | 11 | 49 | 0.4431 |
| 8 | Both | 9 | 18 | 11 | 16 | 10 | 46 | 0.4231 |
| 4 | Count | 4 | 12 | 10 | 16 | 11 | 41 | 0.3665 |
| 4 | Compactness | 7 | 10 | 16 | 14 | 13 | 50 | 0.4545 |
| 4 | Both | 11 | 11 | 16 | 15 | 12 | 54 | 0.4942 |

The 8-neighbor joint model corrected 15 four-class calls and regressed 9 relative to Global. It gained four `loc` hits and lost one. Of 12 new false calls, eight came from `scratch`, two from `edge-loc` and two from `center`. Five previous false calls cleared. Adding compactness to count alone raised the false positive rate by 12.33 percentage points (paired 95% interval +1.25 to +23.88), with a macro-F1 difference of only +0.0008 (−0.0797 to +0.0806).

At 4 neighbors the joint model corrected 24 calls and regressed 10 relative to Global. It gained eight `loc` hits and lost three. Seven false calls cleared and seven different maps became false calls. Most of the 14 additional correct predictions came from `scratch` (+10). The remaining changes were `loc` +5, `center` +1 and `edge-loc` −2. The macro-F1 difference was +0.1408 (+0.0430 to +0.2345). The changes in `loc` recall (+13.51 points, −3.03 to +30.77) and false positive rate (0 points, −10.00 to +9.86) remain uncertain.

## How the two features interact

For each metric use G for Global, N for count, C for compactness and B for both. The count effect averages N−G and B−C. The compactness effect averages C−G and B−N. The interaction B−N−C+G measures how much the effect of adding compactness changes when count is already present. A positive false positive rate difference means more errors.

| Neighbors | Contrast | Macro-F1 change [95% interval] | Loc recall Δ (pp) | False loc rate Δ (pp) | Scratch recall Δ (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 | Count main effect | +0.0245 [−0.0402, +0.0897] | +5.41 | +3.42 | +2 |
| 8 | Compactness main effect | +0.0453 [−0.0269, +0.1156] | +2.70 | +6.16 | +18 |
| 8 | Interaction | −0.0889 [−0.1940, +0.0178] | 0.00 | +12.33 | −28 |
| 4 | Count main effect | +0.0264 [−0.0310, +0.0805] | +2.70 | +1.37 | +8 |
| 4 | Compactness main effect | +0.1144 [+0.0358, +0.1895] | +10.81 | −1.37 | +32 |
| 4 | Interaction | +0.0265 [−0.0650, +0.1155] | +16.22 | 0.00 | −16 |

The macro-F1 interaction changes sign and both intervals include zero. With 8 neighbors, compactness alone recovered eight additional `scratch` maps on balance. Adding it after count recovered just one. With 4 neighbors, count alone lost two `loc` hits, while adding count after compactness gained four. Gains from individual features cannot simply be added.

## Which maps changed?

Switching from 8 to 4 neighbors splits diagonal contacts. Count changed on all 110 maps (median 51 to 69.5), compactness changed on 96 and the joint prediction changed on 39. Among true scratches called `loc` with 8 neighbors, eight moved to `scratch` and two to `edge-loc`. Three other scratches moved into `loc`. The final false-call mix changed from 11 scratch, 4 edge-loc and 3 center to 4 scratch, 5 edge-loc and 2 center.

| Training ID | Lot | Truth | Global | Both, 8 | Both, 4 | Repeated loc calls out of 20, 8 → 4 |
| --- | --- | --- | --- | --- | --- | ---: |
| `57083a6627eee84c72069467` | lot42348 | loc | edge-loc | loc | edge-loc | 14 → 0 |
| `56e7c60110df5b9ecc3bee12` | lot40981 | loc | edge-loc | scratch | loc | 1 → 14 |
| `d17f9edc2489f29786c2c6e8` | lot15362 | loc | loc | scratch | scratch | 9 → 0 |
| `0ce86b692cb4307c64d25dc2` | lot40740 | scratch | edge-loc | loc | scratch | 19 → 1 |
| `10ac4ec885e6e78a6cddd718` | lot40970 | scratch | scratch | loc | loc | 15 → 7 |
| `0ec53649d13db8137f18bf16` | lot35243 | scratch | loc | scratch | scratch | 9 → 4 |

These examples illustrate reversals and persistent errors. The complete table includes both settings for every map, PNG hashes, excluded lots, measurements, all four leave-one-lot-out calls, joint changes relative to Global and counts across the repeated splits. Each character of `folds` and `*_calls` corresponds to one repeat in order 0 through 19. Folds use A through E. Predictions use C for center, E for edge-loc, L for loc and S for scratch.

## Sensitivity to training lots

Within each repeat, sort the 107 unique lots by SHA-256 of `q2-factorial-v1/{repeat}/{lot}`. Assign zero-based rank modulo five. This gives 21 or 22 lots per fold without consulting features or labels. Every combination uses the same splits. Pool the 110 predictions once per repeat before computing each score. The table reports means and the range of macro-F1 over 20 repeats.

| Neighbors | Added features | Loc hits / 37 | False loc / 73 | Scratch hits / 25 | Mean macro-F1 [min, max] |
| --- | --- | ---: | ---: | ---: | ---: |
| Either | Global alone | 7.75 | 15.20 | 5.30 | 0.3452 [0.3127, 0.3833] |
| 8 | Count | 8.65 | 15.25 | 7.85 | 0.3733 [0.3204, 0.4513] |
| 8 | Compactness | 5.90 | 16.20 | 12.05 | 0.3897 [0.3493, 0.4424] |
| 8 | Both | 8.05 | 18.25 | 11.20 | 0.3920 [0.3453, 0.4333] |
| 4 | Count | 6.65 | 13.60 | 8.95 | 0.3679 [0.3246, 0.4089] |
| 4 | Compactness | 8.55 | 13.90 | 12.95 | 0.4109 [0.3578, 0.4604] |
| 4 | Both | 9.55 | 13.65 | 13.60 | 0.4340 [0.3723, 0.5012] |

With both features, 4 neighbors beat 8 on macro-F1 in 19 of 20 repeats. False calls declined in 19 and tied once. The paired leave-one-lot-out difference in macro-F1 was +0.0710 (−0.0177 to +0.1582) and the change in false positive rate was −9.59 points (−21.74 to +2.63). Repeats reuse the same lots. They measure split sensitivity and supply no new independent observations.

The intervals resample 107 training lots with replacement 10,000 times (NumPy generator seed 20261212). Every draw carries all maps from each sampled lot with the same multiplicity across all eight cells. Recompute pooled metrics and contrasts before taking the 2.5th and 97.5th percentiles. These descriptive intervals condition on fixed out-of-fold calls and omit refitting and multiple-comparison corrections. The two selected features and the 4-neighbor sensitivity result warrant independent confirmation. A sensible next test would freeze the two neighborhoods and evaluate new, disjoint training lots with separate `scratch → loc` and `edge-loc → loc` counts.

## Reproduction

Use the [frozen Q2 interval](evidence/qwen-validation-area/fit.json) `6319/51152 < area ≤ 10583/51592` and the unchanged median and pooled-IQR L1 prototype. Each fold estimates all centers and scales on its fitting lots alone. Connectivity affects grouping only. The perimeter always counts exposed axial edges and ties for largest area use average compactness. The script checks the 790-row training manifest and image hashes, then matches all 110 identities, globally measured features and shared decisions against [#99](evidence/qwen-q2-components/train-oof.csv). The 22 previously inspected development maps have no role here. No model inference, sealed split or GPU is required.

```sh
uv run --frozen python analysis/qwen_q2_factorial.py data/wm811k-lot17 /tmp/q2-factorial
uv run --frozen python -m unittest discover -s analysis -p 'test_qwen_q2*.py' -v
```

The tests can replay the analysis from the committed measurements without PNGs. Separately, SciPy labeling and mask-difference perimeters reproduced the measurements for both neighborhoods on all 110 training images. An independent vectorized prototype implementation with scikit-learn leave-one-group-out and an independent reconstruction of the five-fold splits reproduced 18,480 decisions and the macro-F1 and loc counts in all 168 score rows.
