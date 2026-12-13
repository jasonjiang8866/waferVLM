# Can connected components distinguish Q2 loc maps?

On 110 training maps from 107 lots, adding component count to the global-geometry prototype recovered two more `loc` maps and produced two fewer false `loc` calls. Adding all four component features recovered four more `loc` maps on balance and produced four more false calls. Compactness gave the highest four-class macro-F1 of the eight comparisons. Much of its improvement came from `scratch`. [Per-map out-of-lot predictions](evidence/qwen-q2-components/train-oof.csv) · [Training scores and paired changes](evidence/qwen-q2-components/train-scores.csv)

The [count × compactness follow-up](qwen-q2-factorial.md) tests both features together, compares 4 and 8 neighbors, and repeats grouped five-fold validation on training lots.

## Training lots

Each row below pools one out-of-fold prediction per training image. The 110 maps comprise 16 `center`, 32 `edge-loc`, 37 `loc` and 25 `scratch`. “Global” uses area, defect-centroid radius and elongation over all failed pixels. Each single-feature row adds the named measurement to that baseline.

| Prototype features | Loc hits / 37 | False loc / 73 | Correct / 110 | Four-class macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Area only | 3 | 4 | 33 | 0.2269 |
| Global | 6 | 11 | 40 | 0.3534 |
| Global + largest share | 4 | 10 | 35 | 0.2977 |
| Global + component count | 8 | 9 | 47 | 0.4223 |
| Global + largest compactness | 7 | 11 | 49 | 0.4431 |
| Global + component dispersion | 14 | 18 | 45 | 0.3976 |
| Area + four component features | 8 | 21 | 33 | 0.3075 |
| Global + four component features | 10 | 15 | 43 | 0.3903 |

The count-only addition recovered `a4dd6253078f7f8d103520c7` (lot42865, 48 components) and `ed099cbe3d710c023a7006b7` (lot44897, 38 components). Both had been called `edge-loc`. It retained all six previous `loc` hits, cleared seven false calls and introduced five. Compactness increased correct `scratch` calls from 6/25 to 14/25. Dispersion recovered nine `loc` hits and lost one, but introduced twelve false calls and cleared five. [All eight calls and seven measurements for each image](evidence/qwen-q2-components/train-oof.csv)

With all four features, 15 four-way predictions were corrected and 12 previously correct predictions regressed. Of the five recovered `loc` hits, four had been called `edge-loc` and one `center`. One true `loc` moved the other way, from `loc` to `edge-loc`. The ten new false calls came from five `scratch`, three `edge-loc` and two `center` maps. Six prior false calls cleared. These switches explain why the net gain of four hits alone overstates the improvement.

| Paired example | Lot | True class | Global → global + four | Largest share | Count | Compactness | Dispersion |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `4b4e0ab19214b163d22fa510` | lot47506 | loc | edge-loc → loc | 0.271 | 43 | 0.107 | 0.694 |
| `8d54c21e894c86f5058a46b2` | lot40874 | loc | loc → edge-loc | 0.192 | 49 | 0.219 | 0.777 |
| `10ac4ec885e6e78a6cddd718` | lot40970 | scratch | scratch → loc | 0.249 | 51 | 0.129 | 0.734 |
| `0ec53649d13db8137f18bf16` | lot35243 | scratch | loc → scratch | 0.278 | 47 | 0.073 | 0.720 |

These are the first IDs in sorted order for each of the four `loc` transitions. The per-map CSV includes the unchanged maps, each PNG SHA-256, its excluded lot and the number of maps used to fit its prototypes.

## Exploratory development comparison

After training CV, one fit on all 110 training maps scored the 22 previously inspected development maps from 22 separate lots. Both original baselines reproduce all of [#98's per-map decisions](evidence/qwen-q2-protected/geometry-validation.csv). No development labels enter any fit, feature weighting, cutoff or fold assignment.

| Features | Loc hits / 9 | False loc / 13 | Correct / 22 | Four-class macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Area only | 1 | 0 | 5 | 0.1771 |
| Global | 3 | 4 | 8 | 0.3866 |
| Global + component count | 1 | 2 | 7 | 0.3345 |
| Global + four component features | 4 | 3 | 9 | 0.3743 |

The count-only addition lost two of the three development `loc` hits. The full addition gained two and lost one. Its false calls went from four to three, the opposite direction from the training-lot result. The development subset contains a single `center` map. These counts describe this inspected subset and do not establish a feature choice for eight-class Qwen inference. [All development variants](evidence/qwen-q2-components/development-scores.csv) · [All 22 maps](evidence/qwen-q2-components/development-exploratory.csv)

## Measurements and fit

The image reader verifies the PNG hash and the frozen 256 × 256 RGB rendering. Exact yellow pixels are failures, blue pixels are passing dies, and black pixels are outside the wafer. All features use the original rendering, without smoothing or a minimum component size. Components use 8-neighbor connectivity.

| Feature | Definition |
| --- | --- |
| Largest share | Area of the largest component divided by the total failed area. |
| Component count | Number of connected yellow components, including single pixels. |
| Largest compactness | For a largest component with area A and exposed horizontal and vertical edge count P, compute 4πA/P². Edges against holes and the image border count. Equal-area maxima contribute their mean compactness. |
| Component dispersion | Area-weighted RMS distance of component centroids to the centroid of all failed pixels, divided by the area-equivalent wafer radius √(on-wafer pixels/π). A single component has zero dispersion. |

The Q2 inclusion rule uses exact pixel fractions, `6319/51152 < area ≤ 10583/51592`. The cutoffs were frozen on the original 790-map training manifest before this study and remain fixed across folds. All arms share the [#98 prototype rule](../analysis/qwen_q2_geometry.py). Each class contributes one median per feature. Each distance is the sum of absolute deviations divided by the pooled training IQR of that feature. The original class order resolves exact ties. A missing class or zero IQR in a fit is an error. [Frozen cuts and counts](evidence/qwen-validation-area/fit.json) · [Feature sets, manifest hashes and development fit](evidence/qwen-q2-components/protocol.json)

There are 104 single-map lots and three two-map lots. Every fold excludes all maps from one lot before any median or IQR is computed. Consequently 104 predictions use 109 fitting maps and six use 108. Macro-F1 is the unweighted mean of the four class F1 scores computed over the pooled predictions. Each score-table change column compares individual `loc` calls with the global baseline on the same images.

## Reproduce on CPU

From the repository root, point the commands at a prepared lot17 directory. The default command needs only `train.jsonl` and the PNGs for the four training classes. The optional comparison also reads `validation.jsonl` and the four public development classes.

```sh
uv run --frozen python analysis/qwen_q2_components.py data/wm811k-lot17 /tmp/q2-train
uv run --frozen python analysis/qwen_q2_components.py data/wm811k-lot17 /tmp/q2-both --compare-development
uv run --frozen python -m unittest discover -s analysis -p 'test_qwen_q2*.py' -v
```

The regression suite includes two synthetic maps with identical area, centroid radius and elongation but one versus nine components. It also checks diagonal contact, hole and border perimeters, tied largest components, dispersion weighting, the exact area boundaries, lot exclusion and replay from the published per-map measurements. On the frozen environment the original and refactored #98 scripts produced byte-identical outputs to each other. Against the historical CSV, the maximum absolute feature difference was 1.7 × 10⁻¹⁵ and all 44 baseline calls agreed.

Two independent CPU checks were run on the actual images and tables. SciPy component labeling, centroid measurement and a mask-difference perimeter reproduced the four component features on all 132 maps. Scikit-learn leave-one-group-out splits and a separate vectorized prototype calculation reproduced all 880 training calls and all 176 exploratory calls.
