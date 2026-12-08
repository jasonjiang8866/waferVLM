# Why did Qwen lose near-full recall?

On the 160-map seed-17 validation split, the matched order corrected 10 control errors and introduced 32. Both arms were correct on 73 maps and wrong on 45. Ten of the newly wrong maps were true near-full wafers, and every one changed from near-full to random. [All 160 paired predictions, lots, area counts and six historical predictions](evidence/qwen-q2-audit/paired-validation.csv) · [Control confusion matrix](evidence/qwen-q2-audit/confusion-control.csv) · [Matched confusion matrix](evidence/qwen-q2-audit/confusion-matched.csv)

| Observed predictions | Control | Matched |
| --- | ---: | ---: |
| True near-full called near-full | 11/20 | 1/20 |
| True near-full called random | 3/20 | 19/20 |
| True random called near-full | 0/20 | 0/20 |
| True random called random | 15/20 | 11/20 |
| All maps called random | 20/160 | 31/160 |

The ten regressions span nine lots. Their yellow-pixel fractions cover 72.26%–96.08% of the on-wafer area, all in the highest training-defined area bin. The six earlier checkpoints (three seeds, steps 200 and 250) correctly classified these same ten maps in 58 of 60 recorded predictions. The observations share maps and training runs. They establish that earlier checkpoints could recognize these wafers. The pilot alone cannot identify which changes to the training order caused the regressions. [Per-checkpoint counts and both arms’ full near-full/random breakdown](evidence/qwen-q2-audit/validation-summary.json)

![All 20 true near-full validation wafers, each with lot, ID prefix, defect area and both pilot predictions](evidence/qwen-q2-audit/near-full.png)

Each tile contains the full 256 × 256 rendering. The rows start with all ten regressions, followed by nine maps both arms missed and the one both classified correctly. The complete IDs and exact pixel counts are in the paired CSV. The area denominator excludes the black background.

## A candidate order with fixed near-full positions

The candidate reuses the same 790 training IDs, the same 37 ordered pairs and **the same optimizer update for each pair** as the observed matched arm. Each anchor immediately precedes its peer. All 90 near-full maps keep their exact control microbatch position, including position within the update. The construction uses only the training order, training labels and frozen pairs. A changed update below is measured against the observed control.

| Order change against control | Observed matched | Candidate (CPU replay) |
| --- | ---: | ---: |
| Updates with different member IDs | 94/99 | 60/99 |
| Updates with different class counts | 92/99 | 56/99 |
| Unpaired maps in a different position | 640/716 | 36/716 |
| Unpaired maps in a different update | 441/716 | 30/716 |
| Near-full maps in a different position | 80/90 | 0/90 |
| Near-full maps in a different update | 47/90 | 0/90 |

Within each assigned update, place the pair in adjacent slots that spare near-full maps and displace the fewest unpaired maps. Prefer an exact positional match, then the original matched offset, then the earlier slot. Refill vacancies with displaced maps from the same update first. For any update with a net gain of *k* paired slots, at least *k* unpaired maps must leave to keep its size fixed. Summing these positive differences gives 30. This construction reaches that lower bound **for the frozen pair-to-update assignment**. The final update contains six maps in both arms and in the candidate. [Order counts and digests](evidence/qwen-q2-audit/order-summary.json) · [790-ID candidate order](evidence/qwen-q2-audit/candidate-order.json)

## Protected-order GPU result

The protected order completed 99 seed-17 optimizer updates on an RTX 5090 with 99 nonzero gradient checks. The archived control and matched arms used an RTX 4090. All three used the same initial LoRA weights, 790 training IDs, pinned recipe, driver (595.112.07) and 160 development maps. The different GPUs limit causal attribution to training order. [Training and validation receipt](evidence/qwen-q2-protected/receipt.json) · [Original two-arm receipt](evidence/qwen-q2-pilot/receipt.json)

| Development metric | Control | Matched | Protected |
| --- | ---: | ---: | ---: |
| Correct / 160 | 105 | 83 | 80 |
| Macro-F1 | 0.649962 | 0.494953 | 0.459147 |
| Q2 `loc` correct / 9 | 1 | 5 | 1 |
| False `loc` calls / 140 other maps | 8 | 23 | 3 |
| All `loc` correct / 20 | 7 | 10 | 5 |
| `near-full` correct / 20 | 11 | 1 | 1 |
| `random` correct / 20 | 15 | 11 | 12 |

Q2 denotes the second training-defined defect-area bin. The protected arm met the false-`loc` limit (at most 8). It missed the other two prespecified gates, which required more target hits and macro-F1 at least equal to the unrounded control score. Even the single correct Q2 map differed between protected and control. The pilot ends at seed 17. [Raw protected predictions](evidence/qwen-q2-protected/predictions.jsonl) · [All three calls for each map](evidence/qwen-q2-protected/paired-validation.csv)

The candidate took 28.25 minutes from allocation intent to confirmed absence, with an estimated cost of US$0.659 including disk. Cumulative Q2 usage reached 100.61 of 130 minutes and an estimated US$1.743 of US$5. Primary and independent cleanup each recorded three consecutive absence checks. [GPU run](https://github.com/jasonjiang8866/waferVLM/actions/runs/46728192488) · [Independent cleanup](https://github.com/jasonjiang8866/waferVLM/actions/runs/46733789738)

### Which maps regressed?

Of the 105 maps the control classified correctly, 21 regressed under both orders, 11 under matched alone and 16 under protected alone. Each row below counts only maps that the control got right. [Class counts and historical checkpoint comparison](evidence/qwen-q2-protected/summary.json)

| True class | Both orders missed | Matched alone missed | Protected alone missed |
| --- | ---: | ---: | ---: |
| center | 3 | 1 | 1 |
| donut | 1 | 0 | 2 |
| edge-loc | 0 | 6 | 2 |
| edge-ring | 0 | 1 | 0 |
| loc | 1 | 1 | 2 |
| near-full | 9 | 1 | 1 |
| random | 5 | 1 | 3 |
| scratch | 2 | 0 | 5 |

The 21 shared regressions span 19 lots. Fifteen were correctly classified by **all six** archived checkpoints (seeds 17, 42 and 123 at steps 200 and 250). Each paired order called 19 of 20 true `near-full` maps `random`, with 18 such errors on the same maps. The five protected-only `scratch` regressions all became `edge-loc`. These are paired observations on the same images. [Per-map calls](evidence/qwen-q2-protected/paired-validation.csv) · [Individual historical checkpoint calls](evidence/qwen-q2-audit/paired-validation.csv)

### Do defect position and shape distinguish the Q2 classes?

The nine Q2 `loc` maps show a different pattern. Three were missed by all six historical checkpoints and none was right at all six. The protected arm called seven of the nine `edge-loc`. Across the six historical checkpoints, the most frequent wrong calls were `center` (17) and `scratch` (12), followed by `edge-loc` (7). The 54 calls share nine maps and six checkpoints. [Q2 counts](evidence/qwen-q2-protected/summary.json)

A CPU diagnostic compared `loc`, `center`, `edge-loc` and `scratch` within the frozen Q2 area bin. On 110 training maps it fitted a median prototype per class. Each development map was assigned to the closest prototype by summed absolute distance, with each feature scaled by its training interquartile range. The area-only rule used the yellow fraction of the wafer. The spatial rule added (1) distance from the defect centroid to the wafer centroid, divided by the area-equivalent wafer radius, and (2) elongation, the difference between the two eigenvalues of the defect pixel covariance divided by their sum. Both features use all failed pixels, including disconnected ones. The four-way diagnostic scores 22 maps from 22 lots. [Training counts and frozen prototypes](evidence/qwen-q2-protected/geometry-fit.json) · [All 22 measurements and predictions](evidence/qwen-q2-protected/geometry-validation.csv)

| Within Q2, four-way comparison | Area alone | Area + position + elongation |
| --- | ---: | ---: |
| Correct overall / 22 | 5 | 8 |
| Center correct / 1 | 0 | 1 |
| Edge-loc correct / 8 | 1 | 2 |
| Loc correct / 9 | 1 | 3 |
| Scratch correct / 4 | 3 | 2 |
| False loc calls / 13 other maps | 0 | 4 |

Two additional `loc` hits came with four additional false `loc` calls. On this small subset, position and elongation alone offer limited separation. The four-way diagnostic has a different set of possible labels from the eight-way VLM. Its performance does not justify a change to the VLM decision rule or another paid run of the protected order. All measurements use the public training and development splits.

The CPU follow-up measures connected components and compares all eight prototype variants by leaving out one training lot at a time. [Component ablations and per-map results](qwen-q2-components.md)

## Reproduce on CPU

The control CSV projects the frozen train manifest to ID and label in the exact observed control order. The order replay verifies the serialized control and original matched permutations against the archived digests, including the final six-map update. The validation replay checks prediction hashes and identities. The test recovers each wafer tile from the committed plate and compares it with the frozen PNG hash in display order. [Observed control IDs and labels](evidence/qwen-q2-audit/control-order.csv) · [Original run and artifact digests](evidence/qwen-q2-pilot/receipt.json)

```sh
uv run --frozen python analysis/qwen_q2_errors.py /tmp/qwen-audit
uv run --frozen python analysis/qwen_q2_order.py /tmp/qwen-audit
uv run --frozen python analysis/qwen_q2_protected_results.py /tmp/qwen-protected
uv run --frozen python -m unittest discover -s analysis -p test_qwen_q2.py -v
```

With the [prepared public lot17 dataset](../scripts/prepare_public_data.py), regenerate the plate, check the training labels and replay the spatial diagnostic.

```sh
uv run --frozen python analysis/qwen_q2_errors.py /tmp/qwen-audit --dataset data/wm811k-lot17
uv run --frozen python analysis/qwen_q2_order.py /tmp/qwen-audit --train-manifest data/wm811k-lot17/train.jsonl
uv run --frozen python analysis/qwen_q2_geometry.py data/wm811k-lot17 /tmp/qwen-protected
```

### Original dispatch protocol

Select `protected` in the Q2 workflow's **arm** input and supply the exact reviewed revision. The default `confirm_paid=false` runs the inventory and ledger checks on main. A paid dispatch requires explicit authorization for the protected candidate and its cumulative Q2 time allowance. The original paired option keeps its 100-minute cap. Both use the same campaign concurrency group and independent cleanup workflow. [Manual Q2 workflow](../.github/workflows/qwen-q2.yml)

The existing dispatch helper accepts `--protected` for a read-only preflight and `--protected --paid` for an authorized run. Each submit uses a new receipt directory.

The candidate consumes at most 45 minutes from allocation intent for startup, dataset preparation, training, validation and artifact retrieval, with ten minutes reserved for cleanup. Its approved cumulative Q2 allowance was 130 minutes and US$5, including the previously reconciled 72.35 minutes and estimated US$1.0840. The controller checks the earlier run’s primary and independent receipts and allows a single protected-arm intent. GPU pricing and regions are checked at dispatch.

The worker verifies both exact permutations against the frozen training IDs, checks the initial LoRA hash before its first optimizer step, and exports the observed order, trained adapter and 160 validation predictions. The controller pins the historical train/evaluation settings, package versions, model and processor identities. The result records the GPU and driver for hardware comparison. It recomputes the three prespecified quality gates and separately reports whether near-full recall reaches 11/20 and Q2 loc hits reach 5/9. A complete run can miss a quality target.

To run the candidate directly in the pinned Qwen training image with the reviewed checkout and prepared dataset:

```sh
PYTHONPATH=src python analysis/qwen_q2_candidate.py data/wm811k-lot17 outputs/q2-protected
```
