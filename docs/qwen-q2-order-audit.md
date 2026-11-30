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

## Next model comparison

The candidate has no measured model score. A follow-up can train this single candidate for 99 updates with seed 17 and the original runtime, dataset and LoRA initialization. Verify the initial-weight hash, observed epoch hash, all gradient checks and validation identities before comparing with the two archived arms. Against the control, look for more than 1/9 Q2 loc hits, at most 8 false loc calls and macro-F1 at least 0.649962 (use the unrounded control score). Report near-full recall against 11/20 and all 20 true-random predictions alongside those outcomes. This remains a development comparison on the same 160 maps. The 148 reserved-lot images stay outside model selection. [Pilot protocol and results](qwen-q2-pilot.md)

## Reproduce on CPU

The control CSV projects the frozen train manifest to ID and label in the exact observed control order. The order replay verifies the serialized control and original matched permutations against the archived digests, including the final six-map update. The validation replay checks prediction hashes and identities. The test recovers each wafer tile from the committed plate and compares it with the frozen PNG hash in display order. [Observed control IDs and labels](evidence/qwen-q2-audit/control-order.csv) · [Original run and artifact digests](evidence/qwen-q2-pilot/receipt.json)

```sh
uv run --frozen python analysis/qwen_q2_errors.py /tmp/qwen-audit
uv run --frozen python analysis/qwen_q2_order.py /tmp/qwen-audit
uv run --frozen python -m unittest discover -s analysis -p test_qwen_q2.py -v
```

With the [prepared public lot17 dataset](../scripts/prepare_public_data.py), regenerate the plate and verify every training label against the source manifest.

```sh
uv run --frozen python analysis/qwen_q2_errors.py /tmp/qwen-audit --dataset data/wm811k-lot17
uv run --frozen python analysis/qwen_q2_order.py /tmp/qwen-audit --train-manifest data/wm811k-lot17/train.jsonl
```

### Running the candidate

Select `protected` in the Q2 workflow's **arm** input and supply the exact reviewed revision. The default `confirm_paid=false` runs the inventory and ledger checks on main. A paid dispatch requires explicit authorization for the protected candidate and its cumulative Q2 time allowance. The original paired option keeps its 100-minute cap. Both use the same campaign concurrency group and independent cleanup workflow. [Manual Q2 workflow](../.github/workflows/qwen-q2.yml)

The existing dispatch helper accepts `--protected` for a read-only preflight and `--protected --paid` for an authorized run. Each submit uses a new receipt directory.

The candidate consumes at most 45 minutes from allocation intent for startup, dataset preparation, training, validation and artifact retrieval, with ten minutes reserved for cleanup. Its proposed cumulative Q2 allowance is 130 minutes and US$5, including the previously reconciled 72.35 minutes and estimated US$1.0840. The controller checks the earlier run’s primary and independent receipts and allows a single protected-arm intent. GPU pricing and regions are checked at dispatch.

The worker verifies both exact permutations against the frozen training IDs, checks the initial LoRA hash before its first optimizer step, and exports the observed order, trained adapter and 160 validation predictions. The controller pins the historical train/evaluation settings, package versions, model and processor identities. The result records the GPU and driver for hardware comparison. It recomputes the three prespecified quality gates and separately reports whether near-full recall reaches 11/20 and Q2 loc hits reach 5/9. A complete run can miss a quality target.

To run the candidate directly in the pinned Qwen training image with the reviewed checkout and prepared dataset:

```sh
PYTHONPATH=src python analysis/qwen_q2_candidate.py data/wm811k-lot17 outputs/q2-protected
```
