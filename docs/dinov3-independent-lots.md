# Independent-lot replication of the DINOv3 size comparison

This reservation tests whether the Base LoRA advantage over Small LoRA persists on additional WM-811K lots, and which localized defects change prediction. The 350 maps span 332 duplicate-connected lot groups. All seven supported defect classes have 50 maps each. The eight eligible `near-full` maps in the previous reservation exhausted that class outside the development lots. This cohort can measure false `near-full` calls and cannot estimate `near-full` recall.

## Cohort freeze

The [manifest](evidence/dinov3-independent-lots-v1/manifest.jsonl) and [reservation](evidence/dinov3-independent-lots-v1/reservation.json) identify every source row, raw map, rendered image and lot group. Before choosing samples, the selector quarantines contradictory labels and unions lots linked by identical raw maps across the labeled source. It excludes all 935 development groups (train, validation and test) and all 143 groups from the first holdout. It ranks eligible IDs by SHA-256 of `dinov3-independent-lots-v1:<id>`, takes up to 50 per class, skips duplicate rendered PNGs, and writes the result in ID order. The selection uses source metadata and render hashes only. No models were scored.

To reproduce from the pinned public mirror, run from the checkout using new output directories.

```sh
uv run --frozen python scripts/prepare_public_data.py --trust-pickle --output data/wm811k-lot17
uv run --frozen python -m scripts.reserve_dino_replication --trust-pickle \
  --source data/source/LSWMD.pkl --dataset data/wm811k-lot17 --output data/dino-independent
diff -r docs/evidence/dinov3-independent-lots-v1 data/dino-independent
```

## Scoring protocol fixed before inference

Use the [same twelve selected tensors](../configs/dinov3-size-holdout.json), preprocessing, eight-output argmax, RTX 4090 BF16 and batch size eight. Score each endpoint once on the same ordered maps. The expected total is 4,200 prediction rows. Preserve all eight probabilities, per-endpoint timing, peak allocation and checksum-verified rows for private analysis.

- **Primary comparison.** Report Base minus Small LoRA macro-F1 separately for seeds 17, 42 and 123. Average class F1 over the seven prespecified supported labels. Count predictions of `near-full` as errors on their true class. In each bootstrap resample keep the seven labels fixed and use zero for undefined F1. The earlier eight-class macro-F1 has a different denominator.
- **Uncertainty.** For each seed and method, resample 332 whole lot groups with replacement 10,000 times using NumPy's default generator with seed 20261110. Share group multiplicities between paired models. Report the observed signed difference and its 2.5th and 97.5th bootstrap percentiles. All three seeds share the same cohort.
- **Secondary outcomes.** Report the same paired differences for linear probes, and report accuracy, supported-class recall and the eight-label confusion matrix for each model. Mark `near-full` recall unavailable. Accuracy describes the balanced seven-class sample.
- **Localized defects.** Partition all 50 true `loc` maps into both correct, Base only, Small only, and both wrong for every seed and method. Keep IDs, predictions and probabilities in the private diagnostics. Use the full cohort for the primary result, including seeds with ties or regressions.

Generalization here concerns fresh lots from the same public source. Eight-class replication requires additional independent lots containing `near-full`.

## Running and checking the comparison

Choose `size-replication` and the explicit RTX 4090 on the DINOv3 study workflow. Supply the reviewed main SHA and a public certificate generated for the recipient. Use `openssl x509 -in recipient.pem -outform DER | openssl base64 -A` for the certificate field. The runner tests encryption before allocation. Only the recipient needs the private key.

The runner checks the 12 training exports and the independent manifest before creating a Pod. The 4,200-row archive is encrypted for [local replay](dinov3-private-holdout-replay.md). The accepted comparison uses seven-class macro-F1. The worker's raw metrics retain the original eight-output calculation for integrity checks.
