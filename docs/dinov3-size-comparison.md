# DINOv3 Small and Base on wafer maps

The accepted [Small results](dinov3-holdout-results.md) cover three seeds and two adaptation methods. This extension compares the two official LVD-1689M backbones at the same 16-pixel patch size. The [registry](../src/wafervlm/dinov3_backbones.py) pins each Hub revision, the SHA-256 of its configuration and safetensors files and its parameter count.

| Backbone | Parameters | Feature width | Classification head input |
|---|---:|---:|---:|
| ViT-S/16 | 21,596,544 | 384 | 768 |
| ViT-B/16 | 85,660,416 | 768 | 1,536 |

## CPU acceptance

With approved Hugging Face access and the training dependencies installed, run the preflight in a fresh output directory:

```sh
python scripts/run_dinov3.py preflight --backbone-size base --output results/base-preflight
```

The image check stages the license and pinned weights with a build-only token. A separate offline step loads each backbone, runs a synthetic 256×256 input through each classifier, exports its trainable parameters and compares logits after loading a fresh model. The local compatibility test uses generated fixtures with both official feature widths. Neither check measures wafer accuracy.

Training accepts the same size flag. The default training backbone is Small. Evaluation reads the identity from the sealed training export and checks any explicit size against it. The original Small replay workflow uses its pinned image sources.

## Development comparison

Use the frozen 790/160 split, full 256×256 images, batch 8, ten epochs (990 updates, 7,900 presentations), earliest epoch at maximum validation macro-F1. Pass the frozen linear LR 0.003 and LoRA adapter LR 0.0001 explicitly. LoRA uses head LR 0.001, rank 8, alpha 16 and Q/V in each layer.

1. On RTX 4090, run both sizes and both adaptation methods at seed 17. The historical seed-17 Small training used a 5090.
2. Run Base at seeds 42 and 123 for both methods. Pair with the corresponding frozen 4090 Small models. Report all seeds. Same update budget allows the larger model to consume more compute.
3. Compare Base-LoRA minus Small-LoRA macro-F1 within seed. Report Base-linear minus Small-linear, accuracy, per-class recall, rescued and newly missed loc IDs, trainable parameters, elapsed training time, throughput, peak allocation and lifecycle cost.
4. Freeze endpoint hashes and analysis before scoring on the published 148 maps / 143 lots. Use 10,000 paired lot bootstrap resamples with seed 20261110 and eight fixed classes, scoring undefined F1 as zero. Independent confirmation of a size benefit requires a fresh lot-disjoint set checked for duplicate images.

The [completed seed-17 RTX 4090 comparison](showcase/dinov3-size17/README.md) includes the four selected exports, validation metrics, paired predictions and independent cleanup. [Base seeds 42 and 123 passed offline verification](showcase/dinov3-size-confirmation/README.md). The [frozen holdout results](#paired-results-on-the-published-holdout) cover both sizes at all three seeds.

## Seed-17 GPU validation

On the DINO study workflow select `size17`, the exact main SHA and `NVIDIA GeForce RTX 4090`. The existing DINO ledger, inventory checks, one-create receipt, independent cleanup and 45-minute work / 10-minute cleanup bounds apply. Small comes from the pinned historical image. Actions stages and hashes Base before allocation, then sends the two pinned files to the temporary Pod through the authenticated chunk endpoint. The credential stays on the runner. The overlay digest binds the new training source separately from the underlying image.

All four arms share one Pod. Primary metrics use the selected epoch's batch-8 development predictions. Acceptance rechecks the 160 sample identities, all eight probabilities, 990 updates, 7,900 presentations, earliest best epoch and selected weight hashes. The archive retains the four exports. The report includes both paired accuracy tables, macro-F1 deltas, loc IDs in each outcome, timing and peak training allocation.

## Cross-seed development confirmation

Select `size-confirmation` and the explicit RTX 4090 on the same manual workflow. One temporary Pod trains Base linear and Base LoRA at seeds 42 and 123. Each run uses the seed-17 recipe and its selected epoch's batch-8 predictions. This dispatch produces four new weight exports and 640 new validation predictions.

Before allocation the runner opens the original Small [training archive](https://github.com/jasonjiang8866/waferVLM/actions/runs/44537796019), checks both archive hashes and all four exported file manifests against the frozen endpoints, and validates the original selected-epoch predictions against all 160 map IDs, labels and image hashes. It reuses those four sets of predictions. The seed-17 reference is the separately pinned four-arm 4090 pilot. No additional Small fit or holdout pass is required for this development comparison.

CPU acceptance reports Base minus Small separately for linear and LoRA at each seed. The primary outcome is the signed LoRA macro-F1 difference, reported for all three seeds, including ties and regressions. Each pair also records four correctness counts and the loc IDs in each cell. The phase counts new and reused rows separately. The selected weights were subsequently frozen for the [148-map comparison](#paired-results-on-the-published-holdout).

The [first confirmation dispatch](https://github.com/jasonjiang8866/waferVLM/actions/runs/45856846907) reached the worker's `await-base` phase on a 4090 in EU-RO-1. The first 4 MiB PUT of the 342,662,192-byte Base safetensors file returned HTTP 404. The run ended before training and produced zero predictions. The receipt does not establish the origin of the 404. Lifecycle estimate US$0.06847 / 4.57 minutes. [Independent cleanup](https://github.com/jasonjiang8866/waferVLM/actions/runs/45857959050) verified absence twelve consecutive times.

The Base transfer uses 1 MiB authenticated chunks after this observation. A 404 records the reachability of the authenticated worker and retries the identical range and digest, up to three attempts in total per chunk. The worker checks replayed bytes and the complete pinned file digest before training.

## Frozen Small/Base comparison on the published holdout

A [separate replication cohort](dinov3-independent-lots.md) reserves fresh lots for scoring after this comparison.

The [twelve selected weights](../configs/dinov3-size-holdout.json) cover seeds 17, 42 and 123, both backbone sizes, and both linear and Q/V LoRA adaptation. Use the paired 4090 Small and Base fits from the seed-17 pilot. For seeds 42 and 123, pair the original Small 4090 fits with the Base 4090 confirmation fits. The runner checks the three original archive hashes, the source of each export and all twelve selected tensor hashes before allocation.

The manual `size-holdout` phase runs each frozen model once in a fresh process on the same RTX 4090 using CUDA BF16 and batch size eight. It reads the existing 148 maps from 143 lot groups and emits 1,776 predictions. Epoch, threshold and label order are fixed before scoring. The primary comparison is Base minus Small macro-F1 within each LoRA seed. Report the three signed differences, including ties and regressions. The corresponding linear comparison and accuracy differences are secondary. Intervals use 10,000 paired lot-group bootstrap resamples, seed 20261110, eight fixed classes and zero F1 for undefined classes.

CPU acceptance joins IDs, image hashes and true labels, checks all eight probabilities for every prediction and reconstructs the metrics. The retained Actions artifact contains aggregate scores, paired intervals, checksums and cleanup receipts. Per-map predictions are used on the temporary runner for acceptance. This is a comparison on the previously published holdout. A fresh set of lots is needed for independent replication.

## Paired results on the published holdout

Twelve frozen models produced 1,776 predictions on the same 148 maps. Differences are Base minus Small within each training seed. The 95% percentile intervals use 10,000 paired bootstrap resamples of whole lots. Accuracy differences are in percentage points (pp).

| Method | Seed | Small macro-F1 | Base macro-F1 | Δ macro-F1 [95% CI] | Correct (Small / Base) | Δ accuracy in pp [95% CI] |
|---|---:|---:|---:|---|---:|---|
| LoRA | 17 | 0.769626 | 0.817531 | +0.047904 [-0.011659, +0.108595] | 112 / 120 | +5.41 [-0.68, +12.08] |
| LoRA | 42 | 0.807057 | 0.817064 | +0.010007 [-0.053379, +0.075545] | 118 / 120 | +1.35 [-5.41, +8.22] |
| LoRA | 123 | 0.769831 | 0.828628 | +0.058797 [-0.010970, +0.128526] | 113 / 121 | +5.41 [-2.05, +13.01] |
| Linear | 17 | 0.769054 | 0.807403 | +0.038349 [-0.024571, +0.100657] | 112 / 118 | +4.05 [-2.07, +10.60] |
| Linear | 42 | 0.727930 | 0.796178 | +0.068248 [+0.010262, +0.126814] | 106 / 116 | +6.76 [+0.67, +13.42] |
| Linear | 123 | 0.750038 | 0.805519 | +0.055481 [-0.007563, +0.117097] | 108 / 118 | +6.76 [+0.00, +13.79] |

Base LoRA scored higher at all three seeds. All three primary intervals include zero. Among the secondary linear comparisons, only seed 42 has a macro-F1 interval entirely above zero. All seeds used the same 143 lots. Independent confirmation requires a separately reserved set of lots.

The RTX 4090 lifecycle cost estimate was **US$0.2433** over **16.24 minutes**, including cleanup. The primary and independent checks confirmed Pod absence 3 and 12 consecutive times. [GPU run](https://github.com/jasonjiang8866/waferVLM/actions/runs/46458846859) · [Independent cleanup](https://github.com/jasonjiang8866/waferVLM/actions/runs/46462482175)
