# waferVLM

**Turn wafer test maps into defect-pattern labels with compact vision and vision-language models.**

[Wafer Daily](https://jasonjiang8866.github.io/waferVLM/) shows one image from each dataset every day. [Microscope](https://jasonjiang8866.github.io/waferVLM/explorer.html) lets you inspect SEM samples and overlay their segmentation masks where available.

**Data collection / 数据收集:** [Wafer and semiconductor image sources](data_sources/README.md)
collects licensed SEM images/masks, photoluminescence and EBSD data alongside
wafer-map sources, with small attributed samples, reproducible downloads and a
10 GB approval gate for Global Volume imports.

A semiconductor wafer contains many individual chips, called **dies**. A **wafer map** records their test results at each location: **yellow = defective, blue = good, black = outside the wafer**. Failed dies can form recognizable spatial patterns, such as a ring, a local patch, or a scratch-like trace.

waferVLM gives [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) a map and a fixed classification question, then returns one of eight pattern labels. A small LoRA adapter teaches the model this task. The current experiment classifies appearance; it does not establish the manufacturing root cause.

The new **DINOv3 ViT-S/16 comparison** reads the same maps with a vision encoder and an eight-class prediction head. A frozen-backbone linear baseline measures what its pretrained features already know; vision-side LoRA measures the benefit of adapting those features.

## Qwen on 148 maps from unseen lots

The released Qwen adapter (seed 17, step 250) classified **104/148 maps correctly (70.27%, macro-F1 0.7119)** across 143 held-out WM-811K lot groups. The original Qwen3.5-0.8B classified 20/148 correctly (13.51%, macro-F1 0.0305). All six adapters returned a valid defect label for every map.

| Training seed | Step 200 macro-F1 | Step 250 macro-F1 | Paired 95% interval for change |
|---|---:|---:|---:|
| 17 (exploratory) | 0.7059 | 0.7119 | [−0.0600, +0.0700] |
| 42 (confirmation) | 0.6500 | 0.6026 | [−0.1229, +0.0249] |
| 123 (confirmation) | 0.7035 | 0.6890 | [−0.0897, +0.0619] |

Both confirmation seeds scored lower at step 250. All three lot-level intervals include zero. [Full holdout results, per-map predictions and compute cost](docs/qwen-holdout-results.md)

## Qwen validation across training seeds

**Training from step 200 to 250 improved macro-F1 for exploratory seed 17. Both independent confirmation seeds scored lower at step 250.** Each checkpoint was evaluated three times on the same 160 wafer maps. The table uses the first pass for every checkpoint, as specified before evaluation.

| Training seed | Step 200 macro-F1 | Step 250 macro-F1 | Change (250 − 200) |
|---|---:|---:|---:|
| 17 (exploratory) | 0.7443 | 0.7740 | +0.0297 |
| 42 (confirmation) | 0.7081 | 0.6229 | -0.0852 |
| 123 (confirmation) | 0.7982 | 0.7440 | -0.0541 |

All 18 passes and 2,880 predictions were independently verified. Repeats ran across RTX 4090 and RTX PRO 6000 MIG hosts. [All repeat scores and hardware details](docs/vlm-repeat-results.md) · [Evaluation protocol](docs/seed-confirmation-plan.md)

![Checkpoint-250 inference examples: one real scratch map correctly labeled scratch, and another misclassified as loc.](docs/showcase/checkpoint-250/inference.png)

These are **recorded checkpoint-250 validation predictions**, including a mistake. [Inspect the full prompt, sample IDs, original predictions and reproduction steps](docs/showcase/checkpoint-250/README.md).

On the same 160 development maps, a one-epoch seed-17 pilot compared three training orders. Area matching raised correct calls on nine target `loc` maps from 1 to 5, while macro-F1 fell from 0.6500 to 0.4950. Keeping every `near-full` training map in its original position gave 1/9 target hits, 1/20 `near-full` hits and 0.4591 macro-F1. This candidate missed two of three quality gates. [Original paired pilot](docs/qwen-q2-pilot.md#seed-17-results) · [Protected-order result and per-map comparison](docs/qwen-q2-order-audit.md#protected-order-gpu-result)

## Eight defect-pattern labels

![Eight real WM-811K wafer maps explaining center, donut, edge-loc, edge-ring, loc, near-full, random and scratch.](docs/showcase/checkpoint-250/label-atlas.png)

The labels above are **dataset annotations**. These examples were selected for visible morphology, not prediction success. Normal (`none`) and unknown defects are outside this eight-class experiment.

## DINOv3 vision fine-tuning on seed 17

The [2026-11-15 RTX 5090 run](https://github.com/jasonjiang8866/waferVLM/actions/runs/43716864164) completed all six seed-17 trials: three learning rates per DINOv3 arm, **10 epochs / 990 optimizer updates each**. Both selected models were reloaded in fresh processes, and the temporary Pod was independently verified absent.

| Model · same 160 validation maps | Correct | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Qwen3.5-0.8B · seed 17, checkpoint 250 | 125/160 | 78.125% | 0.773992 |
| DINOv3 · frozen backbone + linear head | 134/160 | 83.750% | 0.836449 |
| **DINOv3 · Q/V LoRA + linear head** | **139/160** | **86.875%** | **0.867173** |

LoRA adds **3.125 percentage points of accuracy / 0.030724 macro-F1** over the DINOv3 linear baseline. Against the recorded Qwen predictions it adds **8.750 points / 0.093180 macro-F1**. These are **single-seed, validation-selected development results**, not final test results or a compute-matched architecture comparison. The original primary table is preserved. [Three-seed development confirmation](docs/dinov3-confirmation-results.md) and [the frozen 148-map holdout evaluation](docs/dinov3-holdout-results.md) are complete; their results are reported separately.

Selected learning rates: linear **0.003** (epoch 10); LoRA **0.0001**, head **0.001** (epoch 5). The table and images use the original selected predictions at batch size 8. Fresh-process evaluation at batch size 1 changes 2 linear predictions and 1 LoRA prediction: accuracy is unchanged, while macro-F1 becomes **0.835856 / 0.867110**. Reloading therefore does not establish exact prediction parity.

[Full six-trial results, reload differences and cost evidence](docs/dinov3-seed17-results.md) · [Complete predictions and class probabilities in Git](docs/showcase/dinov3-seed17/README.md#complete-predictions-and-probabilities) · [Download selected heads/adapters and complete run evidence](https://github.com/jasonjiang8866/waferVLM/actions/runs/43716864164/artifacts/14163676440) (Actions retention: 2027-02-13).

### Where the seed-17 Small LoRA scores come from

These three runs scored the same 160 development maps at batch size 8.

| Training GPU | Prediction source | Selected weights (SHA-256 prefix) | Correct | Macro-F1 |
|---|---|---|---:|---:|
| RTX 5090 | [Selected training epoch on 5090](https://github.com/jasonjiang8866/waferVLM/actions/runs/43716864164) | `4cc6b86b051a` | 139/160 | 0.867173 |
| RTX 5090 | [Same weights reloaded on 4090, first confirmation pass](https://github.com/jasonjiang8866/waferVLM/actions/runs/44537796019) | `4cc6b86b051a` | 140/160 | 0.873125 |
| RTX 4090 | [Independent Small fit for the Small/Base pilot on 4090](https://github.com/jasonjiang8866/waferVLM/actions/runs/45728043478) | `9d77a3e7c7e0` | 140/160 | 0.873125 |

Reloading on the 4090 changed two labels and gained one correct map. The independently trained 4090 model produced the same 160 labels as that reload. The separate batch-1 latency diagnostic is reported above. [Changed sample IDs](docs/dinov3-confirmation-results.md#preserve-the-historical-primary-result)

## Does a larger DINOv3 improve wafer classification?

On 160 development maps, **ViT-B/16 LoRA beat ViT-S/16 LoRA in all three seeds**. Base classified **144, 143 and 144** maps correctly at seeds 17, 42 and 123, compared with **140, 139 and 138** for Small. Paired macro-F1 gains were **+0.0272, +0.0259 and +0.0411**. All models selected their epoch on this development split. [Three-seed results, loc misses and per-map predictions](docs/showcase/dinov3-size-confirmation/README.md).

On the published 148-map holdout, Base LoRA gained **+0.0479, +0.0100 and +0.0588 macro-F1** over Small for seeds 17, 42 and 123. All three 95% paired lot-bootstrap intervals include zero. [Six comparisons, intervals and compute cost](docs/dinov3-size-comparison.md#paired-results-on-the-published-holdout).

## DINOv3 across training seeds

The 2026-11-19 confirmation completed **18/18 fresh-process validation passes** on an RTX 4090. LoRA improves accuracy and macro-F1 in all three seeds; seeds 42/123 use the frozen seed-17 learning rates and training budget. Repeated processes have zero label changes for each fixed model.

| Seed | Linear accuracy | LoRA accuracy | LoRA − linear | Macro-F1 gain |
|---|---:|---:|---:|---:|
| 17 | 83.750% | 87.500% | +3.750 pp | +0.036676 |
| 42 | 81.875% | 86.875% | +5.000 pp | +0.057316 |
| 123 | 81.250% | 86.250% | +5.000 pp | +0.052623 |

All three LoRA models rescue the same **6/16 Qwen common errors**, including **3/7 loc maps**. Four loc maps remain wrong for all six DINO models. The historical seed-17 primary score above remains unchanged; the new seed-17 LoRA process changes two labels, gaining one correct map. These results support development-set consistency. The separate, frozen unseen-lot evaluation below now has **888/888 predictions accepted**.

[Full paired results and limitations](docs/dinov3-confirmation-results.md) · [Six confusion matrices, all predictions and class probabilities](docs/showcase/dinov3-confirmation-validation/README.md) · [Six weight hashes frozen before holdout](docs/evidence/dinov3-six-endpoints.json)

## DINOv3 on the same 148 unseen-lot maps

All six frozen models were evaluated **once each** on 148 maps / 143 lot groups: **888/888 predictions**, with image hashes, labels, eight-class probabilities and independent Pod cleanup verified. The earlier validation remains **18/18 passes / 2,880 rows**; no validation process or training job was repeated for this evaluation.

| Seed | Linear accuracy | LoRA accuracy | LoRA − linear | Macro-F1 gain | Accuracy gain: paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 17 | 75.68% | 77.03% | +1.35 pp | +0.01160 | [−4.03, +6.76] pp |
| 42 | 71.62% | 79.73% | +8.11 pp | +0.07913 | [+2.01, +14.38] pp |
| 123 | 72.97% | 76.35% | +3.38 pp | +0.01979 | [−2.70, +9.52] pp |

LoRA's overall gain has the same direction in **3/3 seeds on both datasets**. Only seed 42's holdout intervals exclude zero for both accuracy and macro-F1. This supports a consistent direction, with substantial uncertainty about the gain in the other seeds; no winning seed or checkpoint is selected from this set.

The prespecified **seed-17 LoRA versus published Qwen seed-17 step-250** comparison is **77.03% versus 70.27%** (macro-F1 **0.78065 versus 0.71185**). DINO alone gets 23 maps right, Qwen alone 13; both get 91 right and 21 wrong. The accuracy difference is **+6.76 pp**, with a lot-group paired 95% interval of **[−1.32, +14.69] pp**. Both metric intervals include zero, and the training budgets/output methods differ.

`loc` remains difficult: LoRA recall is **50% / 55% / 45%**, versus linear **60% / 20% / 30%**. Seed-17 LoRA matches Qwen's 50% loc recall, rescuing three of Qwen's loc misses but losing three Qwen-correct loc maps. Five holdout loc maps are wrong for all six DINO models.

![DINOv3 on 148 unseen-lot maps: six confusion matrices, true labels on X and predicted labels on Y.](docs/showcase/dinov3-confirmation-holdout/confusion-matrices.png)

[Holdout findings, limitations and cleanup](docs/dinov3-holdout-results.md) · [All metrics, intervals, time and memory](docs/showcase/dinov3-confirmation-holdout/README.md) · [148 paired rows](docs/showcase/dinov3-confirmation-holdout/paired-per-image.csv) · [888 predictions and eight-class probabilities](docs/showcase/dinov3-confirmation-holdout/predictions)

### How many mistakes reach an engineer with a 10% review budget?

On the 148 previously scored holdout maps, sending the 14 lowest-confidence predictions for review surfaced **12/34, 7/30 and 10/35** LoRA errors for seeds 17, 42 and 123. Randomly reviewing 14 maps would capture 9.46% of errors in expectation. The confidence queues captured 23–35%, but only **2/10, 0/9 and 2/11** true `loc` misses. Human review outcomes have yet to be measured. [Retrospective results, all six models and actual wafer examples](docs/showcase/dino-review-queue/README.md)

## Where does DINOv3 get confused on the development set?

On the **16 maps missed by all six Qwen checkpoints**, DINOv3 linear rescues **7** and vision LoRA **6**. Both rescue **3 of the 7 shared `loc` misses**; four remain difficult. This Qwen-selected diagnostic subset differs from the full 160-map comparison. [Exact paired counts, all IDs, real loc images and morphology review](docs/showcase/dinov3-qwen-paired/README.md). [The subsequent cross-seed confirmation](docs/dinov3-confirmation-results.md) reports 18/18 validation passes. The [unseen-lot evaluation](docs/dinov3-holdout-results.md) records all 888 predictions.

Read **columns as true labels** and **rows as predicted labels**. Each column contains 20 maps; each non-empty cell shows a real input, the complete count and the percentage of its true class. The selected LoRA model gets **139/160** correct. Its weakest class is `loc` (**13/20 correct**), followed by `edge-loc` (**15/20**).

[![DINOv3 LoRA wafer-map confusion matrix: X is true label, Y is predicted label; counts cover all 160 validation maps.](docs/showcase/dinov3-seed17/lora-image-confusion-matrix.png)](docs/showcase/dinov3-seed17/lora-image-confusion-matrix.png)

[Full-size matrix](docs/showcase/dinov3-seed17/lora-image-confusion-matrix.png) · [Accessible count table and thumbnail IDs](docs/showcase/dinov3-seed17/README.md) · [Linear-baseline matrix](docs/showcase/dinov3-seed17/linear-image-confusion-matrix.png) · [All 160 LoRA predictions and probabilities](docs/showcase/dinov3-seed17/predictions.jsonl)

Every validation map contributes to the counts. Thumbnails use the lowest sample ID in each cell, without confidence filtering. An eight-way classifier cannot produce an invalid label by construction; its zero-invalid row is not an additional quality gain.

### Same wafer, two model predictions

DINOv3 LoRA corrects **22** Qwen mistakes, but misses **8** maps that Qwen gets right. Both models get **117** right and **13** wrong. The examples below show up to three lowest IDs in each category, including regressions and shared mistakes.

![Paired Qwen and DINOv3 LoRA predictions on real wafer maps: both correct, only Qwen correct, only DINOv3 correct and both wrong.](docs/showcase/dinov3-seed17/paired-examples.png)

### Previous Qwen checkpoint-250 confusion matrix

<details>
<summary>Expand the Qwen validation matrix and its original interpretation</summary>

**125 of 160 validation maps classified correctly · 78.125% accuracy · 0.773992 macro-F1 · 0 invalid outputs.**

Read **columns as true labels** and **rows as predicted labels**. Every column contains 20 maps. Each non-empty cell shows one actual input, its full sample count and its share of that true class. The teal diagonal is correct; orange cells show mistakes. For example, **3/20 true `loc` maps were predicted `scratch`**, while **1/20 true `scratch` maps was predicted `loc`**.

[![Checkpoint-250 image confusion matrix with true labels on the horizontal axis and predicted labels on the vertical axis.](docs/showcase/checkpoint-250/image-confusion-matrix.png)](docs/showcase/checkpoint-250/image-confusion-matrix.png)

[Open the full-size matrix](docs/showcase/checkpoint-250/image-confusion-matrix.png) · [Accessible count table and selection rules](docs/showcase/checkpoint-250/README.md#accessible-count-table) · [All 160 recorded predictions](docs/showcase/checkpoint-250/predictions.jsonl)

Counts cover the **entire validation split**, not just the displayed thumbnails. Each matrix thumbnail is the lowest sample ID in its cell. Validation was used to select this checkpoint; this showcase is **not a test or final-holdout evaluation**.

</details>

## Qwen checkpoints and model download

**Released Qwen checkpoint (seed 17).** validation selected **checkpoint-250** after continuing the released full checkpoint 200 to 300 at constant LR 5e-5. On the same 160 validation maps, step 250 reached **78.125% accuracy / 0.773992 macro-F1**, with **0 invalid outputs**. The later unseen-lot evaluation scored this released checkpoint on 148 additional maps.

**Download:** [continuation-300-v1 Release](https://github.com/jasonjiang8866/waferVLM/releases/tag/continuation-300-v1) — selected inference adapter, full resumable 250/300 checkpoints, raw predictions, reports and SHA256 checks. See [results and recovery instructions](docs/continuation-300-results.md). The earlier [checkpoint-200 Release](https://github.com/jasonjiang8866/waferVLM/releases/tag/checkpoint-200-v1) remains available.

| Same 160 validation maps | Step 200 re-evaluated | Step 250 selected | Step 300 |
|---|---:|---:|---:|
| Accuracy | 75.000% | 78.125% | 78.750% |
| Macro-F1 | 0.744294 | **0.773992** | 0.767765 |
| Answer-token loss | 0.210619 | **0.165309** | 0.169867 |
| Invalid outputs | 0/160 | 0/160 | 0/160 |

![Continuation learning curves](docs/figures/continuation-300-learning-curves.png)

The unchanged step-200 adapter changed five predictions relative to its historical GPU/host run. That cross-run macro-F1 difference (0.026833) is similar to the continuation gain (0.029697); this does not yet establish a robust improvement. The historical **64.375% test accuracy / 0.636059 macro-F1** belongs to checkpoint 200 only, not checkpoint 250 or 300.

**Diagnostics:** [recovered performance evidence](docs/checkpoint-200-diagnostics.md) and [preserved diagnostic Release](https://github.com/jasonjiang8866/waferVLM/releases/tag/checkpoint-200-diagnostics-v1). CUDA execution is confirmed. Two unprofiled four-step probes on RTX 4090 averaged 12.82/12.98 seconds per new optimizer step; both diagnostic runs remain rejected under the original numerical-parity gate. Repeated unprofiled runs also vary. No diagnostic weights are promoted.

**Historical test results (through checkpoint 200):**

| Test metric | Original model | Step 100 | Step 200 (lower LR) |
|---|---:|---:|---:|
| Accuracy | 11.88% | 53.13% | **64.38%** |
| Macro-F1 | 0.0281 | 0.5217 | **0.6361** |
| Invalid output rate | 6.88% | 0% | **0%** |

**Data:** real WM-811K, **790 training / 160 validation / 160 test images**, all eight classes, disjoint lots. Three maps with contradictory labels (six rows) are quarantined. See [data evidence](docs/data-audit.md), [validation](docs/validation.md), the [experiment protocol](docs/protocol.md) and the earlier [constant-LR control](docs/continuation-control-42431025521.md).

## What is included

- [DINOv3 visual comparison](docs/dinov3-baseline.md): frozen linear probe and vision LoRA, fixed-data validation, and paired wafer-map visualizations. The [six-trial seed-17 GPU sweep is complete](docs/dinov3-seed17-results.md); [three-seed confirmation is complete](docs/dinov3-confirmation-results.md).
- WM-811K import with source checksum verification, deterministic rendering, whole-lot splitting, duplicate-map isolation, and artifact auditing.
- Qwen3.5's pinned processor and model revision; answer-only loss; vision tower frozen; LoRA on language projections including Gated DeltaNet layers.
- Zero-shot evaluation, fixed-budget SFT, adapted-model evaluation, and paired accuracy / macro-F1 comparison.
- Strict output parsing: explanations, unknown labels and truncated responses count as failures.
- Training checkpoints, adapter export, gradient diagnostics, predictions, dependency/GPU metadata and checksums.
- CPU/data/container CI, a containerized worker, and pinned RunPod Broker read-only preflight with **CUDA >= 12.8** host selection. Higher host versions are allowed. A separate manually authorized GPU workflow supports baseline and checkpoint continuation with bounded runtime, verified artifacts and independent cleanup.

```mermaid
flowchart TD
  I["Wafer image"] --> V["Frozen vision encoder"]
  Q["Fixed classification question"] --> L["Language model + trainable LoRA"]
  V --> L
  L --> A["Defect label / answer-only loss"]
```

## Install and test

Python 3.12 is the tested runtime. Install [uv](https://docs.astral.sh/uv/) and use the committed dependency lock:

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -p test_protocol.py -v

# Includes real, randomly initialized tiny Qwen3.5 forward/backward tests.
# No pretrained model weights are downloaded by these unit tests.
uv sync --frozen --extra train
uv run --frozen --extra train python -m unittest discover -s tests -v

# Downloads only pinned official processor/tokenizer files.
uv run --frozen --extra train python scripts/check_processor.py
uv run --frozen --extra train python scripts/check_training.py
```

The baseline pins Torch 2.10.0, torchvision 0.25.0, Transformers 5.3.0, PEFT 0.18.1 and Accelerate 1.12.0. CUDA runs require a compatible NVIDIA driver and BF16-capable GPU; the first real MIG 24GB smoke passed with approximately 2.10 GiB peak training allocation. Optional DeltaNet acceleration libraries are not installed in the initial baseline; the PyTorch fallback is slower and must be reported as such.

## Prepare WM-811K

The reproducible recipe uses the public [qingyi WM-811K Kaggle mirror](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), with archive and `LSWMD.pkl` SHA256 checks pinned in source. NVIDIA points to [MIR Lab](https://mirlab.org/dataSet/public/); that endpoint was unavailable, so this mirror is explicitly recorded as the source. The Kaggle listing labels the mirror CC0; that does not independently establish the original dataset's rights. See [provenance and exact hashes](docs/data-audit.md). The full raw dataset and per-sample image directories are not committed; the showcase includes selected visual excerpts and the released validation predictions.

**Pickle loading can execute code.** Verify the file's provenance before explicitly opting in. A checksum identifies the bytes; computing your own checksum does not establish trust.

```bash
# Downloads ~157 MB; extracts ~2.1 GB. Reserve ~3 GB disk and several GB RAM.
# Fixed seed/caps, with explicit recipe-level quarantine of conflicting labels.
uv run --frozen python scripts/prepare_public_data.py \
  --trust-pickle --output data/wm811k-lot17
uv run --frozen wafervlm audit --dataset data/wm811k-lot17

# Alternatively import another trusted file (conflicting labels fail by default).
sha256sum /path/to/WM811K.pkl
uv run --frozen wafervlm prepare \
  --source /path/to/WM811K.pkl \
  --sha256 YOUR_VERIFIED_64_CHARACTER_SHA256 \
  --trust-pickle --seed 17 --train-cap 100 --eval-cap 20 \
  --output data/custom-lot17
```

The eight labels are `center`, `donut`, `edge-loc`, `edge-ring`, `loc`, `near-full`, `random`, and `scratch`. Normal (`none`) and unlabeled samples are excluded from this initial **closed-set** protocol. It cannot establish normal-wafer false-alarm rates or unknown-defect detection.

Each split requires every class. The 100/20/20 limits are **caps**, not promised counts: the real `near-full` training count is 90. Inspect `dataset.json` for actual counts. If a class is absent, preparation fails; do not move individual images between splits to make counts fit. The generic importer defaults to rejecting contradictory labels. Its explicit `--conflict-policy exclude` option removes **all** copies of each conflicting target-class map, recording them in checksummed `quarantine.jsonl`; the pinned public recipe uses this declared policy. Remaining identical raw maps connect their lots before splitting. Rendered-image collisions across splits also cause the audit to fail.

This protocol deliberately differs from NVIDIA's small demonstration split. Scores are **not directly comparable** to its reported 96.8%.

## Train and compare

Run in a CUDA environment only after choosing an authorized compute budget:

```bash
# Eight optimizer steps; validation split only; checks the execution chain.
uv run --frozen --extra train python scripts/run_experiment.py \
  --dataset data/wm811k-lot17 --profile smoke \
  --timeout-seconds 1800 --output outputs/smoke-17

# Predeclared 100-step baseline, effective batch size 8, seed 17.
uv run --frozen --extra train python scripts/run_experiment.py \
  --dataset data/wm811k-lot17 --profile baseline \
  --timeout-seconds 3600 --output outputs/baseline-17
```

Individual stages are available through `wafervlm evaluate`, `train` and `compare`; use `--help`. The `--device cpu` option is for compatibility/debugging, not a throughput baseline. Outputs must use a new directory to prevent accidental overwrites. Saved Trainer checkpoints include optimizer, scheduler and RNG state; `train --resume-from` restores the full state. See the [released checkpoint recovery example](docs/checkpoint-200-release.md#recover-the-full-training-state). Never use an incomplete adapter export as a completed result.

`comparison/comparison.json` contains paired scores. `base/` and `tuned/` include raw responses and per-example generation times; `train/` contains adapter weights and gradient diagnostics. Latencies include the first generation and exclude model loading and image preprocessing. A completed worker is **not** a quality acceptance decision. Test-set results must not drive hyperparameter tuning.

## RunPod

**DINOv3 has a separate US$10 / 500-minute authorization.** Through the frozen size holdout, estimated cumulative lifecycle usage is **US$2.5223 / 150.34 minutes**. The four development Base exports used **US$0.2606 / 17.39 minutes** and were accepted by offline replay. [Run and independent cleanup](docs/showcase/dinov3-size-confirmation/README.md#evidence-and-scope).

See [runpod/README.md](runpod/README.md) for the extended US$30 /1,100-minute total experiment authorization, per-GPU price caps, pinned published image, data verification and cleanup design. `RUNPOD_API_KEY` stays in the Actions controller; neither the training code nor the worker receives it. Host filtering uses `minCudaVersion=12.8`, never an exact 12.8 requirement. The Broker remains GET-only; the separate waferVLM controller implements the paid lifecycle. Merging code does not launch compute: the GPU workflow requires a manual dispatch, exact main SHA and an unused authorization marker. The lower-LR continuation completed step 200 and its temporary Pod deletion was independently verified. Results and full recovery files are preserved in the [checkpoint-200 Release](https://github.com/jasonjiang8866/waferVLM/releases/tag/checkpoint-200-v1). After both diagnostics and the completed 200→300 continuation, conservative cumulative usage is **US$5.903039 / 491.911 minutes** within **US$30 / 1,100 minutes**. The continuation Pod is verified absent by primary and independent cleanup. See the [continuation cost and cleanup evidence](docs/continuation-300-results.md#cleanup-and-cost-ledger). The consumed authorization marker remains guarded; publishing results does not launch compute.

## References and scope

- [NVIDIA wafer-map post-training recipe](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/wafermap_classification/post_training.html): motivates the eight-class experiment; this is an independent implementation.
- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).
- [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5).

Wafer failure maps are not SEM photographs or automatically equivalent to inspection-coordinate scatter plots. Classification labels provide no verified process root-cause supervision. This repository trains labels, not invented contamination or equipment diagnoses.

Code: [MIT](LICENSE). Qwen weights have their own Apache-2.0 license; WM-811K retains its own data terms. The repository code license does not relicense either upstream data or model artifacts.

