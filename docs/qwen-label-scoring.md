# Frozen Qwen label scoring

Does greedy decoding hide a plausible second choice on wafer maps? Compare three decisions on each of the same 160 public development images with the released seed-17 checkpoint-250 adapter. Use the original image, prompt, non-thinking template, BF16 model and eight class names. The training protocol, production evaluator and reserved lots are outside this experiment.

| Decision | Rule |
| --- | --- |
| Greedy | Fresh deterministic generation, one beam, 16-token cap and the existing strict label parser. |
| Total | Highest sum of conditional token log probabilities for the complete label and its end-of-turn token. |
| Mean | Highest total divided by the number of scored tokens, including end of turn. |

The scorer obtains the assistant suffix from the full multimodal template and checks it against the prompt prefix and frozen token IDs. It excludes prompt tokens, padding and the newline after end of turn. The last prompt logit predicts the first label token. One teacher-forced batch scores all eight continuations. Exact ties use the original label order. A mean score is a length heuristic. Neither margin is a calibrated probability of correctness.

| Scored tokens | Labels |
| ---: | --- |
| 2 | center, loc, random, scratch |
| 3 | donut, edge-ring, near-full |
| 4 | edge-loc |

## Decision criteria

The [archived first pass](evidence/qwen-validation-first-pass/seed17-step250.jsonl) classified 125/160 correctly with macro-F1 0.773992 (rounded), 9/20 correct loc, 5 false loc calls, 20/20 correct near-full and zero invalid responses. Recompute the full-precision metrics from those records. Report fresh greedy changes separately so a runtime difference is visible before interpreting a scoring change.

Each candidate must improve loc hits, keep false loc calls at or below baseline, preserve accuracy, macro-F1 and near-full hits, and return zero invalid outputs. Check each rule against both archived and fresh greedy predictions. Report both candidates even if neither passes. The nine Q2 loc maps, including the three loc-to-center cases flagged by the [component diagnostic](qwen-q2-components.md), are exploratory slices of this development set. Read rank and loc-minus-center gaps for those IDs alongside the full 160-map comparison.

## Reproduce

Use the [compact inference package](continuation-300-results.md#download-verify-and-restore) from the pinned release. Verify its archive SHA-256 before unpacking. The scorer also verifies its internal manifest, adapter weights, base weights, dataset identity and validation images. It reads only the validation manifest and its PNGs when scoring.

```sh
uv sync --frozen --extra train
curl -fL -o adapter.tar.gz https://github.com/jasonjiang8866/waferVLM/releases/download/continuation-300-v1/wafervlm-qwen3.5-0.8b-step250-adapter.tar.gz
echo '43c93ac4a5148292e1b3070f9fa652962429663366c050bbae0be136733bfe70  adapter.tar.gz' | sha256sum -c -
tar -xzf adapter.tar.gz
uv run --frozen --extra train python analysis/qwen_label_scores.py run data/wm811k-lot17 checkpoint-250 outputs/label-scores
uv run --frozen python analysis/qwen_label_scores.py verify outputs/label-scores --expected-sha "$(git rev-parse HEAD)"
```

Use a new output directory for each execution. A CPU rehearsal requires `--device cpu` on both commands. Default replay requires CUDA provenance. The runner creates no cloud resources. Use the [public data preparation script](../scripts/prepare_public_data.py) to reconstruct the pinned lot17 dataset.

Each flushed JSONL row contains the identity, original response, token log probabilities, both score vectors, first and second choices, margin, true rank and loc-minus-center difference. A completed run seals the rows, report and run metadata. Replay checks hashes, IDs, order, labels, lots, image identities and every derived ranking and metric. A valid replay can report failed model-quality gates. The offline checks use synthetic scores and a tiny random Qwen model to compare padded scoring against independent multimodal forward passes.

```sh
uv run --frozen --extra train python -m unittest discover -s analysis/tests -p test_label_scoring.py -v
```
