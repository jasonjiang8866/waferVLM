# Does a larger DINOv3 help on wafer maps?

ViT-B/16 LoRA improved macro-F1 over ViT-S/16 LoRA at all three training seeds. Both sizes used the same 790 training maps, ten epochs, 990 optimizer updates and RTX 4090 GPU type. Each classifier used its earliest epoch at peak development macro-F1. All comparisons cover the same 160 labeled maps.

| Seed | Method | Small correct / 160 | Base correct / 160 | Small macro-F1 | Base macro-F1 | Base − Small | Small loc / 20 | Base loc / 20 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | linear | 134 | 135 | 0.836449 | 0.844989 | +0.008540 | 14 | 17 |
| 17 | lora | 140 | 144 | 0.873125 | 0.900338 | +0.027213 | 13 | 15 |
| 42 | linear | 131 | 134 | 0.810348 | 0.836049 | +0.025702 | 7 | 12 |
| 42 | lora | 139 | 143 | 0.867664 | 0.893519 | +0.025856 | 13 | 15 |
| 123 | linear | 130 | 138 | 0.808981 | 0.862345 | +0.053364 | 9 | 13 |
| 123 | lora | 138 | 144 | 0.861604 | 0.902662 | +0.041058 | 14 | 16 |

| Seed | Method | Both correct | Base only | Small only | Both wrong |
|---:|---|---:|---:|---:|---:|
| 17 | linear | 125 | 10 | 9 | 16 |
| 17 | lora | 138 | 6 | 2 | 14 |
| 42 | linear | 121 | 13 | 10 | 16 |
| 42 | lora | 135 | 8 | 4 | 13 |
| 123 | linear | 124 | 14 | 6 | 16 |
| 123 | lora | 136 | 8 | 2 | 14 |

![Base confusion matrices across all seeds and training modes, with true labels on X and predictions on Y.](confusion-matrices.png)

## Six Qwen checkpoints missed these 16 maps

| Model | Rescues / 16 at seeds 17, 42, 123 | loc rescues / 7 at seeds 17, 42, 123 |
|---|---|---|
| small-linear | 7 / 6 / 5 | 3 / 2 / 2 |
| small-lora | 6 / 6 / 6 | 3 / 3 / 3 |
| base-linear | 8 / 7 / 7 | 5 / 4 / 3 |
| base-lora | 7 / 8 / 8 | 4 / 4 / 4 |

| Shared Qwen loc miss | Base linear at 17 / 42 / 123 | Base LoRA at 17 / 42 / 123 |
|---|---|---|
| `0dba1dc3f2c5cf63eda306ba` | loc / loc / loc | loc / loc / loc |
| `38dd30111d9a15f20ad272cc` | loc / loc / loc | loc / loc / loc |
| `50773a965c423a8290e617f2` | loc / loc / near-full | loc / loc / loc |
| `aac6e9a0b3b5aa660ce62121` | edge-loc / edge-loc / edge-loc | edge-loc / edge-loc / edge-loc |
| `be8bdd8417b86a07da6a61f2` | loc / scratch / scratch | scratch / scratch / scratch |
| `c882bea412b6513af0935266` | edge-loc / edge-loc / edge-loc | scratch / scratch / scratch |
| `dd855c3b619057c30af18ade` | loc / loc / loc | loc / loc / loc |

These 16 cases were selected by Qwen performance. The full split supports the size comparison. [Real maps and original morphology review](../dinov3-qwen-paired/README.md) · [All six Qwen labels and twelve DINO predictions](qwen-common-errors.csv).

## Evidence and scope

[GPU run 46225709600](https://github.com/jasonjiang8866/waferVLM/actions/runs/46225709600) finished four Base fits (seeds 42 and 123, linear and LoRA), uploaded the complete archive and exited with a workflow failure during CPU verification. The verifier rejected the four expected CLI log files beside the model directories. The [verifier correction](https://github.com/jasonjiang8866/waferVLM/pull/87) accepts just those named regular files. Offline acceptance rechecked the original archive, four selected weight hashes, training histories, data identities and eight-class probabilities. The GitHub run retains its original failure conclusion in the ledger.

[Acceptance JSON](acceptance.json) contains per-class recall, confusion matrices and loc outcome IDs. The four new Base JSONL files preserve all 640 original probability vectors. [Paired predictions](paired.csv) join twelve models by sample identity. The historical Small comparison uses the original selected-epoch rows; its four exports and 640 predictions were verified against the frozen endpoints. [Seed-17 four-arm pilot](../dinov3-size17/README.md).

The 160 development maps were also used for epoch selection. The three-seed comparison provides no new inference on the 148 unseen-lot maps. [Existing Small holdout results](../../dinov3-holdout-results.md).

[Result ZIP](https://github.com/jasonjiang8866/waferVLM/actions/runs/46225709600/artifacts/15296765049) SHA-256 `143e5ae67e289ce4506c64d6ac6af7248eaa6fe7057982b6fa10a1a8ed0bf3ec`. The [independent cleanup](https://github.com/jasonjiang8866/waferVLM/actions/runs/46227090850) confirmed absence 12 consecutive times. Lifecycle estimate US$0.2606 / 17.39 minutes. The [study ledger](../../../runpod/dinov3-study-ledger.json) totals US$2.2790 / 134.10 minutes.

To repeat the CPU acceptance, download the original result ZIP and the frozen Small training ZIP (artifact 14538331200). Check their SHA-256 values against the [study ledger](../../../runpod/dinov3-study-ledger.json) and [Small freeze](../../evidence/dinov3-six-endpoints.json). From the repository root, run the following with the two local paths. The final assertion compares every field to the published acceptance.

```sh
PYTHONPATH=.:src python - result.zip small.zip <<'PYTHON'
import hashlib, json, sys, tempfile, zipfile
from pathlib import Path
from runpod.confirmation_verify import unpack
from runpod.dinov3_size17 import verify

with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(sys.argv[1]) as archive:
    tar = Path(tmp) / 'experiment.tar.gz'
    tar.write_bytes(archive.read(tar.name))
    result = json.loads(archive.read('result.json'))
    assert hashlib.sha256(tar.read_bytes()).hexdigest() == result['archive']['sha256']
    tree = unpack(tar, Path(tmp) / 'export')
    observed = verify(tree, json.loads(archive.read('launch-spec.json')), sys.argv[2])
    expected = Path('docs/showcase/dinov3-size-confirmation/acceptance.json')
    assert observed == json.loads(expected.read_text())
PYTHON
```
