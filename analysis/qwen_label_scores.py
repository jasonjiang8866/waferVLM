"""Frozen Qwen step-250 validation. Run once, then replay without weights or Torch."""
import argparse
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image

from wafervlm.confirmation import recipe, verify_tree
from wafervlm.core import LABELS, PROMPT, checked_image, metrics, parse_label, read_jsonl, sha256_file, write_json
from wafervlm.experiment import new_output, provenance, seal_output
from qwen_label_scoring import greedy_config, greedy_prediction, label_tokens, score_tokens
from wafervlm.modeling import MODEL_ID, MODEL_REVISION, encode, load_model
from qwen_validation_errors import REFERENCE, load_predictions, verified_rows

ADAPTER_MANIFEST = "02324218e20b363cce8728ab6d7af9c4545d30ead0bf55e7ffc8d6b32fb3e162"
BASE_FILE = "model.safetensors-00001-of-00001.safetensors"
BASE_SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
# Exact template continuations through the first end of turn, excluding the newline after it.
TOKENS = {
    "center": [2959, 248046], "donut": [14572, 330, 248046],
    "edge-loc": [6960, 12, 1039, 248046], "edge-ring": [6960, 73332, 248046],
    "loc": [1039, 248046], "near-full": [49918, 22902, 248046],
    "random": [11134, 248046], "scratch": [52240, 248046],
}


def frozen_inputs(dataset, checkpoint):
    cfg = recipe()
    if sha256_file(dataset / "dataset.json") != cfg["dataset_sha256"]:
        raise ValueError("Unexpected dataset protocol")
    rows = verified_rows(dataset / "validation.jsonl", cfg["validation_sha256"])
    if sha256_file(checkpoint / "checksums.json") != ADAPTER_MANIFEST:
        raise ValueError("Expected the compact checkpoint-250 release")
    manifest = verify_tree(checkpoint)
    if manifest["adapter/adapter_model.safetensors"] != cfg["seed17_adapter_sha256"]["250"]:
        raise ValueError("Unexpected released adapter")
    return list(rows.values())


def rank_scores(scores, truth):
    ordered = sorted(LABELS, key=lambda label: -scores[label])
    first, second = ordered[:2]
    return dict(prediction=first, runner_up=second, margin=scores[first] - scores[second],
                true_rank=ordered.index(truth) + 1, loc_minus_center=scores["loc"] - scores["center"],
                scores=scores)


def decisions(log_probs, truth):
    if set(log_probs) != set(LABELS):
        raise ValueError("Expected all eight candidates")
    totals = {}
    for label, values in log_probs.items():
        if (not isinstance(values, list) or len(values) != len(TOKENS[label])
                or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in values)):
            raise ValueError(f"Invalid token log probabilities for {label}")
        totals[label] = math.fsum(values)
    means = {label: total / len(TOKENS[label]) for label, total in totals.items()}
    return dict(total=rank_scores(totals, truth), mean=rank_scores(means, truth))


def summarize(rows):
    reference = verified_rows(REFERENCE, recipe()["validation_sha256"])
    if [r["id"] for r in rows] != list(reference):
        raise ValueError("Expected the exact 160 validation IDs in manifest order")
    historical, _, _ = load_predictions()
    archived = {r["id"]: r["seed17-step250"] for r in historical}
    for row in rows:
        ref = reference[row["id"]]
        if any(row[k] != ref[k] for k in ("image_sha256", "label", "lot")):
            raise ValueError("Validation identity mismatch")
        greedy = row["greedy"]
        if (type(greedy["truncated"]) is not bool or type(greedy["response"]) is not str
                or greedy["prediction"] != parse_label(greedy["response"], greedy["truncated"])):
            raise ValueError("Invalid greedy decision")
        expected = decisions(row["token_log_probs"], row["label"])
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Decision or rank disagrees with stored token scores")

    report = {}
    for arm in ("archived", "greedy", "total", "mean"):
        calls = [dict(label=r["label"], prediction=archived[r["id"]] if arm == "archived"
                      else r[arm]["prediction"]) for r in rows]
        score = metrics(calls)
        matrix = score["confusion_matrix"]
        score["loc_hits"] = matrix["loc"]["loc"]
        score["false_loc"] = sum(matrix[k]["loc"] for k in LABELS if k != "loc")
        score["near_full_hits"] = matrix["near-full"]["near-full"]
        score["correct"] = sum(matrix[k][k] for k in LABELS)
        report[arm] = score
        if arm == "archived":
            continue
        compared = archived if arm == "greedy" else {r["id"]: r["greedy"]["prediction"] for r in rows}
        changed = [r for r in rows if compared[r["id"]] != r[arm]["prediction"]]
        score.update(changed_ids=[r["id"] for r in changed],
                     corrected=sum(r[arm]["prediction"] == r["label"] for r in changed),
                     regressed=sum(compared[r["id"]] == r["label"] for r in changed))
        if arm in ("total", "mean"):
            wrong = [r for r in rows if r["greedy"]["prediction"] != r["label"]]
            score["true_rank_on_greedy_errors"] = dict(Counter(str(r[arm]["true_rank"]) for r in wrong))
            score["gates"] = {base: gates(score, report[base]) for base in ("archived", "greedy")}
            score["passes_all_gates"] = all(all(checks.values()) for checks in score["gates"].values())
            for correct, name in ((True, "correct"), (False, "wrong")):
                margins = [r[arm]["margin"] for r in rows if (r[arm]["prediction"] == r["label"]) == correct]
                score[f"median_margin_{name}"] = median(margins) if margins else None
            score["changes_by_label_length"] = dict(Counter(
                str(len(TOKENS[r["label"]])) for r in changed))
    return report


def gates(score, control):
    return dict(accuracy=score["correct"] >= control["correct"],
                macro_f1=score["macro_f1"] >= control["macro_f1"],
                loc_hits=score["loc_hits"] > control["loc_hits"],
                false_loc=score["false_loc"] <= control["false_loc"],
                near_full=score["near_full_hits"] >= control["near_full_hits"],
                valid=score["invalid_rate"] == 0)


def verify(output, *, device="cuda", expected_sha=None):
    manifest = verify_tree(output)
    if set(manifest) != {"run.json", "predictions.jsonl", "report.json"}:
        raise ValueError("Unexpected experiment files")
    info = json.loads((output / "run.json").read_text())
    cfg = recipe()
    expected = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, labels=list(LABELS), prompt=PROMPT,
                    dataset_sha256=cfg["dataset_sha256"], validation_sha256=cfg["validation_sha256"],
                    adapter_sha256=cfg["seed17_adapter_sha256"]["250"], base_sha256=BASE_SHA, tokens=TOKENS)
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("Experiment identity or tokenizer mismatch")
    if info["config"] != run_config(device):
        raise ValueError("Unexpected device or evaluation settings")
    if expected_sha is not None and info["source_sha"] != expected_sha:
        raise ValueError("Wrong source revision")
    if device == "cuda" and (not info.get("gpu") or not info.get("cuda") or not info.get("driver")
                             or not re.fullmatch("[0-9a-f]{40}", info.get("source_sha") or "")):
        raise ValueError("Missing GPU execution provenance")
    report = summarize(read_jsonl(output / "predictions.jsonl"))
    if report != json.loads((output / "report.json").read_text()):
        raise ValueError("Published report differs from replay")
    return report


def run_config(device):
    return dict(split="validation", seed=17, step=250, max_new_tokens=16, do_sample=False,
                enable_thinking=False, num_beams=1, device=device, dtype="bfloat16", include_eos=True)


def run(dataset, checkpoint, output, device):
    import torch
    from huggingface_hub import try_to_load_from_cache
    from peft import PeftModel
    from transformers import set_seed

    rows = frozen_inputs(dataset, checkpoint)
    cfg = run_config(device)
    set_seed(cfg["seed"])
    if device == "cuda":
        model, processor = load_model(MODEL_REVISION, device)
    else:
        # Keep the same BF16 base precision on the offline CPU rehearsal.
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        )
    weights = try_to_load_from_cache(MODEL_ID, BASE_FILE, revision=MODEL_REVISION)
    if not isinstance(weights, str) or sha256_file(weights) != BASE_SHA:
        raise ValueError("Base weight hash mismatch")
    model = PeftModel.from_pretrained(model, checkpoint / "adapter", is_trainable=False).eval()
    generation = greedy_config(processor, cfg["max_new_tokens"])
    info = provenance(dataset, MODEL_REVISION, cfg)
    info.update(base_sha256=BASE_SHA, validation_sha256=sha256_file(dataset / "validation.jsonl"),
                adapter_sha256=sha256_file(checkpoint / "adapter/adapter_model.safetensors"), tokens=TOKENS)
    if device == "cuda":
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=10).strip()
    new_output(output)
    write_json(output / "run.json", info)
    path = output / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for index, row in enumerate(rows):
            with Image.open(checked_image(dataset, row)) as raw:
                image = raw.convert("RGB")
            inputs = encode(processor, image)
            if index == 0 and label_tokens(processor, image, inputs) != TOKENS:
                raise ValueError("Unexpected template continuations")
            inputs = inputs.to(device)
            greedy = greedy_prediction(model, processor, inputs, generation, device)
            log_probs = score_tokens(model, inputs, TOKENS, generation.pad_token_id)
            record = {k: row[k] for k in ("id", "image_sha256", "lot", "label")}
            record.update(greedy=greedy, token_log_probs=log_probs, **decisions(log_probs, row["label"]))
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    write_json(output / "report.json", summarize(read_jsonl(path)))
    seal_output(output)
    return verify(output, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    execution = modes.add_parser("run")
    execution.add_argument("dataset", type=Path)
    execution.add_argument("checkpoint", type=Path)
    replay = modes.add_parser("verify")
    replay.add_argument("--expected-sha")
    for mode in (execution, replay):
        mode.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        mode.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        report = run(args.dataset, args.checkpoint, args.output, args.device)
    else:
        report = verify(args.output, device=args.device, expected_sha=args.expected_sha)
    for arm, score in report.items():
        print(arm, score["correct"], score["macro_f1"], score.get("gates", ""))
