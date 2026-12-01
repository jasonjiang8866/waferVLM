"""Verify the protected-order arm against both archived seed-17 comparisons."""
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from runpod.provider import REPOSITORY, finite, request
from runpod import q2_pilot as pilot

ROOT = pilot.ROOT
CONFIG = ROOT / "runpod/q2-candidate.json"
PILOT = ROOT / "docs/evidence/qwen-q2-pilot"
AUDIT = ROOT / "docs/evidence/qwen-q2-audit"
MARKER = "qwen-q2-protected-paid-v1"
MAX_WORK = 45 * 60
CLEANUP = 600
MAX_Q2_MINUTES = 130


def packed_orders():
    with (AUDIT / "control-order.csv").open() as f:
        control = [row["id"] for row in csv.DictReader(f)]
    target = json.loads((AUDIT / "candidate-order.json").read_text())
    positions = {key: i for i, key in enumerate(sorted(control))}
    return json.dumps([[positions[key] for key in order] for order in (control, target)])


def ledger():
    from runpod.vlm_ledger import artifact_bytes, zip_json
    previous = pilot.recovery_ledger()
    receipt = json.loads((PILOT / "receipt.json").read_text())
    api = f"https://api.github.com/repos/{REPOSITORY}/actions/runs/"
    for key, workflow, event in (("run_id", "qwen-q2", "workflow_dispatch"),
                                 ("independent_run_id", "qwen-q2-cleanup", "workflow_run")):
        run = request(api + str(receipt[key]), token=os.environ["GH_TOKEN"])
        if (run["status"], run["conclusion"], run["path"], run["event"], run["head_branch"], run["run_attempt"]) != (
                "completed", "success", f".github/workflows/{workflow}.yml", event, "main", 1):
            raise ValueError("Unexpected parent Q2 workflow identity")
        if key == "run_id" and run["head_sha"] != receipt["launch"]["controller_sha"]:
            raise ValueError("Parent Q2 controller mismatch")
    primary = artifact_bytes(receipt["artifact_id"], receipt["artifact_sha256"], 45_000_000)
    other = artifact_bytes(receipt["independent_artifact_id"], receipt["independent_artifact_sha256"], 64_000)
    clean = zip_json(primary, "cleanup.json")
    independent = zip_json(other, "cleanup.json")
    launch = zip_json(primary, "launch-spec.json")
    if (launch != receipt["launch"] or previous != launch["ledger"] or clean != receipt["primary_cleanup"]
            or independent != receipt["independent_cleanup"] or clean["name"] != independent["name"]
            or any(r["status"] != "verified_absent" or r["consecutive_absent_checks"] < 3 for r in (clean, independent))
            or not clean["within_budget"] or not clean["within_runtime"]):
        raise ValueError("Parent Q2 receipts do not reconcile")
    return dict(attempts=[*previous["attempts"], receipt["run_id"]], usd=clean["estimated_total_usd"],
                seconds=clean["estimated_total_seconds"])


def prices(rate, disk, history):
    spent = history["usd"] - pilot.PRIOR_USD
    seconds = history["seconds"] - pilot.PRIOR_MINUTES * 60
    if not all(finite(n, .001) for n in (spent, seconds, rate)) or not finite(disk):
        raise ValueError("Invalid candidate price or prior ledger")
    total = spent + (rate + disk) * (MAX_WORK + CLEANUP) / 3600
    if total > 5 or seconds + MAX_WORK + CLEANUP > MAX_Q2_MINUTES * 60:
        raise ValueError("Candidate exceeds the shared Q2 time or dollar allowance")
    return dict(gpu_hourly_usd=rate, disk_hourly_usd=disk, work_seconds=MAX_WORK, cleanup_seconds=CLEANUP,
                prior_spend_reserve_usd=history["usd"], prior_runtime_reserve_seconds=history["seconds"],
                pilot_cap_usd=5, pilot_cap_minutes=MAX_Q2_MINUTES, planned_pilot_usd=total)


def guard(run):
    url = f"https://api.github.com/repos/{REPOSITORY}/actions/artifacts?name={MARKER}&per_page=100"
    listing = request(url, token=os.environ["GH_TOKEN"])
    if listing["total_count"] != 1 or len(listing["artifacts"]) != 1:
        raise RuntimeError("Expected a single protected-arm intent")
    item, = listing["artifacts"]
    if (item["id"] != int(os.environ["AUTHORIZATION_ARTIFACT_ID"]) or item["name"] != MARKER or item["expired"]
            or str(item["workflow_run"]["id"]) != str(run) or item["workflow_run"]["head_sha"] != os.environ["EXPECTED_SHA"]):
        raise RuntimeError("Protected-arm intent owner mismatch")


def runtime_digest(record):
    fields = ("python", "model_id", "model_revision", "config", "image_digest", "dataset_sha256", "packages",
              "cuda", "labels", "prompt", "base_weights_sha256", "processor_identity", "generation", "resume", "lora_targets")
    raw = json.dumps({k: record[k] for k in fields if k in record}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def compare_predictions(root):
    import sys
    sys.path.insert(0, str(ROOT / "analysis"))
    from qwen_q2_pilot import score_arms
    from wafervlm.core import read_jsonl, sha256_file
    receipt = json.loads((PILOT / "receipt.json").read_text())
    paths = {arm: PILOT / arm / "validation/predictions.jsonl" for arm in ("control", "matched")}
    for arm, path in paths.items():
        if sha256_file(path) != receipt["arms"][arm]["predictions_sha256"]:
            raise ValueError("Archived arm predictions changed")
    paths["candidate"] = root / "candidate/validation/predictions.jsonl"
    scores, calls, q2 = score_arms(root, paths)
    rows = [dict(id=r["id"], label=r["label"], q2_loc=r["id"] in q2,
                 **{arm: col[r["id"]] for arm, col in calls.items()}) for r in read_jsonl(root / "validation.jsonl")]
    for arm, score in scores.items():
        score["near_full_hits"] = sum(r["label"] == r[arm] == "near-full" for r in rows)
        score["random_hits"] = sum(r["label"] == r[arm] == "random" for r in rows)
    baseline, candidate = scores["control"], scores["candidate"]
    gates = dict(q2_loc_improved=candidate["q2_loc_hits"] > baseline["q2_loc_hits"],
                 false_loc_within_control=candidate["false_loc"] <= baseline["false_loc"],
                 macro_f1_at_least_control=candidate["macro_f1"] >= baseline["macro_f1"])
    return dict(arms=scores, quality_gates=gates, meets_pilot_criteria=all(gates.values()),
                retains_matched_q2_hits=candidate["q2_loc_hits"] >= scores["matched"]["q2_loc_hits"],
                near_full_at_least_control=candidate["near_full_hits"] >= baseline["near_full_hits"],
                paired_predictions=rows)


def verify(archive, spec):
    from runpod.confirmation_verify import unpack
    from wafervlm.core import metrics, read_jsonl, sha256_file
    config = json.loads(CONFIG.read_text())
    if spec["phase"] != "q2-protected" or spec["config_sha256"] != sha256_file(CONFIG):
        raise ValueError("Candidate launch config mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        root = unpack(archive, Path(tmp) / "unpacked")
        work = root / "candidate"
        def load(name):
            return json.loads((work / name).read_text())
        frozen = json.loads((ROOT / "docs/evidence/wm811k-lot17.json").read_text())
        for split in ("train", "validation"):
            if sha256_file(root / (split + ".jsonl")) != frozen["dataset"]["manifest_sha256"][split]:
                raise ValueError("Candidate dataset mismatch")
        if sha256_file(work / "train/epoch-order.json") != config["candidate_sha256"]:
            raise ValueError("Candidate epoch order mismatch")
        diagnostics = load("train/training.json")
        if (diagnostics["initial_trainable_sha256"] != config["initial_trainable_sha256"] or diagnostics["start_step"] != 0
                or any(diagnostics[k] != 99 for k in ("end_step", "executed_steps", "gradient_checks", "nonzero_gradient_checks"))
                or not diagnostics["frozen_parameters_verified"] or not finite(diagnostics["peak_allocated_bytes"], 1)):
            raise ValueError("Candidate training integrity mismatch")
        train, val = load("train/run.json"), load("validation/run.json")
        for stage, record in (("train", train), ("validation", val)):
            if (runtime_digest(record) != config["runtime_sha256"][stage]
                    or record["source_sha"] != spec["controller_sha"] or record["image_digest"] != spec["image"].split("@")[1]):
                raise ValueError(f"Candidate {stage} runtime/recipe mismatch")
        if not train["gpu"] or train["gpu"] != val["gpu"] or not val["driver"]:
            raise ValueError("Missing or inconsistent candidate CUDA device")
        if (val["adapter_sha256"] != sha256_file(work / "train/adapter/adapter_model.safetensors")
                or val["validation_sha256"] != frozen["dataset"]["manifest_sha256"]["validation"]):
            raise ValueError("Candidate adapter or validation identity mismatch")
        computed = metrics(read_jsonl(work / "validation/predictions.jsonl"))
        published = load("validation/metrics.json")
        if any(published.get(k) != v for k, v in computed.items()):
            raise ValueError("Candidate raw predictions disagree with reported metrics")
        report = compare_predictions(root)
        report.update(order_sha256=config["candidate_sha256"], adapter_sha256=val["adapter_sha256"],
                      allocated_gpu=spec["gpu"], observed_gpu=val["gpu"], observed_driver=val["driver"],
                      same_gpu_and_driver_as_control=(val["gpu"], val["driver"]) == (config["reference_gpu"], config["reference_driver"]))
        return report
