"""Run only the position-protected Qwen arm from a fresh seed-17 initialization."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path

from wafervlm.core import read_jsonl, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "runpod/q2-candidate.json"
FROZEN = ROOT / "docs/evidence/wm811k-lot17.json"


def read_orders(dataset, packed=None):
    manifest = dataset / "train.jsonl"
    frozen = json.loads(FROZEN.read_text())
    if (sha256_file(dataset / "dataset.json") != frozen["dataset_sha256"]
            or sha256_file(manifest) != frozen["dataset"]["manifest_sha256"]["train"]):
        raise ValueError("Frozen training dataset mismatch")
    ids = sorted(row["id"] for row in read_jsonl(manifest))
    if packed is None:
        evidence = ROOT / "docs/evidence/qwen-q2-audit"
        with (evidence / "control-order.csv").open() as f:
            control = [r["id"] for r in csv.DictReader(f)]
        target = json.loads((evidence / "candidate-order.json").read_text())
    else:
        indices = json.loads(packed.read_text())
        if len(indices) != 2 or any(sorted(order) != list(range(len(ids))) for order in indices):
            raise ValueError("Invalid packed sampler permutations")
        control, target = [[ids[i] for i in order] for order in indices]
    config = json.loads(CONFIG.read_text())
    for name, order in (("control", control), ("candidate", target)):
        digest = hashlib.sha256((json.dumps(order, indent=2) + "\n").encode()).hexdigest()
        if sorted(order) != ids or digest != config[name + "_sha256"]:
            raise ValueError(f"Frozen {name} order mismatch")
    return control, target


def run(dataset, output, packed=None):
    from wafervlm.experiment import evaluate, train
    orders = read_orders(dataset, packed)
    config = json.loads(CONFIG.read_text())
    output.mkdir(parents=True, exist_ok=False)
    trained = train(dataset, output / "candidate/train", steps=99, accumulation=8, seed=17,
                    device="cuda", record_epoch=True, epoch_order=orders,
                    expected_initial_sha256=config["initial_trainable_sha256"])
    if sha256_file(trained / "epoch-order.json") != config["candidate_sha256"]:
        raise ValueError("Consumed order differs from protected order")
    gc.collect()
    evaluate(dataset, output / "candidate/validation", split="validation", adapter=trained / "adapter")
    write_json(output / "candidate-completed.json", {"order_sha256": config["candidate_sha256"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packed-orders", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output, args.packed_orders)
