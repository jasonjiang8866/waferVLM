"""Replay seed 17 and construct an untrained, position-protected Q2 order on CPU."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from qwen_q2_pilot import ACCUMULATION, DATA, FIT, pair_epoch
from qwen_validation_errors import ROOT, verified_rows
from wafervlm.core import sha256_file, write_json

EVIDENCE = ROOT / "docs/evidence/qwen-q2-audit"
PILOT = ROOT / "docs/evidence/qwen-q2-pilot"


def epoch_digest(ids):
    return hashlib.sha256((json.dumps(ids, indent=2) + "\n").encode()).hexdigest()


def read_control(source, manifest=None):
    """The CSV is the ID/label projection of the frozen train manifest in observed order."""
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    order = [r["id"] for r in rows]
    labels = {r["id"]: r["label"] for r in rows}
    counts = json.loads(DATA.read_text())["dataset"]["counts"]["train"]
    if len(order) != len(labels) or Counter(labels.values()) != counts:
        raise ValueError("Invalid control IDs or training class counts")
    if manifest is not None:
        train = verified_rows(manifest, json.loads(FIT.read_text())["train_manifest_sha256"])
        if labels != {k: r["label"] for k, r in train.items()}:
            raise ValueError("Training ID/label projection differs from the frozen manifest")
    return order, labels


def protected_order(control, labels, pairs, matched):
    """Keep each pair's matched-arm update and keep every near-full slot fixed."""
    pos = {key: i for i, key in enumerate(matched)}
    paired = {p[field] for p in pairs for field in ("anchor", "peer")}
    # Empty the original slots of pair members. All other maps start in their original slots.
    result = [None if key in paired else key for key in control]
    displaced = []
    occupied_updates = set()
    for p in pairs:
        anchor, peer = p["anchor"], p["peer"]
        i = pos[anchor]
        step = i // ACCUMULATION
        if pos[peer] != i + 1 or pos[peer] // ACCUMULATION != step or step in occupied_updates:
            raise ValueError("Matched reference does not have one adjacent pair per assigned update")
        occupied_updates.add(step)
        start = step * ACCUMULATION
        stop = min(start + ACCUMULATION, len(control))
        windows = [j for j in range(start, stop - 1)
                   if all(labels[key] != "near-full" for key in control[j:j + 2])]
        if not windows:
            raise ValueError(f"No adjacent unprotected slots in update {step + 1}")

        def placement_cost(j):
            unpaired = sum(key not in paired for key in control[j:j + 2])
            exact = (control[j] == anchor) + (control[j + 1] == peer)
            return unpaired, -exact, abs(j - i), j

        j = min(windows, key=placement_cost)
        displaced.extend((k, result[k]) for k in (j, j + 1) if result[k] is not None)
        result[j:j + 2] = [anchor, peer]

    # Fill vacancies in the same update first, then match the remaining slots in epoch order.
    by_step = {}
    for i, key in sorted(displaced):
        by_step.setdefault(i // ACCUMULATION, []).append(key)
    vacancies = []
    for i, key in enumerate(result):
        if key is None:
            local = by_step.get(i // ACCUMULATION)
            if local:
                result[i] = local.pop(0)
            else:
                vacancies.append(i)
    remaining = [key for local in by_step.values() for key in local]
    for i, key in zip(vacancies, remaining, strict=True):
        result[i] = key
    return result


def compare(control, order, labels, pairs):
    if Counter(order) != Counter(control):
        raise ValueError("Training exposure differs")
    pos = {key: i for i, key in enumerate(order)}
    paired = {p[field] for p in pairs for field in ("anchor", "peer")}
    observed = set()
    for p in pairs:
        i, j = pos[p["anchor"]], pos[p["peer"]]
        if i + 1 != j or i // ACCUMULATION != j // ACCUMULATION:
            raise ValueError("Split or reversed training pair")
        observed.add(i // ACCUMULATION)
    if len(observed) != len(pairs):
        raise ValueError("Pairs share an optimizer update")
    changed_members = changed_mix = cross_step_minimum = 0
    for start in range(0, len(control), ACCUMULATION):
        before = control[start:start + ACCUMULATION]
        after = order[start:start + ACCUMULATION]
        changed_members += set(before) != set(after)
        changed_mix += Counter(map(labels.get, before)) != Counter(map(labels.get, after))
        # Extra paired slots in this update force that many original unpaired maps out.
        cross_step_minimum += max(0, len(paired.intersection(after)) - len(paired.intersection(before)))
    cross = {key for i, key in enumerate(control) if i // ACCUMULATION != pos[key] // ACCUMULATION}
    moved = {key for i, key in enumerate(control) if i != pos[key]}
    protected = {key for key in control if labels[key] == "near-full"}
    return dict(changed_update_membership=changed_members, changed_update_class_mix=changed_mix,
                unpaired_cross_update=len(cross - paired), unpaired_changed_position=len(moved - paired),
                near_full_cross_update=len(cross & protected), near_full_changed_position=len(moved & protected),
                minimum_unpaired_cross_update_for_pair_allocation=cross_step_minimum,
                adjacent_pairs_in_distinct_updates=len(observed), sha256=epoch_digest(order))


def audit(output, manifest=None):
    control, labels = read_control(EVIDENCE / "control-order.csv", manifest)
    receipt = json.loads((PILOT / "receipt.json").read_text())
    path = FIT.parent / "training-pairs.json"
    if sha256_file(path) != receipt["launch"]["config_sha256"]:
        raise ValueError("Frozen pair digest differs")
    pairs = json.loads(path.read_text())
    matched = pair_epoch(control, pairs)
    for arm, ids in (("control", control), ("matched", matched)):
        if epoch_digest(ids) != receipt["arms"][arm]["epoch_order_sha256"]:
            raise ValueError(f"Cannot replay observed {arm} order")
    candidate = protected_order(control, labels, pairs, matched)
    baseline = compare(control, matched, labels, pairs)
    proposal = compare(control, candidate, labels, pairs)
    if proposal["near_full_changed_position"] or (
        proposal["unpaired_cross_update"] != proposal["minimum_unpaired_cross_update_for_pair_allocation"]
    ):
        raise ValueError("Candidate violates protection or forced-displacement bound")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "candidate-order.json", candidate)
    write_json(output / "order-summary.json", {"control_sha256": epoch_digest(control),
               "maps": len(control), "updates": (len(control) + ACCUMULATION - 1) // ACCUMULATION,
               "unpaired_maps": len(control) - 2 * len(pairs), "near_full_maps": list(labels.values()).count("near-full"),
               "matched": baseline, "candidate": proposal})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-manifest", type=Path, help="Verify each compact ID/label against the original train.jsonl")
    args = parser.parse_args()
    audit(args.output, args.train_manifest)
