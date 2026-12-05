"""Replay the seed-17 protected-order comparison on the frozen development maps."""
import argparse
import json
from collections import Counter
from pathlib import Path

from qwen_q2_errors import write_csv
from qwen_q2_order import PILOT
from qwen_q2_pilot import score_arms
from qwen_validation_errors import REFERENCE, ROOT, load_predictions, verified_rows
from wafervlm.core import LABELS, sha256_file, write_json

EVIDENCE = ROOT / "docs/evidence/qwen-q2-protected"


def audit():
    receipt = json.loads((EVIDENCE / "receipt.json").read_text())
    pilot = json.loads((PILOT / "receipt.json").read_text())
    paths = {arm: PILOT / arm / "validation/predictions.jsonl" for arm in ("control", "matched")}
    paths["candidate"] = EVIDENCE / "predictions.jsonl"
    for arm, path in paths.items():
        source = receipt if arm == "candidate" else pilot["arms"][arm]
        if sha256_file(path) != source["predictions_sha256"]:
            raise ValueError(f"Changed predictions for {arm}")
    scores, calls, q2 = score_arms(REFERENCE.parent, paths)
    reference = verified_rows(REFERENCE, receipt["validation_sha256"])
    history, endpoints, _ = load_predictions()
    rows = []
    for record in history:
        key, label = record["id"], record["label"]
        guesses = {arm: calls[arm][key] for arm in paths}
        regression = "none"
        if guesses["control"] == label:
            missed = [arm for arm in ("matched", "candidate") if guesses[arm] != label]
            if missed:
                regression = "both" if len(missed) == 2 else missed[0]
        rows.append(dict(id=key, lot=reference[key]["lot"], label=label, q2_loc=key in q2,
                         **guesses, regression_from_control=regression,
                         historical_correct_of_six=sum(record[e] == label for e in endpoints)))

    by_class = {}
    for label in LABELS:
        group = [r for r in rows if r["label"] == label]
        regressions = Counter(r["regression_from_control"] for r in group)
        by_class[label] = dict(maps=len(group),
                               hits={arm: sum(r[arm] == label for r in group) for arm in paths},
                               regressions={k: regressions[k] for k in ("both", "matched", "candidate")})
    for arm, score in scores.items():
        score.update(near_full_hits=by_class["near-full"]["hits"][arm],
                     random_hits=by_class["random"]["hits"][arm])
    if scores != receipt["acceptance"]["arms"]:
        raise ValueError("Replayed scores differ from the GPU acceptance report")
    shared = [r for r in rows if r["regression_from_control"] == "both"]
    return rows, dict(by_class=by_class, shared_regressions=len(shared),
                      shared_regression_lots=len({r["lot"] for r in shared}),
                      shared_historical_correct=Counter(r["historical_correct_of_six"] for r in shared),
                      q2_loc_historical_calls=Counter(r[e] for r in history if r["id"] in q2 for e in endpoints),
                      q2_loc_historical_correct=Counter(r["historical_correct_of_six"] for r in rows if r["q2_loc"]))


def write_report(output):
    rows, summary = audit()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired-validation.csv", rows)
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_report(parser.parse_args().output)
