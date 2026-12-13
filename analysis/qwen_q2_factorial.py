"""Training-only Q2 count × compactness experiment with paired out-of-lot calls."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from qwen_q2_components import BASE, ROOT, frozen_training, loc_change
from qwen_q2_errors import TRANSITIONS, write_csv
from qwen_q2_geometry import CLASSES, FEATURES, fit, predict
from wafervlm.core import sha256_file, write_json

REFERENCE = ROOT / "docs/evidence/qwen-q2-components/train-oof.csv"
REFERENCE_SHA = "1ad96310e766c2d0116dd40bde4a1d31f427cd4a4b6c6bf6ca05ecd5df30c0a1"
COUNT, COMPACT = "component_count", "largest_compactness"
ARMS = {"global": FEATURES, "count": FEATURES + (COUNT,), "compact": FEATURES + (COMPACT,),
        "both": FEATURES + (COUNT, COMPACT)}
CONTRASTS = {
    "count_main": (-0.5, 0.5, -0.5, 0.5),
    "compact_main": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
    "count_vs_global": (-1, 1, 0, 0),
    "compact_vs_global": (-1, 0, 1, 0),
    "both_vs_global": (-1, 0, 0, 1),
    "both_vs_count": (0, -1, 0, 1),
    "both_vs_compact": (0, 0, -1, 1),
}
METRICS = ("macro_f1", "loc_recall", "false_loc_rate", "scratch_recall")
REPEATS, FOLDS = 20, 5
DRAWS, SEED = 10_000, 20261212
LOC, SCRATCH = CLASSES.index("loc"), CLASSES.index("scratch")


def split_lots(lots, repeat=None):
    """Return a lot to fold mapping, independent of row order, features and labels."""
    lots = sorted(set(lots))
    if not all(lots) or len(lots) < (2 if repeat is None else FOLDS):
        raise ValueError("Missing or insufficient training lots")
    if repeat is None:
        return {lot: i for i, lot in enumerate(lots)}
    lots.sort(key=lambda lot: hashlib.sha256(f"q2-factorial-v1/{repeat}/{lot}".encode()).digest())
    return {lot: i % FOLDS for i, lot in enumerate(lots)}


def cross_fit(rows, assignment):
    """All arms share one fit per fold because medians and scales are feature-wise."""
    folds = defaultdict(list)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate map")
    if set(assignment) != {r["lot"] for r in rows}:
        raise ValueError("Training lots do not match the split")
    for row in rows:
        folds[assignment[row["lot"]]].append(row)
    calls = {}
    for fold, excluded in folds.items():
        peers = [r for r in rows if assignment[r["lot"]] != fold]
        model = fit(peers, ARMS["both"])
        for r in excluded:
            calls[r["id"]] = {arm: predict(model, r, fields) for arm, fields in ARMS.items()}
    return calls


def check_reference(rows, calls, connectivity):
    """Require the same 110 identities and the three overlapping #99 arms."""
    if sha256_file(REFERENCE) != REFERENCE_SHA:
        raise ValueError("The #99 training reference changed")
    with REFERENCE.open(newline="") as stream:
        ref = {r["id"]: r for r in csv.DictReader(stream)}
    if len(rows) != len(ref) or set(calls) != set(ref):
        raise ValueError("Training IDs differ from #99")
    fields = ARMS["both"] if connectivity == 8 else FEATURES
    overlap = {"global": BASE}
    if connectivity == 8:
        overlap.update(count="add_" + COUNT, compact="add_" + COMPACT)
    for row in rows:
        key = row["id"]
        old = ref[key]
        if (any(row[k] != old[k] for k in ("lot", "label", "image_sha256"))
                or any(not math.isclose(row[f], float(old[f]), rel_tol=1e-12, abs_tol=1e-14) for f in fields)
                or any(calls[key][arm] != old[field] for arm, field in overlap.items())):
            raise ValueError(f"Training replay differs from #99 for {key}")


def confusion_by_lot(rows, calls, lots):
    """Axes are lot, arm, true class and predicted class, in fixed order."""
    matrix = np.zeros((len(lots), len(ARMS), len(CLASSES), len(CLASSES)), dtype=np.int64)
    index = {lot: i for i, lot in enumerate(lots)}
    for r in rows:
        truth = CLASSES.index(r["label"])
        for j, arm in enumerate(ARMS):
            prediction = CLASSES.index(calls[r["id"]][arm])
            matrix[index[r["lot"]], j, truth, prediction] += 1
    return matrix


def rates(matrix):
    """Compute pooled rates over the last two axes for one or many confusion matrices."""
    support, predicted = matrix.sum(axis=-1), matrix.sum(axis=-2)
    hits = matrix.diagonal(axis1=-2, axis2=-1)
    f1 = 2 * hits / np.maximum(1, support + predicted)
    non_loc = support.sum(axis=-1) - support[..., LOC]
    if np.any((support[..., LOC] == 0) | (support[..., SCRATCH] == 0) | (non_loc == 0)):
        raise ValueError("Undefined recall or false positive rate")
    return np.stack((f1.mean(axis=-1), hits[..., LOC] / support[..., LOC],
                     (predicted[..., LOC] - hits[..., LOC]) / non_loc,
                     hits[..., SCRATCH] / support[..., SCRATCH]), axis=-1)


def summarize(matrix, connectivity, repeat):
    scores = []
    for arm, m, values in zip(ARMS, matrix, rates(matrix)):
        scores.append(dict(neighbors=connectivity, repeat=repeat, arm=arm, correct=m.trace(),
                           macro_f1=values[0], center_hits=m[0, 0], edge_loc_hits=m[1, 1],
                           loc_hits=m[LOC, LOC], false_loc=m[:, LOC].sum() - m[LOC, LOC],
                           scratch_hits=m[SCRATCH, SCRATCH]))
    return scores


def lot_weights(n):
    # Each sampled lot carries all its maps and every arm. Reuse draws for both neighborhoods.
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    return np.stack([np.bincount(draw, minlength=n) for draw in draws])


def effects(by_lot, weights, repeated, connectivity, contrasts=CONTRASTS):
    """Bootstrap fixed leave-one-lot-out decisions. Repeats describe split sensitivity only."""
    point = rates(by_lot.sum(axis=0))
    sampled = (weights @ by_lot.reshape(len(by_lot), -1)).reshape(-1, *by_lot.shape[1:])
    bootstrap = rates(sampled)
    records = []
    for name, coefficients in contrasts.items():
        contrast = np.array(coefficients)
        estimate = contrast @ point
        lo, hi = np.percentile(contrast @ bootstrap, (2.5, 97.5), axis=0)
        delta = contrast @ repeated
        for i, metric in enumerate(METRICS):
            d = delta[:, i]
            records.append(dict(neighbors=connectivity, contrast=name, metric=metric,
                                logo=estimate[i], ci_low=lo[i], ci_high=hi[i],
                                repeat_mean=d.mean(), repeat_min=d.min(), repeat_max=d.max(),
                                positive=sum(d > 1e-12), negative=sum(d < -1e-12)))
    return records


def sample_record(row, connectivity, calls, repeats, splits):
    key, label = row["id"], row["label"]
    before, after = calls["global"], calls["both"]
    record = {k: row[k] for k in ("id", "lot", "label", "image_sha256", *ARMS["both"])}
    record.update(neighbors=connectivity, **calls,
                  both_correctness_change=TRANSITIONS[before == label, after == label],
                  both_loc_change=loc_change(label, before, after),
                  folds="".join("ABCDE"[split[row["lot"]]] for split in splits))
    for arm in ARMS:
        predictions = [repeat[key][arm] for repeat in repeats]
        record[arm + "_calls"] = "".join(p[0].upper() for p in predictions)
        record[arm + "_correct"] = predictions.count(label)
        record[arm + "_loc"] = predictions.count("loc")
    return record


def run(dataset, output):
    samples, confusion, scores, comparisons = [], [], [], []
    joint_lots, joint_repeats = [], []
    for connectivity in (8, 4):
        train, hashes, cuts = frozen_training(dataset, connectivity)
        train.sort(key=lambda r: r["id"])
        if connectivity == 8:
            lots = sorted({r["lot"] for r in train})
            logo = split_lots(lots)
            splits = [split_lots(lots, i) for i in range(REPEATS)]
            weights = lot_weights(len(lots))
        held = cross_fit(train, logo)
        check_reference(train, held, connectivity)
        by_lot = confusion_by_lot(train, held, lots)
        pooled = by_lot.sum(axis=0)
        scores.extend(summarize(pooled, connectivity, "logo"))
        for arm, matrix in zip(ARMS, pooled):
            for truth, counts in zip(CLASSES, matrix):
                confusion.append(dict(neighbors=connectivity, arm=arm, truth=truth,
                                      **dict(zip(CLASSES, counts))))
        repeats, repeated_rates = [], []
        for i, split in enumerate(splits):
            calls = cross_fit(train, split)
            repeats.append(calls)
            m = confusion_by_lot(train, calls, lots).sum(axis=0)
            scores.extend(summarize(m, connectivity, i))
            repeated_rates.append(rates(m))
        repeated = np.stack(repeated_rates)
        comparisons.extend(effects(by_lot, weights, repeated, connectivity))
        joint_lots.append(by_lot[:, list(ARMS).index("both")])
        joint_repeats.append(repeated[:, list(ARMS).index("both")])
        samples.extend(sample_record(r, connectivity, held[r["id"]], repeats, splits) for r in train)

    comparisons.extend(effects(np.stack(joint_lots, axis=1), weights, np.stack(joint_repeats, axis=1),
                               "paired", {"both_4_vs_8": (-1, 1)}))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train-oof", samples), ("confusion", confusion),
                       ("scores", scores), ("effects", comparisons)):
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "protocol.json", dict(
        train_manifest_sha256=hashes["train"], reference_sha256=REFERENCE_SHA,
        q2_cut_fractions=list(map(str, cuts)), training_lots=len(lots),
        training_counts=Counter(r["label"] for r in train), classes=CLASSES,
        arm_order=list(ARMS), arms=ARMS, contrasts=CONTRASTS,
        primary="8 neighbors, leave one training lot out", sensitivity_neighbors=4,
        repeats=REPEATS, folds=FOLDS, fold_codes="ABCDE", class_codes="CELS",
        fold_assignment="zero-based rank by SHA256(q2-factorial-v1/{repeat}/{lot}) mod 5",
        paired_lot_bootstrap=dict(draws=DRAWS, seed=SEED, percentiles=[2.5, 97.5], refit=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Lot17 train.jsonl and training PNGs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
