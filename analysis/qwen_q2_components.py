"""CPU connected-component ablations on the four frozen Q2 classes."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from qwen_loc_review import read_image
from qwen_q2_errors import TRANSITIONS, write_csv
from qwen_q2_geometry import CLASSES, FEATURES, fit, geometry_from_masks, pixel_masks, predict
from qwen_q2_pilot import DATA, FIT
from qwen_validation_errors import ROOT, verified_rows
from wafervlm.core import metrics, write_json

COMPONENTS = ("largest_share", "component_count", "largest_compactness", "component_dispersion")
ALL_FIELDS = FEATURES + COMPONENTS
ARMS = {
    "area_only": ("area",),
    "area_and_geometry": FEATURES,
    **{"add_" + field: FEATURES + (field,) for field in COMPONENTS},
    "area_and_components": ("area",) + COMPONENTS,
    "geometry_and_components": ALL_FIELDS,
}
BASE = "area_and_geometry"
FULL = "geometry_and_components"
REFERENCE = ROOT / "docs/evidence/qwen-q2-protected/geometry-validation.csv"


def component_features(failed, wafer_pixels, connectivity=8):
    """Group by 4 or 8 neighbors. Perimeters always count exposed pixel edges."""
    if connectivity not in (4, 8):
        raise ValueError("Expected 4 or 8 neighbors")
    padded = np.pad(np.asarray(failed, dtype=bool), 1)
    stride = padded.shape[1]
    mask = padded.tobytes()
    unseen = bytearray(mask)
    edges = (-stride, -1, 1, stride)
    neighbors = edges if connectivity == 4 else (*edges, -stride - 1, -stride + 1, stride - 1, stride + 1)
    areas, perimeters, coordinate_sums = [], [], []
    # A padded border keeps left/right edges separate and counts outside edges on the wafer rim.
    for start in np.flatnonzero(padded).tolist():
        if not unseen[start]:
            continue
        stack = [start]
        unseen[start] = 0
        area = perimeter = sum_y = sum_x = 0
        while stack:
            pos = stack.pop()
            y, x = divmod(pos, stride)
            sum_y += y
            sum_x += x
            area += 1
            perimeter += 4 - sum(mask[pos + step] for step in edges)
            for step in neighbors:
                other = pos + step
                if unseen[other]:
                    unseen[other] = 0
                    stack.append(other)
        areas.append(area)
        perimeters.append(perimeter)
        coordinate_sums.append((sum_y, sum_x))

    if not areas:
        raise ValueError("Component features require at least one failed pixel")
    largest = max(areas)
    # Equal-area maxima contribute equally, irrespective of scan order or wafer orientation.
    compactness = [4 * math.pi * largest / p**2 for a, p in zip(areas, perimeters) if a == largest]
    sums = np.asarray(coordinate_sums)
    centers = sums / np.asarray(areas)[:, None]
    offsets = centers - sums.sum(axis=0) / sum(areas)
    mean_square = np.average(np.sum(offsets**2, axis=1), weights=areas)
    return dict(largest_share=largest / sum(areas), component_count=len(areas),
                largest_compactness=math.fsum(compactness) / len(compactness),
                component_dispersion=math.sqrt(mean_square * math.pi / wafer_pixels))


def features(image, low, high, connectivity=8):
    failed, wafer = pixel_masks(image)
    global_values = geometry_from_masks(failed, wafer, low, high)
    if global_values is None:
        return None
    return {**global_values, **component_features(failed, int(wafer.sum()), connectivity)}


def measure(dataset, split, digest, cuts, connectivity=8):
    if split not in ("train", "validation"):
        raise ValueError("Expected the training or development split")
    samples = []
    for row in verified_rows(dataset / f"{split}.jsonl", digest).values():
        if row["split"] != split:
            raise ValueError(f"Unexpected split for {row['id']}")
        if row["label"] in CLASSES:
            values = features(read_image(dataset, row), *cuts, connectivity=connectivity)
            if values is not None:
                identity = {k: row[k] for k in ("id", "lot", "label", "image_sha256")}
                samples.append({**identity, **values})
    return samples


def loc_change(label, before, after):
    if (before == "loc") == (after == "loc"):
        return "unchanged"
    if label == "loc":
        return "gained_hit" if after == "loc" else "lost_hit"
    return "added_false_loc" if after == "loc" else "removed_false_loc"


def classify(model, sample, fit_maps):
    calls = {name: predict(model, sample, fields) for name, fields in ARMS.items()}
    before, after, label = calls[BASE], calls[FULL], sample["label"]
    return {**sample, "fit_maps": fit_maps, **calls,
            "full_correctness_change": TRANSITIONS[before == label, after == label],
            "full_loc_change": loc_change(label, before, after)}


def leave_one_lot_out(train):
    by_lot = defaultdict(list)
    if len({r["id"] for r in train}) != len(train):
        raise ValueError("Duplicate training ID")
    for row in train:
        if not row["lot"]:
            raise ValueError("Missing training lot")
        by_lot[row["lot"]].append(row)
    if len(by_lot) < 2:
        raise ValueError("At least two training lots are required")
    predictions = []
    for lot, held in by_lot.items():
        peers = [r for r in train if r["lot"] != lot]
        model = fit(peers, ALL_FIELDS)
        predictions.extend(classify(model, r, len(peers)) for r in held)
    return sorted(predictions, key=lambda r: r["id"])


def scores(rows, split):
    result = []
    for arm in ARMS:
        scored = metrics([{"label": r["label"], "prediction": r[arm]} for r in rows])
        matrix = scored["confusion_matrix"]
        loc_maps = scored["per_class"]["loc"]["support"]
        changes = Counter(loc_change(r["label"], r[BASE], r[arm]) for r in rows)
        result.append(dict(split=split, arm=arm, maps=len(rows), lots=len({r["lot"] for r in rows}),
                           correct=sum(matrix[c][c] for c in CLASSES),
                           macro_f1=sum(scored["per_class"][c]["f1"] for c in CLASSES) / len(CLASSES),
                           loc_hits=matrix["loc"]["loc"], loc_maps=loc_maps,
                           false_loc=sum(matrix[c]["loc"] for c in CLASSES if c != "loc"),
                           non_loc_maps=len(rows) - loc_maps,
                           **{key: changes[key] for key in ("gained_hit", "lost_hit", "added_false_loc", "removed_false_loc")}))
    return result


def check_reference(rows):
    """Check both archived #98 calls, their identities and the three original measurements."""
    with REFERENCE.open(newline="") as stream:
        archived = {r["id"]: r for r in csv.DictReader(stream)}
    if len(rows) != len(archived) or {r["id"] for r in rows} != archived.keys():
        raise ValueError("Development IDs differ from #98")
    for row in rows:
        ref = archived[row["id"]]
        if (any(row[k] != ref[k] for k in ("label", "lot", "area_only", BASE)) or
                any(not math.isclose(row[f], float(ref[f]), rel_tol=1e-12, abs_tol=1e-14) for f in FEATURES)):
            raise ValueError(f"Development baseline differs from #98 for {row['id']}")


def frozen_training(dataset, connectivity=8):
    hashes = json.loads(DATA.read_text())["dataset"]["manifest_sha256"]
    area_fit = json.loads(FIT.read_text())
    if area_fit["train_manifest_sha256"] != hashes["train"]:
        raise ValueError("Area cuts and training manifest differ")
    cuts = tuple(map(Fraction, area_fit["cut_fractions"][:2]))
    train = measure(dataset, "train", hashes["train"], cuts, connectivity)
    counts = Counter(r["label"] for r in train)
    if counts != {c: area_fit["training_maps_per_class_by_bin"][c][1] for c in CLASSES}:
        raise ValueError("Training groups differ from the frozen Q2 bin")
    return train, hashes, cuts


def run(dataset, output, compare_development=False):
    train, hashes, cuts = frozen_training(dataset)
    counts = Counter(r["label"] for r in train)
    oof = leave_one_lot_out(train)
    tables = {"train-oof.csv": oof, "train-scores.csv": scores(oof, "train_oof")}
    protocol = dict(train_manifest_sha256=hashes["train"], q2_cut_fractions=list(map(str, cuts)),
                    classes=CLASSES, training_counts=counts, training_lots=len({r["lot"] for r in train}),
                    grouping="leave one training lot out", connectivity=8, arms=ARMS)
    if compare_development:
        development = measure(dataset, "validation", hashes["validation"], cuts)
        for key in ("id", "image_sha256", "lot"):
            if {r[key] for r in train} & {r[key] for r in development}:
                raise ValueError(f"Training/development overlap in {key}")
        model = fit(train, ALL_FIELDS)
        exploratory = [classify(model, r, len(train)) for r in development]
        check_reference(exploratory)
        tables["development-exploratory.csv"] = exploratory
        tables["development-scores.csv"] = scores(exploratory, "development_exploratory")
        protocol["development_comparison"] = dict(manifest_sha256=hashes["validation"], training_fit=model)

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / name, rows)
    write_json(output / "protocol.json", protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Prepared lot17 dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare-development", action="store_true",
                        help="Also score the previously inspected development maps after training CV")
    args = parser.parse_args()
    run(args.dataset, args.output, args.compare_development)
