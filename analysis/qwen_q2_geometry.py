"""Compare area alone with two spatial features on four area-matched development classes."""
import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from qwen_loc_review import read_image
from qwen_q2_errors import write_csv
from qwen_q2_pilot import DATA, FIT
from qwen_validation_errors import verified_rows
from wafervlm.core import write_json

CLASSES = ("center", "edge-loc", "loc", "scratch")
FEATURES = ("area", "radius", "elongation")


def pixel_masks(image):
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Expected an RGB wafer map")
    failed = (pixels == (255, 220, 0)).all(axis=2)
    wafer = failed | (pixels == (0, 90, 180)).all(axis=2)
    if (wafer | (pixels == 0).all(axis=2)).sum() != wafer.size or not wafer.any():
        raise ValueError("Unexpected wafer palette or empty map")
    return failed, wafer


def geometry_from_masks(failed, wafer, low, high):
    area = Fraction(int(failed.sum()), int(wafer.sum()))
    if not low < area <= high:
        return None
    points = np.column_stack(np.nonzero(failed))
    center = points.mean(axis=0)
    wafer_center = np.column_stack(np.nonzero(wafer)).mean(axis=0)
    radius = np.linalg.norm(center - wafer_center) / np.sqrt(wafer.sum() / np.pi)
    offsets = points - center
    minor, major = np.linalg.eigvalsh(offsets.T @ offsets)
    elongation = (major - minor) / (major + minor) if major + minor else 0.0
    return dict(area=float(area), radius=float(radius), elongation=float(elongation))


def features(image, low, high):
    return geometry_from_masks(*pixel_masks(image), low, high)


def measure(dataset, manifest, digest, cuts):
    rows = []
    for r in verified_rows(dataset / manifest, digest).values():
        if r["label"] in CLASSES:
            values = features(read_image(dataset, r), *cuts)
            if values is not None:
                rows.append(dict(id=r["id"], lot=r["lot"], label=r["label"], **values))
    return rows


def fit(train, fields=FEATURES):
    centers = {}
    for label in CLASSES:
        group = [r for r in train if r["label"] == label]
        if not group:
            raise ValueError(f"Empty training group for {label}")
        centers[label] = {f: float(np.median([r[f] for r in group])) for f in fields}
    scales = {}
    for f in fields:
        lo, hi = np.percentile([r[f] for r in train], (25, 75))
        if hi == lo:
            raise ValueError(f"Zero training IQR for {f}")
        scales[f] = float(hi - lo)
    return dict(class_medians=centers, pooled_iqr=scales)


def predict(model, row, fields):
    centers, scales = model["class_medians"], model["pooled_iqr"]
    return min(CLASSES, key=lambda c: sum(abs(row[f] - centers[c][f]) / scales[f] for f in fields))


def run(dataset, output):
    hashes = json.loads(DATA.read_text())["dataset"]["manifest_sha256"]
    area_fit = json.loads(FIT.read_text())
    if hashes["train"] != area_fit["train_manifest_sha256"]:
        raise ValueError("Area cuts and training manifest differ")
    cuts = tuple(map(Fraction, area_fit["cut_fractions"][:2]))
    train = measure(dataset, "train.jsonl", hashes["train"], cuts)
    expected_train = {c: area_fit["training_maps_per_class_by_bin"][c][1] for c in CLASSES}
    if Counter(r["label"] for r in train) != expected_train:
        raise ValueError("Training groups differ from the frozen Q2 bin")
    model = fit(train)
    validation = measure(dataset, "validation.jsonl", hashes["validation"], cuts)
    with (FIT.parent / "validation.csv").open(newline="") as f:
        expected = {r["id"] for r in csv.DictReader(f) if r["bin"] == "2" and r["label"] in CLASSES}
    if {r["id"] for r in validation} != expected:
        raise ValueError("Development comparison differs from the frozen Q2 bin")
    for row in validation:
        row["area_only"] = predict(model, row, ("area",))
        row["area_and_geometry"] = predict(model, row, FEATURES)
    scores = {}
    for label in CLASSES:
        group = [r for r in validation if r["label"] == label]
        scores[label] = dict(maps=len(group), **{k: sum(r[k] == label for r in group)
                                                 for k in ("area_only", "area_and_geometry")})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "geometry-validation.csv", validation)
    write_json(output / "geometry-fit.json", dict(train_manifest_sha256=hashes["train"],
               validation_manifest_sha256=hashes["validation"], q2_cut_fractions=list(map(str, cuts)),
               training_counts=Counter(r["label"] for r in train), model=model, validation=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
