"""Rebuild the paired validation audit and the true near-full image plate on CPU."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from qwen_loc_review import area_counts, read_image
from qwen_q2_order import PILOT
from qwen_q2_pilot import DATA, FIT
from qwen_validation_errors import REFERENCE, load_predictions, verified_rows
from wafervlm.core import LABELS, metrics, parse_label, write_json

ARMS = ("control", "matched")
TRANSITIONS = {(True, True): "both_correct", (True, False): "regressed",
               (False, True): "corrected", (False, False): "both_wrong"}


def paired_rows():
    digest = json.loads(DATA.read_text())["dataset"]["manifest_sha256"]["validation"]
    reference = verified_rows(REFERENCE, digest)
    historical, endpoints, _ = load_predictions()
    history = {r["id"]: r for r in historical}
    with (FIT.parent / "validation.csv").open(newline="") as f:
        areas = list(csv.DictReader(f))
    by_id = {r["id"]: r for r in areas}
    if len(areas) != len(reference) or by_id.keys() != reference.keys():
        raise ValueError("Incomplete validation area table")
    receipt = json.loads((PILOT / "receipt.json").read_text())["arms"]
    predictions = {}
    for arm in ARMS:
        path = PILOT / arm / "validation/predictions.jsonl"
        predictions[arm] = verified_rows(path, receipt[arm]["predictions_sha256"])
        if list(predictions[arm]) != list(reference):
            raise ValueError(f"Validation ID/order mismatch for {arm}")
    rows = []
    for key, ref in reference.items():
        label = ref["label"]
        area = by_id[key]
        if area["label"] != label:
            raise ValueError(f"Area label mismatch at {key}")
        yellow, total = int(area["yellow_pixels"]), int(area["wafer_pixels"])
        row = dict(id=key, image_sha256=ref["image_sha256"], lot=ref["lot"], label=label,
                   area_bin=int(area["bin"]), yellow_pixels=yellow, wafer_pixels=total,
                   defect_area_pct=round(100 * yellow / total, 4))
        for arm in ARMS:
            pred = predictions[arm][key]
            if (pred["image_sha256"] != ref["image_sha256"] or pred["label"] != label
                    or parse_label(pred["response"], pred["truncated"]) != pred["prediction"]):
                raise ValueError(f"Prediction mismatch at {arm}/{key}")
            row[arm] = pred["prediction"] or "invalid"
        row["transition"] = TRANSITIONS[row["control"] == label, row["matched"] == label]
        row.update({e: history[key][e] or "invalid" for e in endpoints})
        row["historical_correct_of_six"] = sum(row[e] == label for e in endpoints)
        rows.append(row)
    return rows, reference, endpoints


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(rows, endpoints, output):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired-validation.csv", rows)
    scores = {}
    for arm in ARMS:
        score = metrics([{"label": r["label"], "prediction": None if r[arm] == "invalid" else r[arm]}
                         for r in rows])
        write_csv(output / f"confusion-{arm}.csv",
                  [{"true_label": label, **score["confusion_matrix"][label]} for label in LABELS])
        scores[arm] = {k: score[k] for k in ("accuracy", "macro_f1", "invalid_rate")}
    groups = {}
    for label in ("near-full", "random"):
        subset = [r for r in rows if r["label"] == label]
        groups[label] = {arm: dict(Counter(r[arm] for r in subset)) for arm in ARMS}
        groups[label]["historical"] = {e: Counter(r[e] for r in subset) for e in endpoints}
    regressed = [r for r in rows if r["label"] == "near-full" and r["transition"] == "regressed"]
    history = {e: sum(r[e] == "near-full" for r in regressed) for e in endpoints}
    report = dict(arms=scores, transitions=Counter(r["transition"] for r in rows),
                  near_full_and_random=groups,
                  regressed_near_full=dict(maps=len(regressed), lots=len({r["lot"] for r in regressed}),
                                           area_bins=Counter(r["area_bin"] for r in regressed),
                                           area_pct_range=[min(r["defect_area_pct"] for r in regressed),
                                                           max(r["defect_area_pct"] for r in regressed)] if regressed else [],
                                           historical_correct=history))
    write_json(output / "validation-summary.json", report)


def make_plate(rows, reference, dataset, path):
    groups = ["regressed", "both_wrong", "both_correct", "corrected"]
    cases = sorted((r for r in rows if r["label"] == "near-full"),
                   key=lambda r: (groups.index(r["transition"]), r["lot"], r["id"]))
    if len(cases) != 20:
        raise ValueError("Expected all 20 true near-full validation maps")
    cols, tile, width, height, margin, top = 4, 256, 292, 365, 20, 96
    sheet = Image.new("RGB", (cols * width + 2 * margin, top + 5 * height + margin), "#f3f4f1")
    draw = ImageDraw.Draw(sheet)
    title, normal, small = (ImageFont.load_default(size=s) for s in (33, 19, 16))
    draw.text((margin, 12), "Qwen validation  /  20 true near-full maps", font=title, fill="#182521")
    draw.text((margin, 59), "All maps by transition, then lot and ID. Area = yellow pixels / on-wafer pixels.",
              font=normal, fill="#34453f")
    colors = {"regressed": "#963b2e", "both_wrong": "#66583d", "both_correct": "#176750", "corrected": "#176750"}
    for index, row in enumerate(cases):
        ref = reference[row["id"]]
        wafer = read_image(dataset, ref)
        if area_counts(dataset, ref) != (row["yellow_pixels"], row["wafer_pixels"]):
            raise ValueError(f"Published pixel counts differ for {row['id']}")
        x, y = margin + index % cols * width, top + index // cols * height
        draw.text((x, y), row["transition"].replace("_", " ").upper(), font=normal, fill=colors[row["transition"]])
        sheet.paste(wafer, (x, y + 28))
        draw.text((x, y + tile + 34), f"{row['lot']}   {row['id'][:8]}   {row['defect_area_pct']:.1f}%",
                  font=small, fill="#34453f")
        draw.text((x, y + tile + 58), f"Control: {row['control']}", font=normal, fill="#182521")
        draw.text((x, y + tile + 81), f"Matched: {row['matched']}", font=normal, fill="#182521")
    sheet.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, help="Render all near-full images from a prepared lot17 dataset")
    args = parser.parse_args()
    rows, reference, endpoints = paired_rows()
    write_tables(rows, endpoints, args.output)
    if args.dataset is not None:
        make_plate(rows, reference, args.dataset, args.output / "near-full.png")
