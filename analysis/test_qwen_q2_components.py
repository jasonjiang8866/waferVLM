"""Synthetic image, lot isolation and frozen Q2 evidence regressions."""
import csv
import json
import math
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import qwen_q2_components as study
from wafervlm.core import sha256_file, write_jsonl

PASS, FAIL, OUTSIDE = (0, 90, 180), (255, 220, 0), (0, 0, 0)
EVIDENCE = study.ROOT / "docs/evidence/qwen-q2-components"


def wafer(size):
    return np.full((size, size, 3), PASS, dtype=np.uint8)


class ComponentImages(unittest.TestCase):
    def test_equal_area_radius_and_elongation_hide_fragmentation(self):
        blob, scatter = wafer(13), wafer(13)
        blob[5:8, 5:8] = FAIL
        for y in (2, 6, 10):
            for x in (2, 6, 10):
                scatter[y, x] = FAIL
        a, b = (study.features(img, 0, 1) for img in (blob, scatter))
        for field in study.FEATURES:
            self.assertAlmostEqual(a[field], b[field])
        self.assertEqual((a["component_count"], b["component_count"]), (1, 9))
        self.assertEqual((a["largest_share"], b["largest_share"]), (1, 1 / 9))
        self.assertAlmostEqual(a["largest_compactness"], math.pi / 4)
        self.assertEqual(a["component_dispersion"], 0)
        self.assertAlmostEqual(b["component_dispersion"], math.sqrt(64 * math.pi / (3 * 169)))

    def test_diagonals_connect_without_sharing_perimeter_and_rows_do_not_wrap(self):
        image = wafer(7)
        image[0, 0] = image[1, 1] = FAIL
        row = study.features(image, 0, 1)
        self.assertEqual(row["component_count"], 1)
        self.assertAlmostEqual(row["largest_compactness"], 4 * math.pi * 2 / 8**2)
        image = wafer(7)
        image[1, -1] = image[2, 0] = FAIL
        self.assertEqual(study.features(image, 0, 1)["component_count"], 2)

    def test_compactness_counts_hole_edges_and_averages_tied_largest_shapes(self):
        ring = wafer(5)
        ring[:3, :3] = FAIL
        ring[1, 1] = OUTSIDE
        row = study.features(ring, 0, 1)
        self.assertEqual(row["area"], 8 / 24)
        self.assertAlmostEqual(row["largest_compactness"], 4 * math.pi * 8 / 16**2)
        tied = wafer(12)
        tied[1:3, 1:3] = tied[8, 3:7] = FAIL
        original = study.features(tied, 0, 1)
        self.assertEqual(original["largest_share"], 0.5)
        self.assertAlmostEqual(original["largest_compactness"], (math.pi / 4 + 16 * math.pi / 100) / 2)
        for image in (np.rot90(tied), np.fliplr(tied), np.roll(tied, 1, axis=0)):
            transformed = study.features(image, 0, 1)
            for field in study.COMPONENTS:
                self.assertAlmostEqual(original[field], transformed[field])

    def test_dispersion_weights_centroids_by_area_and_excludes_background(self):
        image = wafer(7)
        image[0, 0] = OUTSIDE
        image[1:3, 1:3] = image[6, 6] = FAIL
        row = study.features(image, 0, 1)
        self.assertEqual(row["largest_share"], 4 / 5)
        self.assertAlmostEqual(row["largest_compactness"], math.pi / 4)
        self.assertAlmostEqual(row["component_dispersion"], math.sqrt((4 / 25) * (2 * 4.5**2) * math.pi / 48))

    def test_exact_q2_endpoints_and_palette(self):
        image = wafer(5)
        self.assertIsNone(study.features(image, 0, 1))
        image[1, 1] = FAIL
        area = Fraction(1, 25)
        self.assertIsNone(study.features(image, area, 1))
        self.assertEqual(study.features(image, 0, area)["area"], float(area))
        for bad in (np.zeros_like(image), image[:, :, 0], image + 1):
            with self.assertRaises(ValueError):
                study.features(bad, 0, 1)


class GroupedEvaluation(unittest.TestCase):
    def test_four_class_macro_f1_and_paired_loc_counts(self):
        rows = []
        for label, after in zip(study.CLASSES, ("center", "loc", "edge-loc", "loc"), strict=True):
            calls = dict.fromkeys(study.ARMS, label)
            calls[study.FULL] = after
            rows.append(dict(lot=label, label=label, **calls))
        result = {r["arm"]: r for r in study.scores(rows, "fixture")}
        self.assertEqual(result[study.BASE]["macro_f1"], 1)
        full = result[study.FULL]
        self.assertEqual((full["macro_f1"], full["correct"], full["loc_hits"], full["false_loc"]), (0.25, 1, 0, 2))
        self.assertEqual((full["gained_hit"], full["lost_hit"], full["added_false_loc"], full["removed_false_loc"]),
                         (0, 1, 2, 0))

    def test_each_fit_excludes_every_member_of_its_lot(self):
        train = [dict(id=f"{lot}-{i}", lot=lot, label=label,
                      **{f: 10 * k + i for f in study.ALL_FIELDS})
                 for k, lot in enumerate(("a", "b", "c", "d"))
                 for i, label in enumerate(study.CLASSES)]
        with patch.object(study, "fit", wraps=study.fit) as fitted:
            calls = study.leave_one_lot_out(train)
        self.assertEqual(len(fitted.call_args_list), 4)
        for args, held in zip(fitted.call_args_list, ("a", "b", "c", "d"), strict=True):
            self.assertCountEqual([r["id"] for r in args.args[0]], [r["id"] for r in train if r["lot"] != held])
        self.assertEqual({r["fit_maps"] for r in calls}, {12})
        self.assertEqual(calls, study.leave_one_lot_out(list(reversed(train))))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            study.leave_one_lot_out(train + train[:1])
        with self.assertRaisesRegex(ValueError, "Empty training group"):
            study.leave_one_lot_out([r for r in train if r["label"] != "loc" or r["lot"] == "a"])
        with self.assertRaisesRegex(ValueError, "Zero training IQR"):
            study.leave_one_lot_out([{**r, "component_count": 1} for r in train])

    def test_manifest_and_image_identity_gate_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = wafer(256)
            image[0, 0] = FAIL
            png = root / "sample.png"
            Image.fromarray(image).save(png)
            ref = dict(id="a", lot="l", label="loc", split="train", image=png.name, image_sha256=sha256_file(png))
            manifest = root / "train.jsonl"
            write_jsonl(manifest, [ref])
            digest = sha256_file(manifest)
            self.assertEqual(study.measure(root, "train", digest, (0, 1))[0]["largest_share"], 1)
            with self.assertRaisesRegex(ValueError, "Unexpected SHA-256"):
                study.measure(root, "train", "changed", (0, 1))
            with self.assertRaisesRegex(ValueError, "split"):
                study.measure(root, "test", digest, (0, 1))
            png.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image hash mismatch"):
                study.measure(root, "train", digest, (0, 1))


def measurements(name):
    with (EVIDENCE / name).open(newline="") as stream:
        return [{**{k: r[k] for k in ("id", "lot", "label", "image_sha256")},
                 **{f: int(r[f]) if f == "component_count" else float(r[f]) for f in study.ALL_FIELDS}}
                for r in csv.DictReader(stream)]


class EvidenceReplay(unittest.TestCase):
    def test_train_only_replays_every_out_of_lot_prediction_without_development(self):
        train = measurements("train-oof.csv")
        self.assertEqual(Counter(r["label"] for r in train), {"loc": 37, "center": 16, "edge-loc": 32, "scratch": 25})
        lots = Counter(r["lot"] for r in train)
        self.assertEqual(Counter(lots.values()), {1: 104, 2: 3})
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "measure", return_value=train) as measured:
            root = Path(tmp)
            study.run(root, root)
            self.assertEqual([call.args[1] for call in measured.call_args_list], ["train"])
            self.assertFalse((root / "development-exploratory.csv").exists())
            for name in ("train-oof.csv", "train-scores.csv"):
                self.assertEqual((root / name).read_bytes(), (EVIDENCE / name).read_bytes())

    def test_development_replays_all_arms_and_both_archived_controls(self):
        train = measurements("train-oof.csv")
        dev = measurements("development-exploratory.csv")
        self.assertEqual((len(dev), len({r["lot"] for r in dev})), (22, 22))
        self.assertTrue({r["lot"] for r in train}.isdisjoint(r["lot"] for r in dev))
        model = study.fit(train, study.ALL_FIELDS)
        saved_fit = json.loads((EVIDENCE / "protocol.json").read_text())["development_comparison"]["training_fit"]
        old_fit = json.loads(study.REFERENCE.with_name("geometry-fit.json").read_text())["model"]
        for reference, fields in ((saved_fit, study.ALL_FIELDS), (old_fit, study.FEATURES)):
            for key, values in [("pooled_iqr", model["pooled_iqr"]), *model["class_medians"].items()]:
                expected = reference[key] if key == "pooled_iqr" else reference["class_medians"][key]
                np.testing.assert_allclose([values[f] for f in fields], [expected[f] for f in fields],
                                           rtol=1e-12, atol=1e-14)
        rows = [study.classify(model, r, len(train)) for r in dev]
        study.check_reference(rows)
        with self.assertRaisesRegex(ValueError, "baseline differs"):
            study.check_reference([{**rows[0], "area_only": "invalid"}, *rows[1:]])
        with tempfile.TemporaryDirectory() as tmp:
            for name, entries in (("development-exploratory.csv", rows),
                                  ("development-scores.csv", study.scores(rows, "development_exploratory"))):
                path = Path(tmp) / name
                study.write_csv(path, entries)
                self.assertEqual(path.read_bytes(), (EVIDENCE / name).read_bytes())
