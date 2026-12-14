"""Regression checks for the training-only count × compactness experiment."""
import csv
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import qwen_q2_components as components
import qwen_q2_factorial as study

EVIDENCE = study.ROOT / "docs/evidence/qwen-q2-factorial"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def measured(neighbors):
    rows = []
    for row in read(EVIDENCE / "train-oof.csv"):
        if int(row["neighbors"]) == neighbors:
            r = {k: row[k] for k in ("id", "lot", "label", "image_sha256")}
            r.update({k: float(row[k]) for k in study.ARMS["both"]})
            r[study.COUNT] = int(row[study.COUNT])
            rows.append(r)
    return rows


class FactorialTests(unittest.TestCase):
    def test_diagonal_touch_changes_connectivity_but_perimeter_stays_axial(self):
        rgb = np.full((6, 6, 3), (0, 90, 180), dtype=np.uint8)
        for i in range(3):
            rgb[i, i] = (255, 220, 0)
        four = components.features(rgb, 0, 1, connectivity=4)
        eight = components.features(rgb, 0, 1, connectivity=8)
        self.assertEqual(components.features(rgb, 0, 1), eight)
        self.assertEqual((four[study.COUNT], eight[study.COUNT]), (3, 1))
        self.assertAlmostEqual(four[study.COMPACT], math.pi / 4)
        self.assertAlmostEqual(eight[study.COMPACT], math.pi / 12)
        for field in study.FEATURES:
            self.assertEqual(four[field], eight[field])
        with self.assertRaises(ValueError):
            components.features(rgb, 0, 1, connectivity=6)

    def test_repeated_assignment_is_deterministic_and_lot_disjoint(self):
        rows = measured(8)
        lots = [r["lot"] for r in rows]
        split = study.split_lots(lots, 0)
        self.assertEqual(split, study.split_lots(reversed(lots), 0))
        self.assertNotEqual(split, study.split_lots(lots, 1))
        self.assertEqual(sorted(Counter(split.values()).values()), [21, 21, 21, 22, 22])
        fitted = []
        original_fit = study.fit

        def record(peers, fields):
            model = original_fit(peers, fields)
            fitted.append(({r["lot"] for r in peers}, model))
            return model

        with patch.object(study, "fit", side_effect=record), patch.object(study, "predict", wraps=study.predict) as predict:
            calls = study.cross_fit(rows, split)
        self.assertEqual(len(fitted), 5)
        self.assertEqual(len(calls), 110)
        self.assertEqual(predict.call_count, 440)
        for call in predict.call_args_list:
            model, row, _ = call.args
            seen = next(lots for lots, m in fitted if m is model)
            self.assertEqual(seen, {lot for lot in split if split[lot] != split[row["lot"]]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            study.cross_fit(rows + rows[:1], split)
        with self.assertRaisesRegex(ValueError, "match"):
            study.cross_fit(rows, {})
        with self.assertRaisesRegex(ValueError, "Missing"):
            study.split_lots(["", "lot1"])

    def test_pooled_rates_factorial_signs_and_paired_resampling(self):
        matrix = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 2, 0], [0, 0, 1, 1]])
        np.testing.assert_allclose(study.rates(matrix), [(2/3 + 2/3 + 4/7 + 2/3) / 4, 2/3, 2/5, 1/2])
        cells = np.array([0.25, 0.5, 0.375, 0.875])
        self.assertEqual(study.CONTRASTS["count_main"] @ cells, 0.375)
        self.assertEqual(study.CONTRASTS["compact_main"] @ cells, 0.25)
        self.assertEqual(study.CONTRASTS["interaction"] @ cells, 0.25)
        # A double-map lot receives one common weight for all of its predictions.
        lots = np.array([[matrix] * 4, [2 * matrix] * 4])
        repeated = study.rates(lots)
        effects = study.effects(lots, np.array([[2, 0], [1, 1], [0, 2]]), repeated, 8)
        for row in effects:
            for key in ("logo", "ci_low", "ci_high", "positive", "negative"):
                self.assertAlmostEqual(row[key], 0)

    def test_identity_and_decision_drift_fail_replay(self):
        rows = measured(8)
        calls = study.cross_fit(rows, study.split_lots(r["lot"] for r in rows))
        study.check_reference(rows, calls, 8)
        with self.assertRaisesRegex(ValueError, "differs"):
            study.check_reference([{**rows[0], "lot": "other"}, *rows[1:]], calls, 8)
        calls[rows[0]["id"]]["count"] = "invalid"
        with self.assertRaisesRegex(ValueError, "differs"):
            study.check_reference(rows, calls, 8)

    def test_replay_without_images_uses_training_only_and_reproduces_all_calls(self):
        def measurements(dataset, split, digest, cuts, neighbors):
            self.assertEqual(split, "train")
            return measured(neighbors)

        with tempfile.TemporaryDirectory() as tmp, patch.object(components, "measure", side_effect=measurements) as get:
            output = Path(tmp) / "replay"
            study.run(Path(tmp), output)
            self.assertEqual([call.args[-1] for call in get.call_args_list], [8, 4])
            for name in ("train-oof.csv", "confusion.csv", "protocol.json"):
                self.assertEqual((output / name).read_bytes(), (EVIDENCE / name).read_bytes())
            for name in ("scores.csv", "effects.csv"):
                actual, expected = read(output / name), read(EVIDENCE / name)
                self.assertEqual(len(actual), len(expected))
                for a, b in zip(actual, expected):
                    self.assertEqual(a.keys(), b.keys())
                    for field in a:
                        if a[field] != b[field]:
                            self.assertAlmostEqual(float(a[field]), float(b[field]), places=12)
