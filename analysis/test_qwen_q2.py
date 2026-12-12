"""Q2 allocation order and matched-pair exposure invariants."""
import json
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from qwen_q2_pilot import pair_epoch


class MatchedEpoch(unittest.TestCase):
    def test_short_last_update_and_one_to_one_exposure(self):
        pairs = json.loads((ROOT / "docs/evidence/qwen-validation-area/training-pairs.json").read_text())
        self.assertEqual(Counter(p["peer_label"] for p in pairs), {"center": 13, "scratch": 12, "edge-loc": 12})
        ids = [p[k] for p in pairs for k in ("anchor", "peer")] + [str(i) for i in range(716)]
        for seed in (0, 17, 42):
            control = random.Random(seed).sample(ids, k=len(ids))
            matched = pair_epoch(control, pairs)
            self.assertCountEqual(control, matched)
            updates = set()
            for p in pairs:
                a, b = map(matched.index, (p["anchor"], p["peer"]))
                self.assertEqual(a + 1, b)
                self.assertEqual(a // 8, b // 8)
                updates.add(a // 8)
            self.assertEqual(len(updates), 37)
            remainder = set(str(i) for i in range(716))
            self.assertEqual([i for i in control if i in remainder], [i for i in matched if i in remainder])
        with self.assertRaises(ValueError):
            pair_epoch(ids, pairs + pairs[:1])


class Q2EvidenceReplay(unittest.TestCase):
    def test_protected_order_replays_and_keeps_each_pairs_update(self):
        from tempfile import TemporaryDirectory
        from qwen_q2_order import EVIDENCE, FIT, audit, read_control

        with TemporaryDirectory() as tmp:
            audit(Path(tmp))
            for name in ("candidate-order.json", "order-summary.json"):
                self.assertEqual((Path(tmp) / name).read_bytes(), (EVIDENCE / name).read_bytes())
        control, labels = read_control(EVIDENCE / "control-order.csv")
        pairs = json.loads((FIT.parent / "training-pairs.json").read_text())
        matched = pair_epoch(control, pairs)
        candidate = json.loads((EVIDENCE / "candidate-order.json").read_text())
        self.assertCountEqual(candidate, control)
        for i, key in enumerate(control):
            if labels[key] == "near-full":
                self.assertEqual(candidate[i], key)
        for p in pairs:
            i = candidate.index(p["anchor"])
            self.assertEqual(i // 8, matched.index(p["anchor"]) // 8)
            self.assertEqual(candidate[i + 1], p["peer"])
            self.assertEqual(i // 8, (i + 1) // 8)
        summary = json.loads((EVIDENCE / "order-summary.json").read_text())
        self.assertEqual(summary["candidate"]["unpaired_cross_update"], 30)
        self.assertEqual(summary["matched"]["unpaired_cross_update"], 441)

    def test_validation_replays_and_plate_contains_all_frozen_near_full_images(self):
        import hashlib
        import io
        from tempfile import TemporaryDirectory
        from PIL import Image
        from qwen_q2_errors import paired_rows, write_tables
        from qwen_q2_order import EVIDENCE

        rows, reference, endpoints = paired_rows()
        with TemporaryDirectory() as tmp:
            write_tables(rows, endpoints, Path(tmp))
            for path in Path(tmp).iterdir():
                self.assertEqual(path.read_bytes(), (EVIDENCE / path.name).read_bytes())
        ordering = {"regressed": 0, "both_wrong": 1, "both_correct": 2, "corrected": 3}
        cases = sorted((r for r in rows if r["label"] == "near-full"),
                       key=lambda r: (ordering[r["transition"]], r["lot"], r["id"]))
        expected = [reference[r["id"]]["image_sha256"] for r in cases]
        # Re-encode each unscaled 256x256 tile using the frozen dataset's PNG settings.
        found = []
        with Image.open(EVIDENCE / "near-full.png") as plate:
            for i in range(20):
                x, y = 20 + i % 4 * 292, 96 + i // 4 * 365 + 28
                buf = io.BytesIO()
                plate.crop((x, y, x + 256, y + 256)).save(buf, format="PNG")
                found.append(hashlib.sha256(buf.getvalue()).hexdigest())
        self.assertEqual(found, expected)


class ProtectedCandidateScoring(unittest.TestCase):
    def test_archived_inputs_score_as_themselves_and_misalignment_fails(self):
        import shutil
        import tempfile
        from runpod import q2_candidate as candidate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(candidate.ROOT / "docs/showcase/dinov3-seed17/validation.jsonl", root)
            out = root / "candidate/validation"
            out.mkdir(parents=True)
            for arm in ("control", "matched"):
                path = out / "predictions.jsonl"
                shutil.copy(candidate.PILOT / arm / "validation/predictions.jsonl", path)
                report = candidate.compare_predictions(root)
                self.assertEqual(report["arms"]["candidate"], report["arms"][arm])
                self.assertEqual(len(report["paired_predictions"]), 160)
                self.assertFalse(report["meets_pilot_criteria"])
                self.assertEqual(report["near_full_at_least_control"], arm == "control")
                self.assertEqual(report["retains_matched_q2_hits"], arm == "matched")
            path.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
            with self.assertRaisesRegex(ValueError, "reordered"):
                candidate.compare_predictions(root)

    def test_run_trains_only_one_fresh_candidate_then_validates_its_adapter(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from qwen_q2_candidate import CONFIG, run
        from qwen_q2_order import EVIDENCE
        from wafervlm import experiment

        config = json.loads(CONFIG.read_text())
        order = json.loads((EVIDENCE / "candidate-order.json").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "out/candidate/train"
            def fake_train(dataset, output, **kwargs):
                self.assertEqual(output, model)
                self.assertEqual(kwargs["epoch_order"], (["control"], order))
                self.assertEqual(kwargs["expected_initial_sha256"], config["initial_trainable_sha256"])
                self.assertEqual((kwargs["steps"], kwargs["accumulation"], kwargs["seed"], kwargs["device"]), (99, 8, 17, "cuda"))
                output.mkdir(parents=True)
                (output / "epoch-order.json").write_bytes((EVIDENCE / "candidate-order.json").read_bytes())
                return output
            with patch("qwen_q2_candidate.read_orders", return_value=(["control"], order)), \
                    patch.object(experiment, "train", side_effect=fake_train) as train, patch.object(experiment, "evaluate") as evaluate:
                run(root / "dataset", root / "out")
                train.assert_called_once()
                evaluate.assert_called_once_with(root / "dataset", root / "out/candidate/validation",
                                                 split="validation", adapter=model / "adapter")


class ProtectedOutcomeReplay(unittest.TestCase):
    def test_rebuilds_published_tables_and_known_paired_regressions(self):
        import csv
        from tempfile import TemporaryDirectory
        from qwen_q2_protected_results import EVIDENCE, write_report

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_report(output)
            for name in ("paired-validation.csv", "summary.json"):
                self.assertEqual((output / name).read_bytes(), (EVIDENCE / name).read_bytes())
            with (output / "paired-validation.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len({r["id"] for r in rows}), 160)
        self.assertEqual(Counter(r["regression_from_control"] for r in rows),
                         {"both": 21, "matched": 11, "candidate": 16, "none": 112})
        q2 = [r for r in rows if r["q2_loc"] == "True"]
        self.assertEqual(Counter(r["candidate"] for r in q2), {"edge-loc": 7, "loc": 1, "donut": 1})


class Q2Geometry(unittest.TestCase):
    def test_position_and_elongation_on_known_pixels(self):
        from fractions import Fraction
        import numpy as np
        from qwen_q2_geometry import features

        image = np.full((7, 7, 3), (0, 90, 180), dtype=np.uint8)
        image[3, 1:6] = (255, 220, 0)
        area = Fraction(5, 49)
        self.assertIsNone(features(image, area, Fraction(1)))
        centered = features(image, Fraction(0), area)
        self.assertAlmostEqual(centered["radius"], 0)
        self.assertAlmostEqual(centered["elongation"], 1)
        shifted = features(np.roll(image, 2, axis=0), Fraction(0), area)
        self.assertAlmostEqual(shifted["radius"], 2 / (49 / np.pi) ** 0.5)
        self.assertAlmostEqual(shifted["elongation"], centered["elongation"])

    def test_committed_fit_replays_calls_on_frozen_subset(self):
        import csv
        from qwen_q2_geometry import CLASSES, FEATURES, FIT, predict
        from qwen_q2_protected_results import EVIDENCE

        report = json.loads((EVIDENCE / "geometry-fit.json").read_text())
        with (FIT.parent / "validation.csv").open(newline="") as f:
            expected = {r["id"] for r in csv.DictReader(f) if r["label"] in CLASSES and r["bin"] == "2"}
        with (EVIDENCE / "geometry-validation.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 22)
        self.assertSetEqual({r["id"] for r in rows}, expected)
        for row in rows:
            measured = {f: float(row[f]) for f in FEATURES}
            for name, fields in (("area_only", ("area",)), ("area_and_geometry", FEATURES)):
                self.assertEqual(row[name], predict(report["model"], measured, fields))
