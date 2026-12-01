"""Exercise the one-shot budget, actual worker bootstrap, and paired scorer without a Pod."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runpod import q2_candidate as candidate, q2_pilot as pilot


class Candidate(unittest.TestCase):
    def test_single_allocation_and_shared_budget(self):
        cleanup = json.loads((candidate.PILOT / "receipt.json").read_text())["primary_cleanup"]
        history = dict(usd=cleanup["estimated_total_usd"], seconds=cleanup["estimated_total_seconds"])
        result = candidate.prices(.89, .01, history)
        self.assertEqual((result["work_seconds"], result["cleanup_seconds"]), (2700, 600))
        self.assertLessEqual(result["planned_pilot_usd"], 5)
        for invalid in (dict(history, usd=pilot.PRIOR_USD + 4.9),
                        dict(history, seconds=history["seconds"] + 200), dict(history, usd=float("nan"))):
            with self.assertRaises(ValueError):
                candidate.prices(.89, .01, invalid)
        owner = dict(id=12, head_sha="a" * 40)
        item = dict(id=42, workflow_run=owner, expired=False, name=candidate.MARKER)
        listing = dict(total_count=1, artifacts=[item])
        with patch.dict(os.environ, GH_TOKEN="test", AUTHORIZATION_ARTIFACT_ID="42", EXPECTED_SHA=owner["head_sha"]), \
                patch.object(candidate, "request", return_value=listing):
            candidate.guard(12)
            with self.assertRaises(RuntimeError):
                candidate.guard(13)
            listing["total_count"] += 1
            with self.assertRaises(RuntimeError):
                candidate.guard(12)

    def test_actual_bootstrap_contains_only_candidate_training_inputs(self):
        with patch.dict(os.environ, WAFER_Q2_ARM="protected"):
            program = pilot.bootstrap("c" * 40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "workspace/q2-source"
            program = program.replace("/workspace/q2-source", str(target))
            (root / "sitecustomize.py").write_text("import runpy\nrunpy.run_path = lambda *args, **kwargs: None\n")
            subprocess.run([sys.executable, "-c", program], check=True,
                           env={**os.environ, "WAFER_CONTROLLER_SHA": "c" * 40, "PYTHONPATH": str(root)})
            for path in ("analysis/qwen_q2_candidate.py", "runpod/q2-candidate.json", "runpod/q2_worker.py"):
                self.assertEqual((target / path).read_bytes(), (candidate.ROOT / path).read_bytes())
            self.assertFalse((target / "docs/evidence/qwen-q2-pilot/control").exists())
            with (candidate.AUDIT / "control-order.csv").open() as f:
                control = [r["id"] for r in csv.DictReader(f)]
            protected = json.loads((candidate.AUDIT / "candidate-order.json").read_text())
            ids = sorted(control)
            self.assertEqual([[ids[i] for i in order] for order in json.loads((target / "orders.json").read_text())],
                             [control, protected])
            self.assertLess(len(program), 55 * 1024)  # allow room for the rest of the 60 KiB Pod request
