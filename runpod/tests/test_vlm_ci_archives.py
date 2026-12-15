"""Receipt inventory checks require the evidence files in the repository checkout."""
import unittest

from runpod import vlm_ledger as ledger
from scripts import qwen_ci_archives as ci


class ReceiptInventory(unittest.TestCase):
    def test_fresh_seeds_and_cleanup_pinned_without_released_seed17(self):
        pins = ci.archive_pins()
        self.assertEqual(len(pins), 26)
        self.assertTrue({13630761886, ledger.RESULT_ID}.isdisjoint(pins))
        self.assertEqual({r['seed'] for r in ledger.COMPLETED}, {42, 123})
        for receipt in ledger.COMPLETED:
            self.assertEqual(pins[receipt['result_artifact_id']], (receipt['result_sha256'], 410_000_000))
            self.assertEqual(pins[receipt['independent_cleanup_artifact_id']],
                             (receipt['independent_cleanup_sha256'], 64_000))
        for key, (digest, limit) in pins.items():
            self.assertIsInstance(key, int)
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
            self.assertGreater(limit, 0)
