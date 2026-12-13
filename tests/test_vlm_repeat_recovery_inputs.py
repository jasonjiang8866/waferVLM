import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from runpod import vlm_ledger as ledger, vlm_repeat_inputs as inputs
from scripts import prepare_confirmation_inputs as releases, qwen_ci_archives as ci


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / 'verified'
        self.pins = {12: (sha(b'abc'), 3), 14: (sha(b'def'), 3)}

    def bundle(self, *items):
        dest = self.root / 'bundle.zip'
        with zipfile.ZipFile(dest, 'w') as archive:
            for name, value in items:
                archive.writestr(name, value)
        return dest

    def test_release_matches_pin_and_publishes_atomically(self):
        dest = self.root / 'verified.zip'
        for step, spec in releases.RELEASES.items():
            with patch.dict(spec, zip_sha=sha(b'good')):
                with patch('urllib.request.urlopen', return_value=io.BytesIO(b'good')) as request:
                    releases.download_release(step, dest)
                request.assert_called_once_with(
                    f"https://github.com/jasonjiang8866/waferVLM/releases/download/"
                    f"{spec['tag']}/wafervlm-run-{spec['run']}.zip", timeout=60)
                with patch('urllib.request.urlopen', return_value=io.BytesIO(b'bad')):
                    with self.assertRaisesRegex(ValueError, 'checksum'):
                        releases.download_release(step, dest)
                self.assertEqual(dest.read_bytes(), b'good')

    def test_preflight_prefers_verified_local_archives_but_checks_them(self):
        (self.root / 'historical-result.zip').write_bytes(b'wrong')
        (self.root / 'repeat-input-cache').mkdir()
        (self.root / 'repeat-input-cache/seed17-200.zip').write_bytes(b'wrong')
        with patch.object(releases, 'download_release') as get, patch.object(ledger, 'artifact_bytes') as fetch:
            with self.assertRaisesRegex(ValueError, 'checksum mismatch: seed17-200'):
                inputs.preflight_inputs(self.root)
            get.assert_not_called()
            fetch.assert_not_called()
        self.assertEqual((self.root / 'repeat-input-cache/seed17-250.zip').read_bytes(), b'wrong')

    def test_all_fresh_seeds_and_cleanup_pinned_without_seed17(self):
        pins = ci.archive_pins()
        self.assertEqual(len(pins), 26)
        for item in inputs.inputs().values():
            if item['seed'] == 17:
                self.assertNotIn(item['artifact_id'], pins)
            else:
                self.assertEqual(pins[item['artifact_id']][0], item['zip_sha256'])
                receipt = item['receipt']
                self.assertEqual(pins[receipt['independent_cleanup_artifact_id']],
                                 (receipt['independent_cleanup_sha256'], 64000))

    def test_remote_wrapper_and_local_recovery_rehash_each_original(self):
        bundle = self.bundle(('14.zip', b'def'), ('12.zip', b'abc'))
        with patch.object(ci, 'archive_pins', return_value=self.pins), \
                patch.object(ledger, '_artifact_bytes_once', return_value=bundle.read_bytes()) as fetch, \
                patch.dict(os.environ, WAFER_VLM_CI_ARCHIVES=str(self.cache)):
            digest = sha(bundle.read_bytes())
            ci.stage(self.cache, dict(id=43, digest='sha256:' + digest))
            fetch.assert_called_once_with(43, digest, ci.MAX_BUNDLE)
            self.assertEqual(ledger.artifact_bytes(12, *self.pins[12]), b'abc')
            with self.assertRaisesRegex(RuntimeError, 'size'):
                ledger.artifact_bytes(12, sha(b'abc'), 2)
            (self.cache / '12.zip').write_bytes(b'xyz')
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                ledger.artifact_bytes(12, *self.pins[12])
            with self.assertRaisesRegex(ValueError, 'fresh'):
                ci.stage(self.cache, bundle)
            ci.stage(self.root / 'offline', bundle)
            self.assertEqual((self.root / 'offline/12.zip').read_bytes(), b'abc')
            self.assertEqual(fetch.call_count, 1)

    def test_no_partial_cache_for_wrong_size_hash_members_or_path(self):
        with patch.object(ci, 'archive_pins', return_value=self.pins):
            for extra in [(), (('14.zip', b'bad'),), (('14.zip', b'large'),),
                          (('../14.zip', b'def'),), (('14.zip', b'def'), ('16.zip', b''))]:
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    ci.stage(self.cache, self.bundle(('12.zip', b'abc'), *extra))
                self.assertFalse(self.cache.exists())
            with self.assertWarns(UserWarning):
                duplicate = self.bundle(('12.zip', b'abc'), ('14.zip', b'def'), ('14.zip', b'def'))
            with self.assertRaises(ValueError):
                ci.stage(self.cache, duplicate)
            self.assertFalse(self.cache.exists())

    def test_renewal_after_verified_bootstrap_or_within_last_two_weeks(self):
        now = datetime(2026, 12, 13, tzinfo=timezone.utc)
        near = dict(name=ci.NAME, expired=False, expires_at=(now + timedelta(days=14)).isoformat())
        later = dict(near, expires_at=(now + timedelta(days=15)).isoformat())
        self.assertEqual(ci.select_mirror([dict(near, expired=True), dict(later, name='other')], now),
                         (None, True))
        self.assertEqual(ci.select_mirror([near], now), (near, True))
        self.assertEqual(ci.select_mirror([later, near], now), (later, False))
