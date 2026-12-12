import os
import subprocess
import tarfile
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from analysis.dinov3_size_private import replay
from runpod import dinov3_size_holdout as study
from runpod import dinov3_worker as worker
from runpod.dinov3_controller import upload_weights
from runpod.dinov3_size_worker import HoldoutUpload
from runpod.dinov3_study_controller import check_create_payload, overlay
from wafervlm.core import LABELS, metrics, sha256_file, write_json, write_jsonl
from wafervlm.experiment import seal_output


class SizeHoldoutTests(unittest.TestCase):
    def test_freeze_and_compact_worker(self):
        eps = study.frozen()['endpoints']
        self.assertEqual(len(set(ep['selected_sha256'] for ep in eps.values())), 12)
        self.assertEqual(eps['seed17-small-lora']['source'], 'pilot')
        self.assertEqual(len(study.input_hashes()), 13)
        cmd, digest = overlay('size-holdout')
        self.assertEqual(len(digest), 64)
        check_create_payload({'cmd': [cmd]})

    def test_worker_waits_for_manifest_and_every_selected_tensor(self):
        filenames = ['config.json', 'model.safetensors', *study.input_hashes()]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {name: root/name for name in filenames}
            for name, path in files.items():
                path.write_bytes(name.encode())
            digests = {k: sha256_file(v) for k, v in files.items()}
            ready = threading.Event()
            with (patch.dict(os.environ, HF_HOME=tmp), patch.object(study, 'INPUTS', root/'staged'),
                  patch.object(worker, 'READY', ready), patch.object(worker, 'TOKEN', 'test'),
                  patch.object(worker, 'STATE', {'phase': 'await-base'}),
                  patch.object(worker, 'WEIGHTS', {'files_sha256': digests}),
                  patch.object(HoldoutUpload, 'weight_limits', dict.fromkeys(files, 1024)),
                  ThreadingHTTPServer(('127.0.0.1', 0), HoldoutUpload) as server):
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f'http://127.0.0.1:{server.server_port}'
                last = filenames[-1]
                try:
                    upload_weights(url, 'test', {k:v for k,v in files.items() if k != last}, {},
                                   record_progress=lambda *args: None, base_transfer=True)
                    self.assertFalse(ready.is_set())
                    upload_weights(url, 'test', {last: files[last]}, {},
                                   record_progress=lambda *args: None, base_transfer=True)
                    self.assertTrue(ready.is_set())
                    for name in study.input_hashes():
                        self.assertEqual(sha256_file(root/'staged'/name), digests[name])
                finally:
                    server.shutdown()
                    thread.join()

    def test_encryption_round_trip_and_invalid_recipient(self):
        script = study.ROOT / 'scripts/seal_dino_size_holdout.sh'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
                            '-subj', '/CN=fixture', '-keyout', 'key.pem', '-out', 'cert.pem'],
                           cwd=root, check=True, capture_output=True)
            original = b'private fixture\x00\xff' * 100
            (root / 'input').write_bytes(original)
            def encrypt(cert, output):
                return subprocess.run(['bash', script, cert, 'input', output], cwd=root, capture_output=True)
            encrypt('cert.pem', 'encrypted').check_returncode()
            self.assertNotIn(original, (root / 'encrypted').read_bytes())
            decrypted = subprocess.check_output(['openssl', 'cms', '-decrypt', '-binary', '-inform', 'DER',
                                                 '-in', 'encrypted', '-recip', 'cert.pem', '-inkey', 'key.pem'], cwd=root)
            self.assertEqual(decrypted, original)
            self.assertNotEqual(encrypt('input', 'invalid').returncode, 0)
            self.assertEqual(list(root.glob('invalid*')), [])

    def test_all_twelve_paired_scores_and_wrong_endpoint(self):
        self.check_cohort('size-holdout', 148, 143)

    def test_independent_lots_use_seven_f1_classes_and_eight_outputs(self):
        self.check_cohort('size-replication', 350, 332)

    def check_cohort(self, phase, maps, lots):
        reference = study.reference(phase)
        launch = dict(phase=phase, gpu=study.GPU, controller_sha='a'*40, image='test',
                      input_artifact=dict(freeze_sha256=sha256_file(study.FREEZE)))
        replication = phase == 'size-replication'
        if replication:
            self.assertEqual(study.input_hashes(phase)['manifest.jsonl'], study.REPLICA_SHA)
            check_create_payload({'cmd': [overlay(phase)[0]]})
            with self.assertRaisesRegex(ValueError, 'reservation'):
                study.verify(None, launch)
            launch['input_artifact']['manifest_sha256'] = study.REPLICA_SHA
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root/'hardware.json', dict(gpu=study.GPU, bf16_matmul_passed=True))
            for index, name in enumerate(study.frozen()['endpoints']):
                folder = root/'holdout'/name
                folder.mkdir(parents=True)
                rows = []
                for r in reference:
                    label = r['label']
                    pred = LABELS[(LABELS.index(label)+1) % len(LABELS)] if '-small-' in name else label
                    rows.append(dict(id=r['id'], label=label, image_sha256=r['image_sha256'],
                                     prediction=pred, response=pred, truncated=False, seconds=.1,
                                     forward_seconds=.05, probabilities=[float(k == pred) for k in LABELS]))
                write_jsonl(folder/'predictions.jsonl', rows)
                score = dict(metrics(rows), batch_size=8)
                if replication or index > 0:  # Historical exports had no CUDA peak measurement.
                    score['peak_allocated_bytes'] = 1234
                write_json(folder/'metrics.json', score)
                meta = dict(study.identity(name, launch['controller_sha'], launch['image'], phase), pid=1+index)
                write_json(folder/'run.json', meta)
                seal_output(folder)
            report = study.verify(root, launch)
            self.assertEqual((report['maps'], report['lot_groups'], report['holdout_predictions']), (maps, lots, maps * 12))
            for seed in ('17', '42', '123'):
                for pair in report['comparisons'][seed].values():
                    self.assertEqual(pair['delta']['macro_f1'], 1)
                    self.assertEqual(pair['base_only'], maps)
                    self.assertEqual(pair['paired_lot_percentile_95']['macro_f1'], [1, 1])
                    self.assertEqual(pair['paired_lot_percentile_95']['accuracy'], [1, 1])
            with tempfile.TemporaryDirectory() as directory:
                archive = Path(directory) / 'experiment.tar.gz'
                with tarfile.open(archive, 'w:gz') as tar:
                    tar.add(root, arcname='results')
                receipt = dict(report, archive_sha256=sha256_file(archive))
                diagnostics = replay(archive, launch, receipt)
                self.assertEqual(diagnostics['holdout_predictions'], maps * 12)
                expected_loc = [r['id'] for r in reference if r['label'] == 'loc']
                for pair in diagnostics['loc'].values():
                    self.assertEqual(pair, dict(rescued_by_base=expected_loc, regressed_on_base=[],
                                                both_wrong=[], both_correct=[]))
                models = diagnostics['models']
                first = next(iter(study.frozen()['endpoints']))
                if replication:
                    self.assertEqual(len(expected_loc), 50)
                    self.assertIsNone(models[first]['per_class']['near-full']['recall'])
                else:
                    self.assertIsNone(models[first]['peak_allocated_bytes'])
                self.assertEqual(models[name]['peak_allocated_bytes'], 1234)
                self.assertEqual(models['seed17-base-lora']['per_class']['loc']['recall'], 1)
                self.assertEqual(models['seed17-small-lora']['confusion_matrix']['loc']['near-full'], len(expected_loc))
                self.assertAlmostEqual(models[name]['batch_forward_seconds'], maps * .05)
                self.assertAlmostEqual(models[name]['batch_end_to_end_seconds'], maps * .1)
                with self.assertRaisesRegex(ValueError, 'Archive differs'):
                    replay(archive, launch, dict(receipt, archive_sha256='0' * 64))
                with self.assertRaisesRegex(ValueError, 'CPU replay differs'):
                    replay(archive, launch, dict(receipt, maps=147))
            write_json(folder/'run.json', dict(meta, selected_sha256='0'*64))
            seal_output(folder)
            with self.assertRaisesRegex(ValueError, 'endpoint or process'):
                study.verify(root, launch)
