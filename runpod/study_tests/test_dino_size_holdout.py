import os
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from runpod import dinov3_size_holdout as study
from runpod import dinov3_worker as worker
from runpod.dinov3_controller import upload_weights
from runpod.dinov3_size_worker import HoldoutUpload
from runpod.dinov3_study import reference_for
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

    def test_all_twelve_paired_scores_and_wrong_endpoint(self):
        reference = reference_for('holdout')
        launch = dict(phase='size-holdout', gpu=study.GPU, controller_sha='a'*40, image='test',
                      input_artifact=dict(freeze_sha256=sha256_file(study.FREEZE)))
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
                write_json(folder/'metrics.json', dict(metrics(rows), batch_size=8))
                meta = dict(study.identity(name, launch['controller_sha'], launch['image']), pid=1+index)
                write_json(folder/'run.json', meta)
                seal_output(folder)
            report = study.verify(root, launch)
            self.assertEqual((report['maps'], report['lot_groups'], report['holdout_predictions']), (148,143,1776))
            for seed in ('17', '42', '123'):
                for pair in report['comparisons'][seed].values():
                    self.assertEqual(pair['delta']['macro_f1'], 1)
                    self.assertEqual(pair['base_only'],148)
                    self.assertEqual(pair['paired_lot_percentile_95']['accuracy'], [1, 1])
            write_json(folder/'run.json', dict(meta, selected_sha256='0'*64))
            seal_output(folder)
            with self.assertRaisesRegex(ValueError, 'endpoint or process'):
                study.verify(root, launch)
