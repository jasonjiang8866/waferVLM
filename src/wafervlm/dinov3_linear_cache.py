"""Compare sealed full-image and cached linear fits from the same experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from wafervlm.confirmation import verify_tree
from wafervlm.core import read_jsonl


def read(folder, name):
    return json.loads((folder / (name + '.json')).read_text())


def compare(baseline, cached):
    folders = (Path(baseline), Path(cached))
    heads = []
    for folder in folders:
        heads.append(verify_tree(folder)['selected.safetensors'])
        if read(folder, 'status')['status'] != 'completed':
            raise ValueError('Both training runs must be complete')
    before, after = (read(f, 'run') for f in folders)
    left, right = dict(before['config']), dict(after['config'])
    if (right.pop('cache_linear_features', None) is not True or left != right
            or left['mode'] != 'linear' or left.get('cache_linear_features')):
        raise ValueError('Expected paired full-image and cached linear recipes')
    identity = ('source_sha', 'image_digest', 'gpu', 'cuda', 'packages', 'base_weights_sha256',
                'dataset_sha256', 'validation_sha256', 'model_revision', 'precision')
    if any(before[k] != after[k] for k in identity):
        raise ValueError('Paired run provenance differs')
    summaries = [read(f, 'training') for f in folders]
    history = [read(f, 'history') for f in folders]
    if any(len(h) != left['epochs'] for h in history):
        raise ValueError('Incomplete epoch history')
    epochs = []
    for i, (a, b) in enumerate(zip(*history, strict=True), 1):
        if a['epoch'] != i or b['epoch'] != i or any(a[k] != b[k] for k in ('examples_seen', 'optimizer_steps')):
            raise ValueError('Training exposure differs')
        epochs.append(dict(epoch=i, train_loss_delta=b['train_loss'] - a['train_loss'],
                           validation_loss_delta=b['validation']['cross_entropy'] - a['validation']['cross_entropy'],
                           macro_f1_delta=b['validation']['macro_f1'] - a['validation']['macro_f1']))
    rows = [read_jsonl(f / 'predictions.jsonl') for f in folders]
    changed = []
    max_probability_delta = 0.0
    for a, b in zip(*rows, strict=True):
        if any(a[k] != b[k] for k in ('id', 'label', 'image_sha256')):
            raise ValueError('Selected prediction identities differ')
        if a['prediction'] != b['prediction']:
            changed.append(a['id'])
        max_probability_delta = max(max_probability_delta, max(abs(x-y) for x, y in
                                    zip(a['probabilities'], b['probabilities'], strict=True)))
    a, b = (load_file(f / 'selected.safetensors') for f in folders)
    if set(a) != set(b) or any(a[k].shape != b[k].shape for k in a):
        raise ValueError('Selected head tensors differ in shape or coverage')
    full_image_seconds = [read(f, 'metrics')['mean_end_to_end_seconds'] for f in folders]
    return dict(epochs=epochs, examples_seen=history[0][-1]['examples_seen'],
                optimizer_steps=history[0][-1]['optimizer_steps'], validation_maps=len(rows[0]),
                selected_epochs=[s['selected_epoch'] for s in summaries], changed_label_ids=changed,
                max_probability_delta=max_probability_delta, selected_weight_sha256=heads,
                max_weight_delta=max(float(np.abs(a[k] - b[k]).max()) for k in a),
                elapsed_seconds=[s['elapsed_seconds'] for s in summaries],
                selected_full_image_seconds_per_map=full_image_seconds,
                peak_allocated_bytes=[s['peak_allocated_bytes'] for s in summaries],
                cached_features=summaries[1]['cached_features'],
                feature_extraction_seconds=summaries[1]['feature_extraction_seconds'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('cached', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.cached), indent=2, allow_nan=False))
