"""Frozen-model Small/Base inference and CPU acceptance on the published lot holdout."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from runpod.dinov3_size17 import GPU
from runpod.dinov3_study import ROOT, plan, reference_for, unpack_zip, verify_predictions
from runpod.vlm_holdout import MANIFEST, bootstrap
from wafervlm.confirmation import verify_tree
from wafervlm.core import read_jsonl, sha256_file, write_json, write_jsonl
from wafervlm.dinov3_backbones import BACKBONES

FREEZE = ROOT / 'configs/dinov3-size-holdout.json'
INPUTS = Path('/workspace/size-holdout-inputs')


def frozen():
    spec = json.loads(FREEZE.read_text())
    expected = {f'seed{s}-{b}-{m}' for s in (17, 42, 123)
                for b in ('small', 'base') for m in ('linear', 'lora')}
    if set(spec['endpoints']) != expected or spec['manifest_sha256'] != plan()['holdout_manifest_sha256']:
        raise ValueError('Expected all twelve size endpoints and the reserved lot manifest')
    return spec


def input_hashes():
    spec = frozen()
    return {'manifest.jsonl': spec['manifest_sha256'], **{
        name + '.safetensors': ep['selected_sha256'] for name, ep in spec['endpoints'].items()}}


def staged_files():
    directory = Path(os.environ['RUNNER_TEMP']) / 'dino-size-holdout-inputs'
    hashes = input_hashes()
    paths = {name: directory / name for name in hashes}
    for name, digest in hashes.items():
        if sha256_file(paths[name]) != digest:
            raise ValueError('Incorrect staged holdout input: ' + name)
    return paths


def stage(directory, archives):
    """Read immutable archives and copy only the twelve selected tensor files."""
    spec = frozen()
    directory.mkdir(parents=True, exist_ok=True)
    if sha256_file(MANIFEST) != spec['manifest_sha256']:
        raise ValueError('Reserved manifest changed')
    shutil.copyfile(MANIFEST, directory / 'manifest.jsonl')
    for key, pin in spec['artifacts'].items():
        with tempfile.TemporaryDirectory() as tmp:
            root = unpack_zip(archives[key], Path(tmp) / 'export', pin)
            for name, ep in spec['endpoints'].items():
                if ep['source'] != key:
                    continue
                folder = root / 'models' / ep['folder']
                info = json.loads((folder / 'run.json').read_text())
                seed, size, mode = name.split('-')
                if (verify_tree(folder)['selected.safetensors'] != ep['selected_sha256']
                        or info['config']['seed'] != int(seed[4:]) or info['config']['mode'] != mode
                        or info['gpu'] != GPU or info['base_weights_sha256'] != BACKBONES[size].weights_sha256):
                    raise ValueError('Frozen training export differs: ' + name)
                shutil.copyfile(folder / 'selected.safetensors', directory / (name + '.safetensors'))
    for name, digest in input_hashes().items():
        if sha256_file(directory / name) != digest:
            raise ValueError('Incomplete frozen inputs: ' + name)


def stage_original_archives():
    from runpod.vlm_ledger import artifact_bytes
    with tempfile.TemporaryDirectory() as tmp:
        archives = {}
        for key, pin in frozen()['artifacts'].items():
            path = Path(tmp) / (key + '.zip')
            path.write_bytes(artifact_bytes(pin['artifact_id'], pin['zip_sha256'], 32 * 1024**2))
            archives[key] = path
        stage(Path(os.environ['RUNNER_TEMP']) / 'dino-size-holdout-inputs', archives)


def identity(name, controller_sha, image):
    ep = frozen()['endpoints'][name]
    size = name.split('-')[1]
    return dict(endpoint=name, selected_sha256=ep['selected_sha256'],
                backbone_sha256=BACKBONES[size].weights_sha256, freeze_sha256=sha256_file(FREEZE),
                manifest_sha256=frozen()['manifest_sha256'], controller_sha=controller_sha, image=image,
                gpu=GPU, precision='bf16_autocast_fp32_parameters', batch_size=8)


def evaluate_one(name, dataset, output):
    import torch
    from transformers import set_seed
    from wafervlm.dinov3 import load_backbone, make_classifier, predict, recipe, restore_weights
    from wafervlm.experiment import seal_output
    meta = identity(name, os.environ['DINO_CONTROLLER_SHA'], os.environ['DINO_IMAGE'])
    if torch.cuda.get_device_name() != GPU or not torch.cuda.is_bf16_supported():
        raise ValueError('The paired size evaluation requires BF16 on an RTX 4090')
    path = INPUTS / (name + '.safetensors')
    if sha256_file(path) != meta['selected_sha256']:
        raise ValueError('Selected tensors differ from freeze')
    seed, size, mode = name.split('-')
    set_seed(int(seed[4:]))
    model = make_classifier(load_backbone('cuda', local_files_only=True, backbone_size=size), mode, recipe(size)['rank'])
    restore_weights(model, path)
    reference = reference_for('holdout')
    remaining = float(os.environ['DINO_DEADLINE']) - time.time() - 90
    torch.cuda.reset_peak_memory_stats()
    rows, score = predict(model, dataset, reference, 'cuda', batch_size=8, deadline=time.monotonic() + remaining)
    score['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    verify_predictions(rows, reference)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'predictions.jsonl', rows)
    write_json(output / 'metrics.json', score)
    write_json(output / 'run.json', dict(meta, pid=os.getpid()))
    seal_output(output)


def verify(root, launch):
    cfg = frozen()
    if (launch['phase'] != 'size-holdout' or launch['gpu'] != GPU
            or launch['input_artifact']['freeze_sha256'] != sha256_file(FREEZE)):
        raise ValueError('Unexpected size holdout launch')
    hardware = json.loads((root / 'hardware.json').read_text())
    if hardware['gpu'] != GPU or hardware['bf16_matmul_passed'] is not True:
        raise ValueError('Missing real RTX 4090 BF16 smoke')
    out = root / 'holdout'
    if {p.name for p in out.iterdir()} != set(cfg['endpoints']):
        raise ValueError('Missing or unexpected holdout export')
    ref = reference_for('holdout')
    scores, predictions, digests, pids = {}, {}, {}, set()
    for name in cfg['endpoints']:
        folder = out / name
        hashes = verify_tree(folder)
        meta = json.loads((folder / 'run.json').read_text())
        pid = meta.pop('pid')
        if (type(pid) != int or pid <= 0 or pid in pids
                or meta != identity(name, launch['controller_sha'], launch['image'])):
            raise ValueError('Holdout endpoint or process mismatch: ' + name)
        pids.add(pid)
        rows = read_jsonl(folder / 'predictions.jsonl')
        scores[name] = verify_predictions(rows, ref)
        recorded = json.loads((folder / 'metrics.json').read_text())
        if 'peak_allocated_bytes' in recorded:
            peak = recorded['peak_allocated_bytes']
            if type(peak) != int or peak <= 0:
                raise ValueError('Invalid inference peak allocation')
        if any(recorded[k] != v for k, v in scores[name].items()) or recorded['batch_size'] != 8:
            raise ValueError('Holdout scores differ from predictions')
        predictions[name], digests[name] = rows, hashes['predictions.jsonl']
    comparisons = {}
    for seed in (17, 42, 123):
        comparisons[str(seed)] = {}
        for mode in ('lora', 'linear'):
            small, base = (f'seed{seed}-{size}-{mode}' for size in ('small', 'base'))
            first, second = predictions[small], predictions[base]
            comparisons[str(seed)][mode] = dict(
                delta={k: scores[base][k] - scores[small][k] for k in ('macro_f1', 'accuracy')},
                small_only=sum(a['prediction'] == r['label'] != b['prediction'] for r, a, b in zip(ref, first, second, strict=True)),
                base_only=sum(b['prediction'] == r['label'] != a['prediction'] for r, a, b in zip(ref, first, second, strict=True)),
                paired_lot_percentile_95=bootstrap(ref, first, second))
    aggregate = {name: {metric: scores[name][metric] for metric in ('accuracy', 'macro_f1', 'n')}
                 for name in scores}
    return dict(status='accepted', phase='size-holdout', holdout_predictions=len(ref) * len(scores),
                maps=len(ref), lot_groups=len({r['lot_group'] for r in ref}), freeze_sha256=sha256_file(FREEZE),
                primary=cfg['primary'], secondary=cfg['secondary'], models=aggregate, comparisons=comparisons,
                prediction_file_sha256=digests)


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'stage' and not args:
        stage_original_archives()
    elif command == 'one' and len(args) == 3:
        evaluate_one(args[0], Path(args[1]), Path(args[2]))
    else:
        raise SystemExit('Expected stage or one NAME DATASET OUTPUT')
