"""Local diagnostics for accepted Small/Base holdout prediction files."""
import argparse
import json
from pathlib import Path
import tempfile

from runpod.confirmation_verify import unpack
from runpod.dinov3_size_holdout import REPLICATION, frozen, verify
from wafervlm.core import read_jsonl, sha256_file


def replay(archive, launch, acceptance):
    if sha256_file(archive) != acceptance['archive_sha256']:
        raise ValueError('Archive differs from the acceptance receipt')
    with tempfile.TemporaryDirectory() as tmp:
        root = unpack(archive, Path(tmp) / 'export')
        checked = dict(verify(root, launch), archive_sha256=acceptance['archive_sha256'])
        if checked != acceptance:
            raise ValueError('CPU replay differs from the acceptance receipt')

        models, loc = {}, {}
        for name in frozen()['endpoints']:
            folder = root / 'holdout' / name
            score = json.loads((folder / 'metrics.json').read_text())
            rows = read_jsonl(folder / 'predictions.jsonl')
            if launch['phase'] == REPLICATION:
                score['per_class']['near-full']['recall'] = None
            models[name] = dict(
                confusion_matrix=score['confusion_matrix'], per_class=score['per_class'],
                batch_end_to_end_seconds=sum(r['seconds'] for r in rows),
                batch_forward_seconds=sum(r['forward_seconds'] for r in rows),
                peak_allocated_bytes=score.get('peak_allocated_bytes'))
            loc[name] = {r['id']: r['prediction'] for r in rows if r['label'] == 'loc'}

        pairs = {}
        for seed in (17, 42, 123):
            for mode in ('lora', 'linear'):
                small = loc[f'seed{seed}-small-{mode}']
                base = loc[f'seed{seed}-base-{mode}']
                pairs[f'seed{seed}-{mode}'] = {
                    'rescued_by_base': [i for i in small if small[i] != 'loc' and base[i] == 'loc'],
                    'regressed_on_base': [i for i in small if small[i] == 'loc' and base[i] != 'loc'],
                    'both_wrong': [i for i in small if small[i] != 'loc' and base[i] != 'loc'],
                    'both_correct': [i for i in small if small[i] == base[i] == 'loc']}
        return dict(archive_sha256=checked['archive_sha256'], maps=checked['maps'],
                    holdout_predictions=checked['holdout_predictions'], models=models, loc=pairs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'launch_spec', 'acceptance', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    report = replay(args.archive, json.loads(args.launch_spec.read_text()), json.loads(args.acceptance.read_text()))
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
