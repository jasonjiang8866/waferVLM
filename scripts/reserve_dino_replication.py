"""Reserve fresh lot groups for the frozen DINOv3 Small/Base comparison on CPU."""
import argparse
import json
from pathlib import Path

from scripts.reserve_holdout import select_holdout, source_records
from wafervlm.acquisition import PICKLE_SHA256
from wafervlm.core import LABELS, audit_dataset, read_jsonl, sha256_file, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / 'docs/evidence/final-holdout-v1/manifest.jsonl'
PRIOR_SHA = 'f08050ef4fcaca3b9c35ad29905a63957a375af7a024b69e0281968d06f4564f'
ENDPOINTS = ROOT / 'configs/dinov3-size-holdout.json'
ENDPOINT_SHA = 'a9b4f22f2a64142f682657d28c6a770bde268eb5aa691adb3973a835746dc34b'
SALT = 'dinov3-independent-lots-v1'
CAP = 50
IDENTITIES = ('id', 'source_row', 'lot', 'map_sha256', 'image_sha256')
SUPPORTED = tuple(k for k in LABELS if k != 'near-full')


def check_disjoint(selected, excluded):
    for key in IDENTITIES:
        if {r[key] for r in selected} & {r[key] for r in excluded}:
            raise ValueError(f'Overlap with reserved data: {key}')
    for key in ('id', 'source_row', 'map_sha256', 'image_sha256'):
        if len({r[key] for r in selected}) != len(selected):
            raise ValueError(f'Duplicate replication sample: {key}')


def reserve(source, dataset, output):
    expected = json.loads((ROOT / 'docs/evidence/wm811k-lot17.json').read_text())
    if sha256_file(dataset / 'dataset.json') != expected['dataset_sha256']:
        raise ValueError('Unexpected development dataset')
    if sha256_file(PRIOR) != PRIOR_SHA or sha256_file(ENDPOINTS) != ENDPOINT_SHA:
        raise ValueError('Prior reservation or endpoint freeze changed')

    splits = audit_dataset(dataset)
    development = [r for rows in splits.values() for r in rows]
    prior = read_jsonl(PRIOR)
    records, image_digest = source_records(source)
    selected, audit = select_holdout(records, development, image_digest, CAP, prior=prior, salt=SALT)
    for rows in (*splits.values(), prior):
        check_disjoint(selected, rows)
    if audit['eligible_unique_maps']['near-full'] or any(audit['class_counts'][k] != CAP for k in SUPPORTED):
        raise ValueError('Source availability differs from the seven-class replication protocol')

    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'manifest.jsonl', selected)
    write_json(output / 'reservation.json', dict(
        schema_version=1, salt=SALT, cap_per_supported_class=CAP, source_sha256=PICKLE_SHA256,
        development_sha256=expected['dataset_sha256'], development_manifest_sha256=expected['dataset']['manifest_sha256'],
        prior_manifest_sha256=PRIOR_SHA, excluded_prior_lot_groups=len({r['lot_group'] for r in prior}),
        endpoints_sha256=ENDPOINT_SHA, manifest_sha256=sha256_file(output / 'manifest.jsonl'),
        n=len(selected), lot_groups=len(audit['selected_lot_groups']), supported_labels=SUPPORTED,
        evaluated=False, **audit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'dataset', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    parser.add_argument('--trust-pickle', action='store_true')
    args = parser.parse_args()
    if not args.trust_pickle:
        parser.error('Trusted hash-pinned pickle requires explicit opt-in')
    reserve(args.source, args.dataset, args.output)
