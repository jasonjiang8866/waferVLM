"""Keep the exact training and validation ZIPs used by the offline receipt job."""
import argparse
import hashlib
import io
import json
import os
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from runpod import vlm_ledger as ledger
from runpod import vlm_holdout_capacity, vlm_repeat_capacity, vlm_repeat_finish_capacity, vlm_repeat_resume
from runpod import vlm_repeat_startup_recovery
from runpod.provider import request

NAME = "qwen-cpu-archives-v1"
MAX_BUNDLE = 1_300_000_000


def archive_pins():
    """Only the historical ZIPs read by the CPU receipt job, by original ID."""
    pins = {}
    runs = [*ledger.COMPLETED, *ledger.REPEAT_ATTEMPTS, vlm_repeat_resume.PIN,
            vlm_repeat_resume.finish_pin(), vlm_repeat_capacity.PIN,
            vlm_repeat_finish_capacity.PIN, vlm_repeat_startup_recovery.PIN]
    for run in runs:
        limit = 410_000_000 if run["seed"] in (42, 123) else vlm_repeat_resume.MAX_ZIP
        pins[run["result_artifact_id"]] = (run["result_sha256"], limit)
        pins[run["independent_cleanup_artifact_id"]] = (run["independent_cleanup_sha256"], 64_000)
        if run["seed"] == "repeat":
            pins[run["marker_artifact_id"]] = (run["marker_sha256"], 64_000)
    completed = json.loads((ledger.ROOT / "docs/evidence/vlm-repeat-complete.json").read_text())
    for kind, limit in (("result", 125_000_000), ("independent_cleanup", 64_000)):
        item = completed["artifacts"][kind]
        pins[item["id"]] = (item["sha256"], limit)
    # Two infrastructure receipts for a rejected placement. No worker was created.
    for key, digest in (vlm_holdout_capacity.RESULT, vlm_holdout_capacity.CLEANUP):
        pins[key] = (digest, 64_000)
    return pins


def restore(source, directory, pins):
    """Treat the Actions wrapper as transport. Each original ZIP has an independent pin."""
    expected = {f"{key}.zip": value for key, value in pins.items()}
    with zipfile.ZipFile(source) as bundle:
        if sorted(bundle.namelist()) != sorted(expected):
            raise ValueError("Missing, duplicate or unexpected archive member")
        for name, (digest, limit) in expected.items():
            if bundle.getinfo(name).file_size > limit:
                raise ValueError(f"Oversized CI archive {name}")
            data = bundle.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"CI archive hash mismatch for {name}")
            (directory / name).write_bytes(data)


def stage(directory, mirror):
    if directory.exists():
        raise ValueError("Expected a fresh receipt directory")
    pins = archive_pins()
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / "archives"
        staged.mkdir()
        if isinstance(mirror, Path):
            if mirror.stat().st_size > MAX_BUNDLE:
                raise ValueError("Oversized local bundle")
            restore(mirror, staged, pins)
        elif mirror is None:
            for key, (digest, limit) in pins.items():
                data = ledger.artifact_bytes(key, digest, limit)
                (staged / f"{key}.zip").write_bytes(data)
        else:
            digest = mirror["digest"].removeprefix("sha256:")
            data = ledger.artifact_bytes(mirror["id"], digest, MAX_BUNDLE)
            restore(io.BytesIO(data), staged, pins)
        staged.rename(directory)


def select_mirror(artifacts, now):
    available = [r for r in artifacts if r["name"] == NAME and not r["expired"]]
    mirror = max(available, key=lambda r: r["expires_at"], default=None)
    renew = mirror is None or datetime.fromisoformat(mirror["expires_at"]) <= now + timedelta(days=14)
    return mirror, renew


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Verify and restore a saved Actions ZIP offline")
    args = parser.parse_args()
    directory = Path(os.environ["WAFER_VLM_CI_ARCHIVES"])
    if args.bundle is not None:
        stage(directory, args.bundle)
        return
    listing = request(f"{ledger.BASE}/actions/artifacts?name={NAME}&per_page=100",
                      token=os.environ["GH_TOKEN"])
    mirror, renew = select_mirror(listing["artifacts"], datetime.now(timezone.utc))
    stage(directory, mirror)
    print("Verified original archives from", mirror["id"] if mirror else "the initial Actions runs")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        print(f"renew={str(renew).lower()}", file=stream)


if __name__ == "__main__":
    main()
