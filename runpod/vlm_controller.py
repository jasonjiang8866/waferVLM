"""One independent VLM seed lifecycle; shares the existing $30 / 1100-minute ledger.

Transport and ownership cleanup follow controller.py. Kept separately so DINOv3
and the historical continuation workflow cannot silently change this workload.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import math
import os
import re
import secrets
import shlex
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from runpod.vlm_repeat_resume import enabled as resuming, PIN as RESUME_PIN, GPU as RESUME_GPU, RESUME_WORK_SECONDS, RESUME_EXPIRES
from runpod.vlm_repeat_resume import finishing, active_pin, FINISH_RECEIPT, FINISH_PIN_FILE
from runpod.vlm_repeat_capacity import enabled as resume_retry, PIN as CAPACITY_PIN
from runpod.vlm_repeat_finish_capacity import PIN as FINISH_CAPACITY_PIN
from runpod.vlm_repeat_startup_recovery import enabled as startup_retry, PIN as STARTUP_PIN, WORK_SECONDS as STARTUP_RETRY_WORK_SECONDS

from runpod import q2_pilot, q2_candidate
from runpod.provider import (
    MIG,
    REPOSITORY,
    NoRedirect,
    RemoteHTTPError,
    Runpod,
    budget,
    finite,
    request,
)

SOURCE = "11d2e5f088b350dd9391864dbe2869417fff5af7"
IMAGE = "ghcr.io/jasonjiang8866/wafervlm@sha256:a6d31b4f12c2c3ee64c59d08b1e67c89e9bbf9b46cbdb4179417f1d1efa3fa79"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runpod-results"
# Original GPU/rate authorization retained; user added $10 / 600 minutes on 2026-11-09.
GPU_CAPS = {
    MIG: 0.69,
    "NVIDIA GeForce RTX 4090": 0.89,
    "NVIDIA GeForce RTX 3090": 0.50,
    "NVIDIA GeForce RTX 5090": 1.19,
}
# User expanded the final-two GPU/region scope on 2026-11-17. These
# operational ceilings fit the existing campaign; they are not new budgets.
PRO = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
WORKSTATION = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
MAX_Q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
MIG48 = "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb"
FINISH_CAPS = {**GPU_CAPS, "NVIDIA GeForce RTX 5090": 1.39,
               PRO: 2.69, WORKSTATION: 2.69, MAX_Q: 2.69, MIG48: 1.39}
FINISH_GPUS = ("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090",
               "NVIDIA GeForce RTX 3090", PRO, WORKSTATION, MAX_Q, MIG48, MIG)
MIN_CUDA_BY_GPU = {name: "12.8" for name in FINISH_CAPS}
GPUS = ("NVIDIA GeForce RTX 4090", MIG, "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 5090")
OWNER = "WAFER_MANAGED_BY"
AUTHORIZATION = "wafer-20261107-usd20"
AUTHORIZATION_EXPIRES = 1794873600  # 2026-11-17 UTC; bounded continuation window
DISK_GB = 60
DISK_HOURLY = DISK_GB * 0.10 / (28 * 24)
CLEANUP_SECONDS = 600
MAX_WORK_SECONDS = 185 * 60  # per attempt; below the Actions job limit
APPROVED_TOTAL_SECONDS = 1100 * 60
PRIOR_RUNTIME_RESERVE_SECONDS = 491.911 * 60  # seven reconciled attempts, rounded UP
MAX_RATE = max(GPU_CAPS.values())
MAX_ARCHIVE = 2 * 1024**3
MARKER = "runpod-authorization-" + AUTHORIZATION
PRIOR_SPEND_RESERVE = 5.903039  # cumulative conservative estimate, rounded UP
APPROVED_USD = 30.0


from runpod.vlm_holdout_inputs import enabled as holdout


def training_seed():
    value = os.environ.get("WAFER_VLM_SEED", "42")
    if value not in {"42", "123"}:
        raise RuntimeError("Unsupported VLM training seed")
    return int(value)


def evaluation():
    if q2_pilot.enabled():
        return False
    phase = os.environ.get('WAFER_VLM_PHASE', 'training')
    if phase not in {'training', 'repeat', 'holdout'}:
        raise RuntimeError('Unsupported VLM phase')
    return phase in ('repeat', 'holdout')


def ledger_seed():
    if holdout():
        return "holdout"
    return 'repeat' if evaluation() else training_seed()


def pod_label():
    if q2_pilot.enabled():
        return "q2pilot"
    if holdout():
        return "vlmholdout"
    return 'vlmrepeats' if evaluation() else f'vlm{training_seed()}'


def experiment():
    if q2_pilot.enabled():
        return "q2-pair-pilot"
    if holdout():
        return "vlm-holdout"
    return 'vlm-repeats' if evaluation() else "vlm-seed" + str(training_seed())


def validation_detail(progress):
    """Render bounded counters only; worker text and model responses stay private."""
    active = progress.get('active_pass')
    if not isinstance(active, dict):
        return None
    seed, step, repeat, count = [active.get(k) for k in ('seed', 'step', 'repeat', 'completed_samples')]
    stage = active.get('stage')
    if (any(type(v) is not int for v in (seed, step, repeat, count))
            or seed not in (17, 42, 123) or step not in (200, 250) or repeat not in (1, 2, 3)
            or not 0 <= count <= 160 or active.get('total_samples') != 160
            or stage not in ('preparing_or_loading', 'inference')):
        return None
    return f'Validation active seed={seed} step={step} repeat={repeat}: {count}/160 samples ({stage})'


def save(name, value):
    OUT.mkdir(exist_ok=True)
    temporary = OUT / (name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(OUT / name)


def identity():
    ledger_seed()
    if os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise RuntimeError("Unexpected repository")
    run = os.environ.get("GITHUB_RUN_ID", "")
    if not run.isdigit():
        raise RuntimeError("Invalid Actions run ID")
    return run


def gpu_price_caps():
    """Broader GPU authorization applies only to this final-two slice."""
    if q2_pilot.enabled():
        return dict(FINISH_CAPS)
    caps = dict(GPU_CAPS)
    if evaluation() and resuming() and resume_retry() and finishing():
        caps = dict(FINISH_CAPS)
    return caps


def quote(rate, ledger=None):
    if q2_pilot.enabled():
        if q2_pilot.protected():
            return q2_candidate.prices(rate, DISK_HOURLY, ledger)
        return q2_pilot.prices(rate, DISK_HOURLY, ledger)
    if startup_retry() and not (evaluation() and resuming() and resume_retry() and finishing()):
        raise ValueError('Startup recovery is only valid for the final-two continuation')
    if not finite(rate, 0.001) or rate > max(gpu_price_caps().values()):
        raise ValueError("GPU quote exceeds authorized maximum")
    prior_usd = PRIOR_SPEND_RESERVE if ledger is None else ledger['usd']
    prior_seconds = PRIOR_RUNTIME_RESERVE_SECONDS if ledger is None else ledger['seconds']
    if (not finite(prior_usd) or not finite(prior_seconds)
            or prior_usd < PRIOR_SPEND_RESERVE or prior_seconds < PRIOR_RUNTIME_RESERVE_SECONDS):
        raise ValueError("Incomplete cumulative VLM ledger")
    hourly = rate + DISK_HOURLY
    spent = 0 if ledger is None else ledger.get('repeat_seconds', 0)
    if evaluation() and resuming():
        if ledger is None or ledger.get('resume_source_run_id') != active_pin()['run_id']:
            raise ValueError('Verified partial receipt is required before continuation')
        maximum = RESUME_WORK_SECONDS
        if finishing():
            if not resume_retry() or ledger.get('resume_capacity_run_id') != CAPACITY_PIN['run_id']:
                raise ValueError('Finish requires the complete reconciled attempt chain')
            finish_elapsed = ledger.get('finish_capacity_seconds')
            if (ledger.get('finish_capacity_run_id') != FINISH_CAPACITY_PIN['run_id']
                    or not finite(finish_elapsed, .001)):
                raise ValueError('Final capacity rejection must be reconciled before retry')
            maximum = 40 * 60 - math.ceil(finish_elapsed)
            if startup_retry():
                if (ledger.get('startup_failure_run_id') != STARTUP_PIN['run_id']
                        or not finite(ledger.get('startup_failure_seconds'), .001)):
                    raise ValueError('Allocated startup failure must be reconciled before retry')
                maximum = STARTUP_RETRY_WORK_SECONDS
            if maximum < 1200:
                raise ValueError('Insufficient final continuation time')
        elif resume_retry():
            spent_retry = ledger.get('resume_retry_seconds')
            if (ledger.get('resume_capacity_run_id') != CAPACITY_PIN['run_id']
                    or not finite(spent_retry, .001)):
                raise ValueError('Capacity rejection must be reconciled before fallback')
            # Slower approved fallback GPUs need headroom for the same four passes.
            # Reallocate existing campaign time; keep the USD/runtime totals intact.
            maximum = 45 * 60 - math.ceil(spent_retry)
            if maximum < 1200:
                raise ValueError('Insufficient continuation allowance for four passes')
    elif evaluation() and (not finite(spent) or spent > 3540):
        raise ValueError('Repeat evaluation allowance exhausted')
    else:
        maximum = 3600 - math.ceil(spent) if evaluation() else MAX_WORK_SECONDS
    work = min(maximum, APPROVED_TOTAL_SECONDS - prior_seconds - CLEANUP_SECONDS, math.floor((APPROVED_USD - prior_usd - 2) / hourly * 3600) - CLEANUP_SECONDS)
    if work < maximum:
        raise ValueError("Insufficient budget or aggregate runtime")
    estimate = prior_usd + hourly * (work + CLEANUP_SECONDS) / 3600
    return {"gpu_hourly_usd": rate, "disk_hourly_usd": DISK_HOURLY,
            "work_seconds": work, "cleanup_seconds": CLEANUP_SECONDS,
            "planned_total_usd": estimate, "approved_usd": APPROVED_USD,
            "prior_spend_reserve_usd": prior_usd,
            "prior_runtime_reserve_seconds": prior_seconds,
            "approved_total_seconds": APPROVED_TOTAL_SECONDS,
            "planned_total_seconds": prior_seconds + work + CLEANUP_SECONDS,
            "unallocated_reserve_usd": APPROVED_USD - estimate,
            "transfer_usd": 0, "storage_gb": DISK_GB,
            "pricing_source": "https://docs.runpod.io/pods/pricing",
            "note": "Conservative estimate, not a provider hard cap. Cleanup failure can overrun."}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verify_image_manifest():
    # Public GHCR pull token is short-lived, anonymous, and never printed or persisted.
    with urllib.request.urlopen("https://ghcr.io/token?service=ghcr.io&scope=repository:jasonjiang8866/wafervlm:pull", timeout=30) as r:
        token = json.load(r)["token"]
    def fetch(kind, digest):
        if not re.fullmatch(r'sha256:[0-9a-f]{64}', digest):
            raise RuntimeError('Invalid image object digest')
        req = urllib.request.Request(f'https://ghcr.io/v2/jasonjiang8866/wafervlm/{kind}/{digest}',
            headers={'Authorization': 'Bearer ' + token,
                     'Accept': 'application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json'})
        # Only an anonymous scoped pull token is used here, never account credentials.
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read(8_000_001)
        if len(raw) > 8_000_000 or 'sha256:' + hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError('Image object digest mismatch')
        return json.loads(raw)
    manifest = fetch('manifests', IMAGE.split('@')[1])
    if 'manifests' in manifest:
        matches = [m for m in manifest['manifests']
                   if m.get('platform', {}).get('os') == 'linux'
                   and m['platform'].get('architecture') == 'amd64']
        if len(matches) != 1:
            raise RuntimeError('Expected exactly one linux/amd64 image')
        manifest = fetch('manifests', matches[0]['digest'])
    config = fetch('blobs', manifest['config']['digest'])
    if ('WAFERVLM_SOURCE_SHA=' + SOURCE not in config.get('config', {}).get('Env', [])
            or config.get('architecture') != 'amd64' or config.get('os') != 'linux'):
        raise RuntimeError('Image source/platform mismatch')
    return True


def provenance():
    head = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[a-f0-9]{40}", head):
        raise RuntimeError("Invalid source revision")
    # The pinned image runs this exact workload; controller additions may differ.
    changed = git(
        "diff",
        "--name-only",
        SOURCE,
        head,
        "--",
        "src", "scripts", "configs", "uv.lock", "pyproject.toml", "runpod/Dockerfile.confirmation",
        # This independent DINO proxy diagnostic is never imported/executed by
        # the VLM worker; merging it does not change the pinned VLM workload.
        ":(exclude)scripts/check_dinov3_proxy.py",
        # Separate data-collection entrypoints are not imported by the frozen
        # WM-811K evaluator. Keep all existing evaluation scripts checked.
        ":(exclude)scripts/collect_wafer_data.py",
        ":(exclude)scripts/audit_collection_images.py",
        ":(exclude)scripts/prepare_collection_samples.py",
    )
    if changed:
        raise RuntimeError("Current workload differs from pinned image; review image/source pin")
    config = json.loads((ROOT / "configs/extension.json").read_text())
    holdout = ROOT / "docs/evidence/final-holdout-v1"
    reservation = json.loads((holdout / "reservation.json").read_text())
    if (hashlib.sha256((holdout / "manifest.jsonl").read_bytes()).hexdigest()
            != config["reserved_holdout_manifest_sha256"]
            or reservation["manifest_sha256"] != config["reserved_holdout_manifest_sha256"]
            or reservation["evaluated"] is not False):
        raise RuntimeError("Unseen holdout reservation is missing or changed")
    return {
        "controller_sha": head,
        "image_source_sha": SOURCE,
        "image": IMAGE,
        "anonymous_manifest_verified": verify_image_manifest(),
        "suite": 'validation-repeats' if evaluation() else f"seed{training_seed()}-independent-confirmation",
        "config_sha256": hashlib.sha256(
            (ROOT / "configs/seed-confirmation.json").read_bytes()
        ).hexdigest(),
        "worker_sha256": hashlib.sha256((ROOT / "runpod/vlm_worker.py").read_bytes()).hexdigest(),
    }


def preflight(api):
    identity()
    if q2_pilot.enabled():
        config = q2_candidate.CONFIG if q2_pilot.protected() else ROOT / "docs/evidence/qwen-validation-area/training-pairs.json"
        evidence = dict(controller_sha=git("rev-parse","HEAD"), image=IMAGE,
                        anonymous_manifest_verified=verify_image_manifest(),
                        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                        ledger=q2_candidate.ledger() if q2_pilot.protected() else q2_pilot.recovery_ledger())
    else:
        evidence = provenance()
        from runpod.vlm_ledger import reconcile
        evidence["ledger"] = reconcile(identity(), require_current=False, output=OUT, seed=ledger_seed())
    attempts = evidence["ledger"]["attempts"]
    if evaluation():
        if not all(any(a.get('seed') == s and a.get('accepted') is True for a in attempts) for s in (42, 123)):
            raise RuntimeError('Both new seeds must be accepted before repeats')
        from runpod.vlm_repeat_inputs import preflight_inputs
        if holdout():
            from runpod.vlm_holdout import DIGEST
            evidence['inputs'] = {'manifest_sha256': DIGEST}
        else:
            evidence['inputs'] = preflight_inputs(OUT)
    elif training_seed() == 123 and not any(a.get("seed") == 42 and a.get("accepted") is True for a in attempts):
        raise RuntimeError("Seed 42 acceptance and cleanup must be pinned before seed 123")
    pods = api.listing("/pods", "pods")
    if any(p.get("env", {}).get(OWNER) == REPOSITORY for p in pods):
        raise RuntimeError("An owned Pod already exists; cleanup and inspect before launch")
    choices, catalog = [], []
    caps = gpu_price_caps()
    repeat_gpus = (MIG, 'NVIDIA GeForce RTX 3090') if resume_retry() else (RESUME_GPU,)
    if finishing():
        repeat_gpus = FINISH_GPUS
    priority = FINISH_GPUS if q2_pilot.enabled() else (repeat_gpus if evaluation() and resuming() else GPUS)
    for name in priority:
        minimum_cuda = MIN_CUDA_BY_GPU[name]
        entry = {"gpu": name, "min_cuda_version": minimum_cuda, "rate": None,
                 "approved_rate_cap": caps[name], "regions": []}
        try:
            data = api.call(
                "/catalog/gpus/"
                + urllib.parse.quote(name, safe="")
                + "?"
                + urllib.parse.urlencode(
                    {
                        "include": "AVAILABILITY",
                        "product": "POD",
                        "cloud": "SECURE",
                        "count": 1,
                        "minCudaVersion": minimum_cuda,
                    }
                )
            )
            rate = data.get("price", {}).get("secure")
            entry["rate"] = rate if finite(rate) else None
            regions = sorted(
                d["id"]
                for d in data.get("dataCenters", [])
                if d.get("availability") in {"LOW", "MEDIUM", "HIGH"}
                and re.fullmatch(r"[A-Za-z0-9-]+", d.get("id", ""))
            )
            if evaluation() and resuming() and finishing():
                rejected = evidence['ledger'].get('finish_rejected_placements')
                if (not isinstance(rejected, list) or not rejected
                        or any(not isinstance(p, dict) or set(p) != {'gpu', 'region', 'retry_after_epoch'}
                               or not isinstance(p['gpu'], str) or p['gpu'] not in caps
                               or not finite(p['retry_after_epoch'], .001) or not isinstance(p['region'], str)
                               or not re.fullmatch(r'[A-Za-z0-9-]+', p['region']) for p in rejected)):
                    raise ValueError('Verified rejected placements required')
                excluded = {p['region'] for p in rejected
                            if p['gpu'] == name and time.time() < p['retry_after_epoch']}
                entry.update(observed_regions=regions, excluded_regions=sorted(set(regions) & excluded))
                regions = [r for r in regions if r not in excluded]
                # Even after cooldown, prefer a different placement when one
                # exists. Pass every fresh eligible region to the scheduler.
                failed = {p['region'] for p in rejected if p['gpu'] == name}
                fresh = [r for r in regions if r not in failed]
                entry['previously_rejected_regions'] = sorted(set(regions) & failed)
                entry['placement_retry'] = bool(regions) and not fresh
                if fresh:
                    regions = fresh
            entry["regions"] = regions
            if not finite(rate, 0.001) or rate > caps[name]:
                raise ValueError("Per-model approved price exceeded")
            cost = quote(rate, evidence["ledger"])
            entry["status"] = "available" if regions else "no_capacity"
            if not regions and entry.get('excluded_regions'):
                entry['status'] = 'rejected_placement_excluded'
            if regions:
                choices.append((rate, name, regions, cost, entry.get('placement_retry', False)))
        except ValueError:
            entry["status"] = "quote_rejected"
        except RuntimeError as exc:
            entry["status"] = "catalog_request_failed"
            # Preserve only a fixed HTTP code, never provider text or credentials.
            match = re.search(r"Remote HTTP ([0-9]{3});", str(exc))
            if match:
                entry["http_status"] = int(match.group(1))
        catalog.append(entry)
    # Failed read-only preflight must leave evidence, too. No admission rule changes.
    evidence.update(
        status="catalog_checked" if choices else "blocked_no_approved_gpu",
        read_only=True,
        catalog=catalog,
        checked_epoch=time.time(),
    )
    save("preflight.json", evidence)
    if not choices:
        raise RuntimeError("No approved GPU with verified price/capacity")
    def placement_order(choice):
        rate, gpu, regions, _, previously_rejected = choice
        # Prefer a GPU with several eligible sites for a one-shot holdout deployment.
        breadth = -len(regions) if holdout() else 0
        return previously_rejected, breadth, priority.index(gpu), rate

    rate, name, regions, cost, _ = min(choices, key=placement_order)
    evidence.update(
        status="preflight_passed",
        read_only=True,
        catalog=catalog,
        gpu=name,
        min_cuda_version=MIN_CUDA_BY_GPU[name],
        regions=regions,
        cost=cost,
        budget=budget(api, reserve=5 if q2_pilot.enabled() else APPROVED_USD),
        checked_epoch=time.time(),
    )
    save("preflight.json", evidence)
    return evidence


def authorization_guard():
    run = identity()
    if (
        os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.environ.get("GITHUB_REF") != "refs/heads/main"
        or os.environ.get("GITHUB_RUN_ATTEMPT") != "1"
        or os.environ.get("CONFIRM_PAID") != "true"
        or os.environ.get("EXPECTED_SHA") != git("rev-parse", "HEAD")
        or (not q2_pilot.enabled() and time.time() >= (RESUME_EXPIRES if evaluation() and resuming() else AUTHORIZATION_EXPIRES))
    ):
        raise RuntimeError("Manual authorization/ref/SHA/attempt/expiry guard failed")
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        raise RuntimeError("Missing read-only Actions token")
    remote = request(f"https://api.github.com/repos/{REPOSITORY}/git/ref/heads/main", token=token)
    if remote.get("object", {}).get("sha") != os.environ["EXPECTED_SHA"]:
        raise RuntimeError("main moved; no paid launch")
    if q2_pilot.enabled():
        if q2_pilot.protected():
            q2_candidate.guard(run)
        else:
            q2_pilot.guard(run)
        return
    from runpod.vlm_ledger import reconcile
    reconcile(run, require_current=True, output=OUT, seed=ledger_seed())


def owned(pod, state):
    env = pod.get("env", {})
    return (
        pod.get("name") == state["name"]
        and env.get(OWNER) == REPOSITORY
        and env.get("WAFER_RUN_ID") == state["run_id"]
        and env.get("WAFER_AUTHORIZATION") == AUTHORIZATION
        and env.get("WAFER_EXPERIMENT") == experiment()
        and (not state.get("pod_id") or pod.get("id") == state["pod_id"])
    )


def cleanup(api):
    path = OUT / "provision.json"
    run = identity()
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {"name": AUTHORIZATION + '-' + pod_label() + '-' + run, "run_id": run, "pod_id": None}
    )
    # Invalidate any earlier success before querying inventory again.
    save("cleanup.json", {"status": "unknown", "name": state["name"]})
    absent_checks = 0
    # Reconcile by exact name even if POST returned an unknown outcome.
    for attempt in range(8):
        pods = api.listing("/pods", "pods")
        matches = [
            p
            for p in pods
            if p.get("name") == state["name"]
            or (state.get("pod_id") and p.get("id") == state["pod_id"])
        ]
        if not matches:
            absent_checks += 1
            # A create intent without an ID gets the full reconciliation window.
            # Absence proves current inventory state, not zero historical billing.
            required = 8 if "started_epoch" in state and not state.get("pod_id") else 3
            if absent_checks >= required:
                evidence = {
                    "status": "verified_absent",
                    "name": state["name"],
                    "checked_epoch": time.time(),
                    "consecutive_absent_checks": absent_checks,
                    "creation_confirmed": bool(state.get("pod_id")),
                }
                if "started_epoch" in state:
                    elapsed = max(0, time.time() - state["started_epoch"])
                    estimate = state["cost"].get("prior_spend_reserve_usd", 0) + elapsed / 3600 * (
                        state["cost"]["gpu_hourly_usd"] + DISK_HOURLY
                    )
                    evidence.update(
                        elapsed_billing_bound_s=elapsed,
                        estimated_total_usd=estimate,
                        within_budget=estimate <= APPROVED_USD,
                        estimated_total_seconds=state["cost"].get("prior_runtime_reserve_seconds", 0) + elapsed,
                        within_runtime=state["cost"].get("prior_runtime_reserve_seconds", 0) + elapsed <= APPROVED_TOTAL_SECONDS,
                        persistent_volumes_created=False,
                        cost_basis="conservative_intent_to_absence_estimate_not_invoice",
                    )
                else:
                    evidence["cost"] = "unverified_no_local_intent"
                if q2_pilot.enabled() and "started_epoch" in state:
                    evidence["within_budget"] &= estimate - q2_pilot.PRIOR_USD <= 5
                    q2_minutes = state["cost"].get("pilot_cap_minutes", 100)
                    evidence["within_runtime"] &= evidence["estimated_total_seconds"] <= (q2_pilot.PRIOR_MINUTES + q2_minutes) * 60
                    if q2_minutes == q2_candidate.MAX_Q2_MINUTES:
                        evidence["within_runtime"] &= elapsed <= q2_candidate.MAX_WORK + q2_candidate.CLEANUP
                save("cleanup.json", evidence)
                if evidence.get("within_budget") is False or evidence.get("within_runtime") is False:
                    raise RuntimeError("Estimated spend or runtime exceeded authorization")
                return
        else:
            absent_checks = 0
            if len(matches) != 1 or not owned(matches[0], state):
                raise RuntimeError("Cleanup ownership mismatch; refusing unrelated deletion")
            pod_id = matches[0].get("id", "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", pod_id):
                raise RuntimeError("Invalid Pod ID")
            if matches[0].get("mounts") not in ({}, []):
                raise RuntimeError("Cannot verify absence of persistent mounts")
            if "started_epoch" not in state:
                started = float(matches[0]["env"]["WAFER_STARTED"])
                if not finite(started, 1) or started > time.time():
                    raise RuntimeError("Invalid recovered start time")
                prior = {
                    'usd': float(matches[0]['env'].get('WAFER_PRIOR_USD', PRIOR_SPEND_RESERVE)),
                    'seconds': float(matches[0]['env'].get('WAFER_PRIOR_SECONDS', PRIOR_RUNTIME_RESERVE_SECONDS)),
                }
                if (evaluation() or training_seed() == 123) and not {'WAFER_PRIOR_USD', 'WAFER_PRIOR_SECONDS'} <= matches[0]['env'].keys():
                    raise RuntimeError("Missing cumulative cost recovery metadata")
                rate = float(matches[0]['env']['WAFER_RATE'])
                if (not finite(rate, .001) or not finite(prior['usd'])
                        or not finite(prior['seconds']) or prior['usd'] < PRIOR_SPEND_RESERVE
                        or prior['seconds'] < PRIOR_RUNTIME_RESERVE_SECONDS):
                    raise RuntimeError('Invalid recovered cost metadata')
                # Cleanup is not a new admission. New price ceilings, exhausted
                # budgets or missing launch receipts must not prevent deletion.
                state.update(
                    started_epoch=started,
                    cost=dict(gpu_hourly_usd=rate, disk_hourly_usd=DISK_HOURLY,
                              prior_spend_reserve_usd=prior['usd'],
                              prior_runtime_reserve_seconds=prior['seconds']),
                )
            if q2_pilot.enabled() and matches[0]["env"].get("WAFER_Q2_ARM") == "protected":
                state["cost"]["pilot_cap_minutes"] = q2_candidate.MAX_Q2_MINUTES
            state["pod_id"] = pod_id
            save("provision.json", state)
            try:
                api.call("/pods/" + pod_id, "DELETE")
            except RuntimeError:
                pass  # DELETE outcome is reconciled by next inventory, never claimed successful.
        if attempt < 7:
            time.sleep(10)
    save("cleanup.json", {"status": "unknown", "name": state["name"]})
    raise RuntimeError("Owned Pod removal not verified; inspect immediately")


def download(url, token, expected, inline=None):
    size, digest = expected.get("size"), expected.get("sha256")
    if (
        type(size) is not int
        or not 0 < size <= MAX_ARCHIVE
        or not re.fullmatch(r"[a-f0-9]{64}", digest or "")
    ):
        raise RuntimeError("Invalid result archive metadata")
    # Use the same explicit client headers as the successful /result requests.
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "User-Agent": "wafervlm-actions/0.1",
        },
    )
    if inline is not None:
        if not isinstance(inline, str) or len(inline) > 180000 or size > 128 * 1024:
            raise RuntimeError("Oversized inline diagnostic archive")
        response = io.BytesIO(base64.b64decode(inline, validate=True))
    else:
        response = urllib.request.build_opener(NoRedirect).open(req, timeout=30)
    path = OUT / "experiment.tar.gz"
    hasher, count = hashlib.sha256(), 0
    with response, path.open("wb") as f:
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > size:
                raise RuntimeError("Oversized result archive")
            hasher.update(block)
            f.write(block)
    if count != size or hasher.hexdigest() != digest:
        raise RuntimeError("Archive size/checksum mismatch")


class Deadline(BaseException):
    pass


def interrupt(signum, frame):
    raise Deadline("Work deadline or cancellation; begin cleanup")


def worker_code():
    if q2_pilot.enabled():
        return q2_pilot.bootstrap(git("rev-parse","HEAD"))
    if not evaluation():
        worker = base64.b64encode((ROOT / 'runpod/vlm_worker.py').read_bytes()).decode()
        return "import base64;exec(compile(base64.b64decode(" + repr(worker) + "),'paid_worker.py','exec'))"
    # Inject reviewed orchestration only. src/scripts/configs and locked packages
    # remain byte-identical to the existing image, checked by provenance().
    names = ['runpod/vlm_worker.py', 'runpod/vlm_repeat_worker.py', 'runpod/vlm_repeat_inputs.py',
             'runpod/vlm_repeat_resume.py', 'docs/evidence/vlm-repeat-resume.json',
             'runpod/confirmation_verify.py', 'runpod/confirmation_contract.py', 'runpod/provider.py',
             'runpod/vlm-completed.json', 'docs/evidence/vlm-six-endpoints.json']
    if holdout():
        names += ['runpod/vlm_holdout.py', 'runpod/vlm_holdout_inputs.py',
                  'docs/evidence/final-holdout-v1/manifest.jsonl', 'docs/evidence/vlm-repeat-complete.json']
    if finishing():
        names += [str(p.relative_to(ROOT)) for p in (FINISH_RECEIPT, FINISH_PIN_FILE)]
    bundle = base64.b64encode(gzip.compress(json.dumps({n: (ROOT / n).read_text() for n in names}).encode(), mtime=0)).decode()
    return ("import base64,gzip,json,pathlib,runpy,os;os.chdir('/app');"
            "payload=json.loads(gzip.decompress(base64.b64decode(" + repr(bundle) + ")));"
            "[(pathlib.Path(n).parent.mkdir(parents=True,exist_ok=True),pathlib.Path(n).write_text(v)) for n,v in payload.items()];"
            "runpy.run_module('runpod.vlm_repeat_worker',run_name='__main__')")


def deliver_input_url(url, token, desired):
    from runpod.vlm_repeat_inputs import transfer_inputs, signed_input_url
    if (not isinstance(desired, dict) or set(desired) != {'key', 'nonce'}
            or desired['key'] not in transfer_inputs()
            or not re.fullmatch('[0-9a-f]{32}', desired['nonce'])):
        raise ValueError('Invalid input URL request')
    scoped = signed_input_url(desired['key'])
    print('::add-mask::' + scoped, flush=True)
    reply = request(url + '/input-url', token=token, method='POST',
                    body={**desired, 'url': scoped})
    if reply != {'status': 'accepted'}:
        raise RuntimeError('Input URL delivery not acknowledged')


def launch(api):
    authorization_guard()
    evidence = preflight(api)
    from runpod.confirmation_contract import launch_plan
    spec = {"source_sha": SOURCE, "controller_sha": evidence["controller_sha"],
            "image": IMAGE, "gpu": evidence["gpu"],
            "gpu_hourly_usd": evidence["cost"]["gpu_hourly_usd"], "ledger": evidence["ledger"]}
    if q2_pilot.enabled():
        spec.update(phase=q2_pilot.profile(), config_sha256=evidence["config_sha256"])
    elif evaluation():
        spec.update(phase='validation-repeats', config_sha256=evidence['config_sha256'],
                    input_manifest_sha256=evidence['inputs']['manifest_sha256'])
        if holdout():
            spec['phase'] = 'final-holdout'
        elif resuming():
            spec['resume_source_run_id'] = active_pin()['run_id']
    else:
        spec['seed'] = training_seed()
        launch_plan(spec)
    save("launch-spec.json", spec)
    run = identity()
    token = secrets.token_urlsafe(32)
    print("::add-mask::" + token, flush=True)
    started = time.time()
    deadline = started + evidence["cost"]["work_seconds"]
    state = {
        "name": AUTHORIZATION + '-' + pod_label() + '-' + run,
        "run_id": run,
        "started_epoch": started,
        "deadline_epoch": deadline,
        "cost": evidence["cost"],
        "pod_id": None,
    }
    save("provision.json", state)  # durable intent BEFORE the only create request
    code = worker_code()
    payload = {
        "name": state["name"],
        "image": IMAGE,
        "cloud": "SECURE",
        "disk": DISK_GB,
        "gpu": {
            "id": evidence["gpu"],
            "count": 1,
            "minRamPerGpu": 32,
            "minVcpuCountPerGpu": 4,
            "minCudaVersion": MIN_CUDA_BY_GPU[evidence["gpu"]],
        },
        "dataCenterIds": evidence["regions"],
        "startSsh": False,
        "ports": ["8888/http"],
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": ["exec /app/.venv/bin/python -u -c " + shlex.quote(code)],
        "env": {
            OWNER: REPOSITORY,
            "WAFER_RUN_ID": run,
            "WAFER_AUTHORIZATION": AUTHORIZATION,
            "WAFER_EXPERIMENT": experiment(),
            "WAFER_SEED": "17" if q2_pilot.enabled() else str(training_seed()),
            "WAFER_RESULT_TOKEN": token,
            "WAFER_DEADLINE": str(deadline - 90),
            "WAFER_SOURCE_SHA": SOURCE,
            "WAFER_CONFIG_SHA": evidence["config_sha256"],
            "WAFER_CONTROLLER_SHA": evidence["controller_sha"],
            "WAFER_STARTED": str(started),
            "WAFER_RATE": str(evidence["cost"]["gpu_hourly_usd"]),
            "WAFER_PRIOR_USD": str(evidence["cost"]["prior_spend_reserve_usd"]),
            "WAFER_PRIOR_SECONDS": str(evidence["cost"]["prior_runtime_reserve_seconds"]),
            "WAFERVLM_IMAGE_DIGEST": IMAGE.split("@")[1],
            "WAFER_DATASET_SHA": json.loads((ROOT / "docs/evidence/wm811k-lot17.json").read_text())["dataset_sha256"],
        },
    }
    if q2_pilot.enabled() and q2_pilot.protected():
        payload["env"]["WAFER_Q2_ARM"] = "protected"
    if q2_pilot.enabled() and len(json.dumps(payload).encode()) > 60 * 1024:
        raise RuntimeError("Q2 Pod payload exceeds the tested transport bound")
    if evaluation():
        payload['env'].pop('WAFER_SEED')
        if holdout():
            payload['env']['WAFER_VLM_PHASE'] = 'holdout'
        elif resuming():
            payload['env']['WAFER_VLM_RESUME'] = '1'
            if finishing():
                payload['env']['WAFER_VLM_FINISH'] = '1'
            if resume_retry():
                payload['env']['WAFER_RESUME_RETRY_SECONDS'] = str(evidence['ledger']['resume_retry_seconds'])
        payload['env']['WAFER_INPUT_MANIFEST_SHA'] = spec['input_manifest_sha256']
    handlers = {
        s: signal.signal(s, interrupt) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)
    }
    signal.alarm(evidence["cost"]["work_seconds"])
    try:
        try:
            pod = api.call("/pods", "POST", payload)  # never retry a create
        except RuntimeError as exc:
            error = {"status": "create_not_confirmed", "checked_epoch": time.time()}
            if isinstance(exc, RemoteHTTPError):
                error.update(http_status=exc.status, categories=exc.categories)
            else:
                error["categories"] = ["transport_or_response_error"]
            # Never serialize the request body, environment, tokens or raw error text.
            save("create-error.json", error)
            raise
        pod_id = pod.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pod_id):
            raise RuntimeError("Create returned no valid Pod ID; reconcile by name")
        state["pod_id"] = pod_id
        save("provision.json", state)
        detail = api.call("/pods/" + pod_id)
        if (
            not owned(detail, state)
            or detail.get("gpu", {}).get("id") != evidence["gpu"]
            or detail.get("dataCenterId") not in evidence["regions"]
            or not finite(detail.get("cost"), 0.001)
            or detail["cost"] > evidence["cost"]["gpu_hourly_usd"] + DISK_HOURLY
        ):
            raise RuntimeError("Allocated Pod identity, GPU, placement or rate mismatch")
        save(
            "allocation.json",
            {
                "id": pod_id,
                "gpu": evidence["gpu"],
                "data_center": detail["dataCenterId"],
                "observed_hourly_usd": detail["cost"],
            },
        )
        url = "https://" + pod_id + "-8888.proxy.runpod.net"
        last_phase = None
        last_progress = None
        last_detail = None
        last_cpu_report = 0
        next_inventory = time.time() + 60
        worker_seen = False
        current = detail
        startup_snapshot_taken = False
        last_proxy_error = None
        deliveries = {}
        while time.time() < deadline - 35:
            if time.time() >= next_inventory:
                current = api.call("/pods/" + pod_id)
                if not owned(current, state) or current.get("status") in {"ERROR", "EXITED", "TERMINATED"}:
                    raise RuntimeError("Pod stopped or identity changed before result retrieval")
                print("Pod status: " + str(current.get("status")), flush=True)
                if not worker_seen and not startup_snapshot_taken and time.time() - started >= 300:
                    from runpod.startup_diagnostics import capture
                    save("startup-diagnostics.json", capture(pod_id, current, last_proxy_error))
                    print('Startup diagnostics: ' + (OUT/'startup-diagnostics.json').read_text(), flush=True)
                    startup_snapshot_taken = True
                next_inventory = time.time() + 60
            if not worker_seen and time.time() - started > 1200:
                from runpod.startup_diagnostics import capture
                save("startup-timeout-diagnostics.json", capture(pod_id, current, last_proxy_error))
                print('Startup timeout diagnostics: ' + (OUT/'startup-timeout-diagnostics.json').read_text(), flush=True)
                raise RuntimeError("Worker startup exceeded 20 minutes")
            try:
                result = request(url + "/result", token=token)
            except RuntimeError as exc:
                last_proxy_error = ({"kind": "http", "status": exc.status}
                                    if isinstance(exc, RemoteHTTPError)
                                    else {"kind": "transport_or_response"})
                time.sleep(10)
                continue
            worker_seen = True
            desired = result.get('input_request')
            if evaluation() and desired is not None:
                key = json.dumps(desired, sort_keys=True)
                attempts = deliveries.get(key, 0)
                if attempts != 'accepted':
                    if attempts >= 3:
                        raise RuntimeError('Input URL delivery failed three times')
                    try:
                        deliver_input_url(url, token, desired)
                        deliveries[key] = 'accepted'
                    except RuntimeError:
                        deliveries[key] = attempts + 1
            phase = result.get("phase")
            if phase != last_phase and phase in {"starting", "data", "training", "inputs", "validation", "holdout"}:
                print("Worker phase: " + phase, flush=True)
                last_phase = phase
            progress = result.get("progress", {})
            completed = progress.get('completed_passes')
            if (evaluation() and type(completed) is int and 0 <= completed <= 18
                    and progress.get('total_passes') == 18 and completed != last_progress):
                print(f'Validation passes {completed}/18', flush=True)
                last_progress = completed
            if evaluation():
                detail = validation_detail(progress)
                if detail is not None and detail != last_detail:
                    print(detail, flush=True)
                    last_detail = detail
                cpu = result.get('cpu')
                if isinstance(cpu, dict) and time.time() - last_cpu_report >= 60:
                    fields = {k: cpu[k] for k in ('logical_cpus', 'affinity_cpus', 'quota_cpus')
                              if type(cpu.get(k)) in (int, float) and finite(cpu[k], 0)}
                    counters = cpu.get('counters', {})
                    if isinstance(counters, dict):
                        fields.update({k: counters[k] for k in ('usage_usec', 'nr_periods', 'nr_throttled')
                                       if type(counters.get(k)) is int and counters[k] >= 0})
                    print('Visible CPU limits/counters: ' + json.dumps(fields, sort_keys=True), flush=True)
                    last_cpu_report = time.time()
            step, total = progress.get("optimizer_step"), progress.get("optimizer_steps")
            if (type(step) is int and type(total) is int and total in {100, 150, 200, 250}
                    and 0 <= step <= total and (step, total) != last_progress):
                print(f"Seed {training_seed()} optimizer step {step}/{total}", flush=True)
                last_progress = (step, total)
            if result.get("status") in {"accepted", "rejected", "partial"}:
                # Worker returns only explicit evidence fields, never its environment.
                save("result.json", result)
                if result.get("archive"):
                    download(
                        url + "/archive",
                        token,
                        result["archive"],
                        result.get("archive_inline_base64"),
                    )
                if result.get("status") != "accepted":
                    raise RuntimeError("GPU experiment did not pass all acceptance gates")
                if (
                    result.get("source_sha") != SOURCE
                    or result.get("config_sha256") != evidence["config_sha256"]
                    or result.get("controller_sha") != evidence["controller_sha"]
                    or result.get("profiles") != ([q2_pilot.profile()] if q2_pilot.enabled() else ["final-holdout"] if holdout() else ["validation-repeats"] if evaluation() else ["seed-confirmation"])
                    or (not q2_pilot.enabled() and not evaluation() and result.get("seed") != training_seed())
                    or not (OUT / "experiment.tar.gz").is_file()
                ):
                    raise RuntimeError("Result provenance/completeness mismatch")
                if q2_pilot.enabled():
                    verifier = q2_candidate.verify if q2_pilot.protected() else q2_pilot.verify
                    accepted = verifier(OUT / "experiment.tar.gz", spec)
                elif holdout():
                    import tempfile
                    from runpod.confirmation_verify import unpack
                    from runpod.vlm_holdout import analyze
                    with tempfile.TemporaryDirectory() as tmp:
                        results = unpack(OUT/'experiment.tar.gz', Path(tmp)/'unpacked')
                        accepted = analyze(results/'holdout', spec['gpu'], IMAGE.split('@')[1], spec['controller_sha'])
                elif evaluation():
                    from runpod.vlm_repeat_verify import verify_repeat_archive
                    accepted = verify_repeat_archive(OUT / 'experiment.tar.gz', spec)
                else:
                    from runpod.confirmation_verify import verify_training_archive
                    from runpod.vlm_ledger import dataset_metadata
                    accepted = verify_training_archive(OUT / "experiment.tar.gz", dataset_metadata(OUT), spec)
                save("acceptance.json", accepted)
                return
            time.sleep(10)
        raise RuntimeError("Deadline reached without complete artifacts")
    finally:
        signal.alarm(0)
        for s, handler in handlers.items():
            signal.signal(s, handler)
        cleanup(api)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run", "cleanup"))
    args = parser.parse_args()
    identity()
    api = Runpod()
    if args.mode == "preflight":
        preflight(api)
    elif args.mode == "cleanup":
        cleanup(api)
    else:
        launch(api)


if __name__ == "__main__":
    main()
