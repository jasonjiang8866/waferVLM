"""Training, evaluation and provenance. No RunPod account access in the worker."""

import importlib.metadata
import hashlib
import json
import math
import os
import platform
import subprocess
import time
import uuid
from pathlib import Path

from .core import LABELS, PROMPT, audit_dataset, metrics, parse_label, sha256_file, write_json, write_jsonl
from .modeling import MODEL_ID, MODEL_REVISION, AnswerCollator, add_lora, encode, load_model


def provenance(dataset, revision, config):
    import torch

    def git(*args):
        try:
            p = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        except FileNotFoundError:
            # The slim worker image intentionally has no Git binary/checkout.
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    return {
        "model_id": MODEL_ID, "model_revision": revision, "config": config,
        "dataset_sha256": sha256_file(Path(dataset) / "dataset.json"),
        "source_sha": git("rev-parse", "HEAD") or os.environ.get("WAFERVLM_SOURCE_SHA"),
        "git_status": git("status", "--porcelain"),
        "image_digest": os.environ.get("WAFERVLM_IMAGE_DIGEST"),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "peft", "accelerate", "Pillow", "numpy", "pandas")},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda, "prompt": PROMPT, "labels": list(LABELS),
    }


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def seal_output(output):
    output = Path(output)
    hashes = {str(p.relative_to(output)): sha256_file(p)
              for p in sorted(output.rglob("*")) if p.is_file() and p.name != "checksums.json"}
    write_json(output / "checksums.json", hashes)


def train(dataset, output, steps=100, seed=17, accumulation=8, rank=8, learning_rate=0.0002,
          revision=MODEL_REVISION, device="cuda", max_length=1024, resume_from=None,
          lower_learning_rate=False, profile=False, epoch_order=None, record_epoch=False, expected_initial_sha256=None):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    if expected_initial_sha256 is not None and epoch_order is None:
        raise ValueError("An expected initialization requires an explicit epoch order")
    if min(steps, accumulation, rank, max_length) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training parameters must be positive")
    if lower_learning_rate and not resume_from:
        raise ValueError("LR intervention requires a complete resume checkpoint")
    rows = audit_dataset(dataset)
    config = dict(steps=steps, seed=seed, accumulation=accumulation, rank=rank,
                  learning_rate=learning_rate, max_length=max_length, device=device)
    from .resume import check_resume, lower_constant_learning_rate
    resumed = check_resume(resume_from, dataset, revision, config,
                           lower_learning_rate=lower_learning_rate) if resume_from else None
    start_step = resumed["global_step"] if resumed else 0
    output = new_output(output)
    from .profiling import PhaseRecorder, scope, timed_trainer_class
    recorder = PhaseRecorder(output, device) if profile else None
    set_seed(seed)
    with scope(recorder, 'model_processor_load'):
        model, processor = load_model(revision, device)
        model, targets = add_lora(model, rank)
    if recorder:
        recorder.wrap(processor.image_processor, 'preprocess', 'image_preprocess')
        recorder.wrap(processor.tokenizer, '_encode_plus', 'tokenize')
        import transformers.models.qwen3_5.modeling_qwen3_5 as implementation
        write_json(output / 'execution.json', {
            'parameter_devices': sorted({str(p.device) for p in model.parameters()}),
            'trainable_parameter_devices': sorted({str(p.device) for p in model.parameters() if p.requires_grad}),
            'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'dataloader_workers': 0, 'gradient_checkpointing': True,
            'fast_path_available': getattr(implementation, 'is_fast_path_available', None),
            'delta_functions': sorted({getattr(m.chunk_gated_delta_rule, '__name__', str(type(m.chunk_gated_delta_rule)))
                for m in model.modules() if hasattr(m, 'chunk_gated_delta_rule')})})
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    diagnostics = {"lora_targets": targets, "gradient_checks": 0, "nonzero_gradient_checks": 0,
                   "learning_rate_trace": [], "learning_rate_intervention": None}

    logged_losses = []

    class GradientCheck(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step != start_step:
                raise ValueError("Trainer failed to restore global step")
            if resumed:
                optimizer = kwargs['optimizer']
                state_steps = sorted({float(v['step']) for v in optimizer.state.values() if 'step' in v})
                if state_steps != [float(start_step)]:
                    raise ValueError("Adam optimizer state was not restored at the expected step")
                diagnostics['optimizer_steps_at_resume'] = state_steps
                scheduler = getattr(kwargs['lr_scheduler'], 'scheduler', kwargs['lr_scheduler'])
                if scheduler.last_epoch != start_step:
                    raise ValueError('Scheduler position was not restored at the expected step')
                diagnostics['scheduler_step_at_resume'] = scheduler.last_epoch
                if lower_learning_rate:
                    diagnostics['learning_rate_intervention'] = lower_constant_learning_rate(
                        optimizer, kwargs['lr_scheduler'], resumed['parent_learning_rate'], learning_rate)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                logged_losses.append(float(logs["loss"]))

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            with scope(recorder, 'gradient_check'):
                self.check_gradients(state, kwargs)
            if recorder:
                self.optimizer_timer = recorder.scope('optimizer_step')
                self.optimizer_timer.__enter__()

        def on_optimizer_step(self, args, state, control, **kwargs):
            if recorder:
                self.optimizer_timer.__exit__(None, None, None)

        def on_step_end(self, args, state, control, **kwargs):
            if recorder:
                recorder.save()

        def check_gradients(self, state, kwargs):
            rates = [float(g['lr']) for g in kwargs['optimizer'].param_groups]
            if not rates or any(not math.isclose(lr, learning_rate, rel_tol=1e-12) for lr in rates):
                raise ValueError("Effective optimizer LR differs from requested constant LR")
            diagnostics['learning_rate_trace'].append({'step': state.global_step + 1, 'rates': rates})
            grads = [p.grad for p in kwargs["model"].parameters() if p.requires_grad and p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise ValueError("Missing or non-finite adapter gradients")
            diagnostics["gradient_checks"] += 1
            if any(torch.count_nonzero(g).item() for g in grads):
                diagnostics["nonzero_gradient_checks"] += 1

    run_info = provenance(dataset, revision, config)
    run_info["resume"] = resumed
    write_json(output / "run.json", run_info)
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"), max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
        learning_rate=learning_rate, lr_scheduler_type="constant", warmup_steps=0,
        weight_decay=0.0, max_grad_norm=1.0, seed=seed, data_seed=seed,
        bf16=device == "cuda", use_cpu=device == "cpu", report_to="none",
        remove_unused_columns=False, dataloader_num_workers=0,
        save_strategy="steps", save_steps=max(1, steps - start_step) if resumed else max(1, steps // 2), save_total_limit=2,
        logging_steps=1, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer_type = timed_trainer_class(recorder, accumulation) if recorder else Trainer
    train_rows = rows["train"]
    collator = AnswerCollator(processor, dataset, max_length, recorder)
    if record_epoch or epoch_order is not None:
        if resumed or steps != math.ceil(len(train_rows) / accumulation):
            raise ValueError("Epoch-order experiment requires one full fresh single-device epoch")
        if args.world_size != 1:
            raise ValueError("Epoch-order tracing requires one process")
        from safetensors.torch import save
        weights = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters() if p.requires_grad}
        diagnostics["initial_trainable_sha256"] = hashlib.sha256(save(weights)).hexdigest()
        del weights
        if expected_initial_sha256 is not None and diagnostics["initial_trainable_sha256"] != expected_initial_sha256:
            raise ValueError("Initial trainable weights differ from the frozen control")
        if epoch_order is not None:
            source, target = epoch_order
            lookup = {r["id"]: r for r in train_rows}
            if any(len(seq) != len(lookup) or set(seq) != lookup.keys() for seq in (source, target)):
                raise ValueError("Both epoch orders must permute all training maps")
            remap = dict(zip(source, target, strict=True))
            train_rows = [lookup[remap[r["id"]]] for r in train_rows]
        actual_order = []
        encode_batch = collator

        def collator(batch):
            actual_order.extend(row["id"] for row in batch)
            return encode_batch(batch)

    trainer = trainer_type(model=model, args=args, train_dataset=train_rows,
                           data_collator=collator, callbacks=[GradientCheck()])
    try:
        result = trainer.train(resume_from_checkpoint=str(resume_from) if resumed else None)
    finally:
        if recorder:
            recorder.restore()
    if record_epoch or epoch_order is not None:
        if len(actual_order) != len(train_rows) or set(actual_order) != {r["id"] for r in train_rows}:
            raise ValueError("Consumed epoch differs from the training set")
        if epoch_order is not None and actual_order != target:
            raise ValueError("Observed training order differs from the specified paired epoch")
        write_json(output / "epoch-order.json", actual_order)
    if trainer.state.global_step != steps or diagnostics["gradient_checks"] != steps - start_step:
        raise ValueError("Unexpected optimizer-step count after resume")
    if not math.isfinite(result.training_loss):
        raise ValueError("Non-finite training loss")
    if not diagnostics["nonzero_gradient_checks"]:
        raise ValueError("No nonzero adapter gradient observed")
    from .modeling import assert_frozen_vision
    assert_frozen_vision(model)
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError("Frozen parameters received gradients")
    diagnostics['frozen_parameters_verified'] = True
    adapter = output / "adapter"
    with scope(recorder, 'adapter_export'):
        model.save_pretrained(adapter, safe_serialization=True)
        processor.save_pretrained(adapter)
    if recorder:
        recorder.save()
    write_json(output / "training.json", {
        **result.metrics, **diagnostics,
        "trainer_reported_train_loss": result.training_loss,
        "train_loss": sum(logged_losses) / len(logged_losses),
        "start_step": start_step, "end_step": trainer.state.global_step,
        "executed_steps": diagnostics["gradient_checks"],
        "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "status": "training-completed-quality-not-yet-evaluated",
    })
    seal_output(output)
    return output


def evaluate(dataset, output, split="test", adapter=None, revision=MODEL_REVISION,
             device="cuda", max_new_tokens=16, include_loss=False, seed=17):
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import GenerationConfig, set_seed
    from .core import checked_image

    if split not in ("validation", "test") or max_new_tokens < 1:
        raise ValueError("Invalid evaluation split or token cap")
    rows = audit_dataset(dataset)[split]
    if adapter:
        adapter = Path(adapter)
        run = json.loads((adapter.parent / "run.json").read_text())
        if run["model_revision"] != revision or run["model_id"] != MODEL_ID:
            raise ValueError("Adapter/base model mismatch")
        if run["dataset_sha256"] != sha256_file(Path(dataset) / "dataset.json"):
            raise ValueError("Adapter trained on a different dataset protocol")
        checksums = json.loads((adapter.parent / "checksums.json").read_text())
        if not checksums:
            raise ValueError("Empty adapter integrity manifest")
        for name, digest in checksums.items():
            p = (adapter.parent / name).resolve()
            if not p.is_relative_to(adapter.parent.resolve()) or sha256_file(p) != digest:
                raise ValueError("Adapter artifact checksum mismatch")
    output = new_output(output)
    set_seed(seed)
    model, processor = load_model(revision, device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    eos = processor.tokenizer.eos_token_id
    # A fresh config prevents checkpoint-level sampling overrides.
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                  eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id or eos,
                                  use_cache=True)
    config = dict(split=split, adapter=bool(adapter), device=device, max_new_tokens=max_new_tokens,
                  include_loss=include_loss, seed=seed,
                  do_sample=False, enable_thinking=False)
    info = provenance(dataset, revision, config)
    if adapter:
        info["adapter_checksums_sha256"] = sha256_file(adapter.parent / "checksums.json")
        info['adapter_sha256'] = sha256_file(adapter / 'adapter_model.safetensors')
    info['process_instance'] = uuid.uuid4().hex
    info['process_id'] = os.getpid()
    info['host'] = platform.node()
    info['validation_sha256'] = sha256_file(Path(dataset) / 'validation.jsonl')
    info['processor_identity'] = {
        'revision': revision,
        'tokenizer_sha256': hashlib.sha256(processor.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        'processor_sha256': hashlib.sha256(processor.to_json_string().encode()).hexdigest(),
        'chat_template_sha256': hashlib.sha256(json.dumps(processor.chat_template, sort_keys=True).encode()).hexdigest(),
    }
    info['driver'] = None
    if device == 'cuda':
        from huggingface_hub import try_to_load_from_cache
        index = try_to_load_from_cache(MODEL_ID, 'model.safetensors.index.json', revision=revision)
        names = (sorted(set(json.loads(Path(index).read_text())['weight_map'].values()))
                 if isinstance(index, str) else ['model.safetensors'])
        base_hashes = {}
        for name in names:
            cached = try_to_load_from_cache(MODEL_ID, name, revision=revision)
            if not isinstance(cached, str):
                raise ValueError('Cannot fingerprint the actual cached base-model weights')
            base_hashes[name] = sha256_file(cached)
        info['base_weights_sha256'] = base_hashes
        driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                capture_output=True, text=True, check=True, timeout=10)
        info['driver'] = driver.stdout.strip()
    info['generation'] = generation.to_dict()
    write_json(output / "run.json", info)
    predictions = []
    loss_sum, answer_tokens = 0.0, 0
    loss_collator = AnswerCollator(processor, dataset, 1024) if include_loss else None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for row in rows:
        if loss_collator is not None:
            batch = loss_collator([row]).to(device)
            tokens = int((batch["labels"][:, 1:] != -100).sum().item())
            with torch.inference_mode():
                answer_loss = float(model(**batch, use_cache=False).loss.item())
            if tokens < 1 or not math.isfinite(answer_loss):
                raise ValueError("Invalid validation answer loss")
            loss_sum += answer_loss * tokens
            answer_tokens += tokens
            del batch
        with Image.open(checked_image(dataset, row)) as source:
            inputs = encode(processor, source.convert("RGB")).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**inputs, generation_config=generation)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        tokens = generated[0, inputs["input_ids"].shape[-1]:].tolist()
        truncated = len(tokens) >= max_new_tokens and eos not in tokens
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
        predictions.append(dict(id=row["id"], label=row["label"], image_sha256=row["image_sha256"],
                                prediction=parse_label(text, truncated), response=text,
                                truncated=truncated, generated_tokens=len(tokens), seconds=elapsed))
        # Persist incremental results if a worker is interrupted.
        write_jsonl(output / "predictions.jsonl", predictions)
    report = metrics(predictions)
    report.update(mean_generation_seconds=sum(r["seconds"] for r in predictions) / len(predictions),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)
    if include_loss:
        report.update(answer_token_loss=loss_sum / answer_tokens, answer_tokens=answer_tokens)
    write_json(output / "metrics.json", report)
    seal_output(output)
    return report


def compare(baseline, tuned, output):
    from .core import read_jsonl

    baseline, tuned = Path(baseline), Path(tuned)
    runs = [json.loads((p / "run.json").read_text()) for p in (baseline, tuned)]
    for key in ("dataset_sha256", "model_id", "model_revision", "prompt", "labels"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Incomparable runs: {key}")
    for key in ("split", "max_new_tokens", "do_sample", "enable_thinking", "device"):
        if runs[0]["config"][key] != runs[1]["config"][key]:
            raise ValueError(f"Incomparable inference settings: {key}")
    if runs[0]["config"]["adapter"] or not runs[1]["config"]["adapter"]:
        raise ValueError("Expected base model followed by adapted model")
    preds = [read_jsonl(p / "predictions.jsonl") for p in (baseline, tuned)]
    keys = lambda rows: [(r["id"], r["label"], r["image_sha256"]) for r in rows]
    if keys(preds[0]) != keys(preds[1]):
        raise ValueError("Evaluation examples differ")
    scores = [metrics(rows) for rows in preds]
    report = {"baseline": scores[0], "tuned": scores[1],
              "macro_f1_delta": scores[1]["macro_f1"] - scores[0]["macro_f1"],
              "accuracy_delta": scores[1]["accuracy"] - scores[0]["accuracy"],
              "interpretation": "Single-seed comparison; not production qualification or NVIDIA-score reproduction"}
    output = new_output(output)
    write_json(output / "comparison.json", report)
    seal_output(output)
    return report
