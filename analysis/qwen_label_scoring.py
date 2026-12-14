"""Conditional scores for the eight complete Qwen label continuations."""

import time

from wafervlm.core import LABELS, parse_label
from wafervlm.modeling import encode, mask_answer


def greedy_config(processor, max_new_tokens):
    from transformers import GenerationConfig

    eos = processor.tokenizer.eos_token_id
    # A fresh config prevents checkpoint-level sampling overrides.
    return GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                            eos_token_id=eos, pad_token_id=processor.tokenizer.pad_token_id or eos,
                            use_cache=True)


def greedy_prediction(model, processor, inputs, generation, device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, generation_config=generation)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tokens = generated[0, inputs["input_ids"].shape[-1]:].tolist()
    truncated = len(tokens) >= generation.max_new_tokens and generation.eos_token_id not in tokens
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    return dict(prediction=parse_label(text, truncated), response=text,
                truncated=truncated, generated_tokens=len(tokens), seconds=elapsed)


def label_tokens(processor, image, prompt):
    """Use the actual template boundary and stop at the first end-of-turn token."""
    eos = processor.tokenizer.eos_token_id
    tokens = {}
    for label in LABELS:
        full = encode(processor, image, label)["input_ids"]
        target = mask_answer(full, prompt["input_ids"])
        suffix = target[target != -100].tolist()
        if eos not in suffix or suffix[0] == eos:
            raise ValueError("Missing or empty label before EOS")
        ids = suffix[:suffix.index(eos) + 1]
        if processor.tokenizer.decode(ids[:-1], skip_special_tokens=False) != label:
            raise ValueError(f"Unexpected assistant tokenization for {label}")
        tokens[label] = ids
    return tokens


def score_tokens(model, prompt, tokens, pad_id):
    """Teacher-force eight continuations of one image in one right-padded batch."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ids = prompt["input_ids"]
    if ids.shape[0] != 1 or not ids.shape[1] or not prompt["attention_mask"].all():
        raise ValueError("Expected one unpadded image prompt")
    answers = [ids.new_tensor(tokens[label]) for label in LABELS]
    targets = pad_sequence(answers, batch_first=True, padding_value=pad_id)
    lengths = ids.new_tensor([len(t) for t in answers])
    width = targets.shape[1]
    if lengths.min() < 2 or ids.shape[1] + width > 1024:
        raise ValueError("Empty label or sequence too long")
    active = torch.arange(width, device=ids.device)[None, :] < lengths[:, None]
    # The final prompt logit predicts the first answer token. The last answer
    # token is scored but never needs to be supplied as an input.
    batch = {}
    for key, value in prompt.items():
        if key in ("image_grid_thw", "pixel_values"):
            batch[key] = torch.cat([value] * len(LABELS))
            continue
        if key == "input_ids":
            extra = targets
        elif key == "attention_mask":
            extra = active.to(value.dtype)
        elif key in ("mm_token_type_ids", "token_type_ids"):
            extra = value.new_zeros(targets.shape)
        else:
            raise ValueError(f"Unexpected processor field {key}")
        batch[key] = torch.cat([value.expand(len(LABELS), -1), extra[:, :-1]], dim=1)
    # Indexing packs the tail into contiguous rows. A strided [:, -width:, :]
    # can make CPU linear materialize a vocabulary matrix per batch element.
    positions = torch.arange(-width, 0, device=ids.device)
    logits = model(**batch, use_cache=False, logits_to_keep=positions).logits
    if logits.shape[:2] != targets.shape:
        raise ValueError("Unexpected causal logit dimensions")
    selected = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(selected[active]).all():
        raise ValueError("Non-finite answer score")
    return {label: values[:len(tokens[label])] for label, values in zip(LABELS, selected.tolist(), strict=True)}
