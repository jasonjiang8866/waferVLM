"""Replay the three-way Qwen experiment with synthetic token scores and frozen IDs."""
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_label_scores import BASE_SHA, TOKENS, decisions, gates, run_config, summarize, verify
from qwen_validation_errors import REFERENCE, load_predictions
from wafervlm.confirmation import recipe
from wafervlm.core import LABELS, PROMPT, read_jsonl, write_json, write_jsonl
from wafervlm.modeling import MODEL_ID, MODEL_REVISION
from wafervlm.experiment import seal_output


def token_scores():
    return {label: [-4.0] * len(TOKENS[label]) for label in LABELS}


class LabelScores(unittest.TestCase):
    def test_total_and_mean_can_disagree_and_ties_use_protocol_order(self):
        scores = token_scores()
        scores["loc"] = [-0.5, -0.5]
        scores["center"] = [-0.5, -0.5]
        scores["edge-loc"] = [-0.3] * 4
        result = decisions(scores, "edge-loc")
        self.assertEqual(result["total"]["prediction"], "center")
        self.assertEqual(result["total"]["runner_up"], "loc")
        self.assertEqual(result["total"]["margin"], 0)
        self.assertEqual(result["total"]["true_rank"], 3)
        self.assertEqual(result["mean"]["prediction"], "edge-loc")
        self.assertAlmostEqual(result["mean"]["margin"], 0.2)

    def test_missing_labels_bad_lengths_and_nonfinite_scores_fail(self):
        for invalid in ([0.0], [math.nan, -1], [-math.inf, -1], [0.1, -1], [False, -1]):
            with self.assertRaises(ValueError):
                decisions({**token_scores(), "loc": invalid}, "loc")
        with self.assertRaises(ValueError):
            decisions({}, "loc")

    def synthetic_run(self):
        history, _, _ = load_predictions()
        rows = []
        for ref, pred in zip(read_jsonl(REFERENCE), history, strict=True):
            label = pred["seed17-step250"]
            scores = token_scores()
            scores[label] = [-0.01] * len(TOKENS[label])
            rows.append(dict(**ref, greedy=dict(response=label, truncated=False, prediction=label),
                             token_log_probs=scores, **decisions(scores, ref["label"])))
        return rows

    def test_replay_historical_baseline_and_reject_misalignment(self):
        rows = self.synthetic_run()
        report = summarize(rows)
        control = report["archived"]
        self.assertEqual([control[k] for k in ("correct", "loc_hits", "false_loc", "near_full_hits")],
                         [125, 9, 5, 20])
        self.assertEqual(report["greedy"]["changed_ids"], [])
        self.assertFalse(report["mean"]["gates"]["greedy"]["loc_hits"])
        self.assertTrue(all(gates(dict(control, loc_hits=10), control).values()))
        for bad in (rows[:-1], rows[::-1], [rows[0]] * len(rows)):
            with self.assertRaises(ValueError):
                summarize(bad)
        for key, value in (("label", "invalid"), ("image_sha256", "x"), ("lot", "other"),
                           ("total", dict(rows[0]["total"], margin=100))):
            with self.assertRaises(ValueError):
                summarize([dict(rows[0], **{key: value}), *rows[1:]])

    def test_reseal_does_not_hide_wrong_device_source_or_report(self):
        cfg = recipe()
        rows = self.synthetic_run()
        info = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, labels=list(LABELS), prompt=PROMPT,
                    dataset_sha256=cfg["dataset_sha256"], validation_sha256=cfg["validation_sha256"],
                    adapter_sha256=cfg["seed17_adapter_sha256"]["250"], base_sha256=BASE_SHA,
                    tokens=TOKENS, config=run_config("cpu"), source_sha="a" * 40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "predictions.jsonl", rows)
            write_json(root / "run.json", info)
            write_json(root / "report.json", summarize(rows))
            seal_output(root)
            with self.assertRaisesRegex(ValueError, "device"):
                verify(root)
            with self.assertRaisesRegex(ValueError, "source"):
                verify(root, device="cpu", expected_sha="b" * 40)
            report = verify(root, device="cpu", expected_sha="a" * 40)
            self.assertFalse(report["total"]["passes_all_gates"])
            report["mean"]["correct"] += 1
            write_json(root / "report.json", report)
            seal_output(root)
            with self.assertRaisesRegex(ValueError, "replay"):
                verify(root, device="cpu")

    def test_partial_results_cannot_pass_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "run.json", run_config("cpu"))
            seal_output(root)
            with self.assertRaisesRegex(ValueError, "experiment files"):
                verify(root)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires the train extra")
class MultimodalScoring(unittest.TestCase):
    def test_real_template_and_independent_unpadded_forwards(self):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
        from qwen_label_scoring import label_tokens, score_tokens
        from wafervlm.modeling import add_lora, encode

        torch.set_num_threads(2)
        torch.manual_seed(17)
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
        image = Image.new("RGB", (256, 256), (0, 90, 180))
        prompt = encode(processor, image)
        self.assertEqual(label_tokens(processor, image, prompt), TOKENS)
        config = Qwen3_5Config(
            text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                rope_parameters=dict(rope_type="default", rope_theta=10000,
                                     partial_rotary_factor=0.5, mrope_section=[1, 1, 2])),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                out_hidden_size=32, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                num_position_embeddings=256, deepstack_visual_indexes=[]))
        model, _ = add_lora(Qwen3_5ForConditionalGeneration(config), rank=2)
        model.eval()
        with torch.inference_mode():
            actual = score_tokens(model, prompt, TOKENS, processor.tokenizer.pad_token_id)
            for label, ids in TOKENS.items():
                full = encode(processor, image, label)
                prefix = prompt["input_ids"].shape[1]
                tail = full["input_ids"].shape[1] - prefix
                logits = model(**full, use_cache=False, logits_to_keep=tail + 1).logits[0]
                reference = logits[:len(ids)].log_softmax(-1)[torch.arange(len(ids)), ids]
                torch.testing.assert_close(torch.tensor(actual[label]), reference)
