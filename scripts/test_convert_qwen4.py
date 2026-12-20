"""Run with a Python environment containing mlx on Apple Silicon."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from convert_qwen4 import INDEX, PREFIX, convert, convert_shard, text_shards


class ConversionTests(unittest.TestCase):
    def test_publish_only_after_all_shards_and_tokenizer_are_ready(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            config = {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "dtype": "bfloat16",
                    "output_gate_type": "sigmoid",
                    "num_hidden_layers": 1,
                    "ple_layer_ids": [],
                    "eos_token_id": 7,
                },
            }
            (source / "config.json").write_text(json.dumps(config))
            (source / "generation_config.json").write_text('{"eos_token_id":[9,7]}')
            compat = source / "tokenizer-compat"
            compat.mkdir()
            for file in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ):
                (compat / file).write_text(file)
            embed = mx.ones((64, 64), dtype=mx.bfloat16)
            layer = PREFIX + "layers.0.mlp.experts."
            first = {"lm_head.weight": embed, PREFIX + "embed_tokens.weight": embed}
            second = {
                layer + "gate_up_proj": mx.ones((2, 128, 64), dtype=mx.bfloat16),
                layer + "down_proj": mx.ones((2, 64, 64), dtype=mx.bfloat16),
            }
            a, b = "a.safetensors", "b.safetensors"
            weights = dict.fromkeys(first, a) | dict.fromkeys(second, b)
            (source / INDEX).write_text(json.dumps({"weight_map": weights}))
            mx.save_safetensors(source / a, first)
            mx.save_safetensors(source / b, first)
            with self.assertRaisesRegex(ValueError, "missing"):
                convert(source, dest)
            self.assertFalse(dest.exists())
            mx.save_safetensors(source / b, second)
            convert(source, dest)
            model = json.loads((dest / "config.json").read_text())
            self.assertEqual(model["lumen_layout"], "qwen4_moe_affine_v1")
            self.assertEqual(model["text_config"]["eos_token_id"], 7)
            self.assertEqual(model["eos_token_id"], [9, 7])
            self.assertEqual(
                (dest / "chat_template.jinja").read_text(), "chat_template.jinja"
            )
            index = json.loads((dest / INDEX).read_text())
            self.assertEqual(
                index["weight_map"][
                    "language_model.model.layers.0.mlp.switch_mlp.down_proj.scales"
                ],
                b,
            )
            self.assertEqual(index["weight_map"]["language_model.lm_head.weight"], a)
            with self.assertRaises(FileExistsError):
                convert(source, dest)

    def test_fused_expert_order_and_convolution_axis(self) -> None:
        layer = "model.language_model.layers.0."
        dest = "language_model.model.layers.0."
        gate = mx.ones((2, 64, 64), dtype=mx.bfloat16)
        conv = mx.arange(256).reshape(64, 1, 4).astype(mx.bfloat16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.safetensors"
            tensors = {
                layer + "mlp.experts.gate_up_proj": mx.concatenate(
                    [gate, -gate], axis=1
                ),
                layer + "linear_attn.conv1d.weight": conv,
                layer + "mlp.gate.weight": gate[0],
                layer + "linear_attn.norm.weight": gate[0, 0],
                layer + "ple.ple_embedding.ngram_embedding.shard_3.weight": gate[0],
                "model.visual.unused": gate,
            }
            mx.save_safetensors(path, tensors)
            quant = {}
            out = convert_shard(path, set(tensors) - {"model.visual.unused"}, quant)
            self.assertTrue(
                mx.array_equal(
                    out[dest + "linear_attn.conv1d.weight"], conv.swapaxes(1, 2)
                )
            )
            self.assertTrue(
                mx.array_equal(out[dest + "linear_attn.norm.weight"], gate[0, 0])
            )
            self.assertIn(
                dest + "ple.ple_embedding.ngram_embedding.shards.3.scales", out
            )
            self.assertNotIn("model.visual.unused", out)
            self.assertEqual(quant[dest + "mlp.gate"]["bits"], 8)
            for name, expected in (("gate", gate), ("up", -gate)):
                base = dest + f"mlp.switch_mlp.{name}_proj."
                restored = mx.dequantize(
                    out[base + "weight"],
                    out[base + "scales"],
                    out[base + "biases"],
                    group_size=64,
                    bits=4,
                )
                self.assertTrue(mx.array_equal(restored, expected))

    def test_missing_tensor_and_wrong_format_fail(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.safetensors"
            mx.save_safetensors(path, {"lm_head.weight": mx.ones((2, 64))})
            with self.assertRaisesRegex(ValueError, "missing"):
                convert_shard(path, {"model.language_model.embed_tokens.weight"}, {})
            with self.assertRaisesRegex(ValueError, "BF16"):
                convert_shard(path, {"lm_head.weight"}, {})

    def test_untrusted_shard_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            text_shards({"lm_head.weight": "../part.safetensors"})


if __name__ == "__main__":
    unittest.main()
