"""Run with a Python environment containing mlx on Apple Silicon."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from convert_qwen4 import (
    INDEX,
    PREFIX,
    VISION_FIELDS,
    VISION_FILE,
    add_vision,
    convert,
    convert_shard,
    text_shards,
    vision_names,
)

A, B, V = "a.safetensors", "b.safetensors", "v.safetensors"
DEPTH = 2
IDS = {
    "image_token_id": 11,
    "vision_start_token_id": 12,
    "vision_end_token_id": 13,
    "video_token_id": 14,
}


def text_parts() -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    embed = mx.ones((64, 64), dtype=mx.bfloat16)
    layer = PREFIX + "layers.0.mlp.experts."
    first = {"lm_head.weight": embed, PREFIX + "embed_tokens.weight": embed}
    second = {
        layer + "gate_up_proj": mx.ones((2, 128, 64), dtype=mx.bfloat16),
        layer + "down_proj": mx.ones((2, 64, 64), dtype=mx.bfloat16),
    }
    return first, second


def write_source(source: Path, tower: bool = True) -> dict[str, str]:
    """A one-layer source snapshot, with a `DEPTH`-block image tower when `tower`."""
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
    first, second = text_parts()
    weights = dict.fromkeys(first, A) | dict.fromkeys(second, B)
    if tower:
        config |= IDS | {
            "vision_config": {"model_type": "qwen4_moe_vision", "depth": DEPTH}
        }
        names = ["model.visual." + name for name in sorted(vision_names(DEPTH))]
        weights |= dict.fromkeys(names, V)
        part = {name: mx.ones((2, 2), dtype=mx.bfloat16) for name in names}
        mx.save_safetensors(source / V, part)
    (source / "config.json").write_text(json.dumps(config))
    (source / "generation_config.json").write_text('{"eos_token_id":[9,7]}')
    compat = source / "tokenizer-compat"
    compat.mkdir()
    for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (compat / file).write_text(file)
    (source / INDEX).write_text(json.dumps({"weight_map": weights}))
    mx.save_safetensors(source / A, first)
    mx.save_safetensors(source / B, second)
    return weights


def rewrite_config(source: Path, change) -> None:
    path = source / "config.json"
    config = json.loads(path.read_text())
    change(config)
    path.write_text(json.dumps(config))


class ConversionTests(unittest.TestCase):
    def test_publish_only_after_all_shards_and_tokenizer_are_ready(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            first, second = text_parts()
            mx.save_safetensors(source / B, first)
            with self.assertRaisesRegex(ValueError, "missing"):
                convert(source, dest)
            self.assertFalse(dest.exists())
            mx.save_safetensors(source / B, second)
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
                B,
            )
            self.assertEqual(index["weight_map"]["language_model.lm_head.weight"], A)
            with self.assertRaises(FileExistsError):
                convert(source, dest)

    def test_the_tower_rides_beside_the_shards_and_outside_the_index(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            convert(source, dest)
            tower = mx.load(str(dest / VISION_FILE))
            self.assertEqual(
                set(tower), {"vision_tower." + n for n in vision_names(DEPTH)}
            )
            self.assertTrue(all(t.dtype == mx.bfloat16 for t in tower.values()))
            model = json.loads((dest / "config.json").read_text())
            for field in VISION_FIELDS[1:]:
                self.assertEqual(model[field], IDS[field])
            self.assertEqual(model["vision_config"]["depth"], DEPTH)
            self.assertNotIn("video_token_id", model)
            index = json.loads((dest / INDEX).read_text())
            self.assertFalse(any("vision" in key for key in index["weight_map"]))
            self.assertNotIn(VISION_FILE, index["weight_map"].values())

    def test_no_vision_leaves_the_tower_and_its_config_out(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            convert(source, dest, vision=False)
            self.assertFalse((dest / VISION_FILE).exists())
            model = json.loads((dest / "config.json").read_text())
            for field in (*VISION_FIELDS, "video_token_id"):
                self.assertNotIn(field, model)

    def test_a_source_without_the_tower_fails_before_any_shard_is_written(self) -> None:
        def no_ids(config: dict) -> None:
            del config["image_token_id"]

        def deepstack(config: dict) -> None:
            config["vision_config"]["deepstack_visual_indexes"] = [1]

        def other_tower(config: dict) -> None:
            config["vision_config"]["model_type"] = "qwen3_vl_vision"

        for label, change, message in (
            ("no vision_config", lambda c: c.pop("vision_config"), "vision tower"),
            ("deepstack", deepstack, "without deepstack"),
            ("another tower", other_tower, "vision tower"),
            ("no image id", no_ids, "integer image_token_id"),
        ):
            with self.subTest(label), TemporaryDirectory() as tmp:
                source = Path(tmp)
                dest = source / "out"
                write_source(source)
                rewrite_config(source, change)
                with self.assertRaisesRegex(ValueError, message):
                    convert(source, dest)
                self.assertFalse(dest.exists())
                convert(source, dest, vision=False)
                self.assertTrue((dest / INDEX).is_file())

    def test_a_tower_with_a_tensor_missing_or_extra_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            weights = write_source(source)
            weights.pop("model.visual.pos_embed.weight")
            (source / INDEX).write_text(json.dumps({"weight_map": weights}))
            with self.assertRaisesRegex(ValueError, "unexpected vision tensors"):
                convert(source, dest)
            self.assertFalse(dest.exists())

    def test_vision_only_adds_the_tower_without_touching_the_shards(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            convert(source, dest, vision=False)
            before = {name: (dest / name).read_bytes() for name in (A, B, INDEX)}
            add_vision(source, dest)
            for name, data in before.items():
                self.assertEqual((dest / name).read_bytes(), data, name)
            self.assertEqual(
                set(mx.load(str(dest / VISION_FILE))),
                {"vision_tower." + n for n in vision_names(DEPTH)},
            )
            model = json.loads((dest / "config.json").read_text())
            self.assertEqual(model["lumen_layout"], "qwen4_moe_affine_v1")
            for field in VISION_FIELDS:
                self.assertEqual(
                    model[field],
                    json.loads((source / "config.json").read_text())[field],
                )
            self.assertNotIn("video_token_id", model)
            # The stage folder is gone; only the checkpoint's own files remain beside it.
            self.assertEqual(
                sorted(p.name for p in source.iterdir() if p.name.startswith(".")), []
            )
            with self.assertRaises(FileExistsError):
                add_vision(source, dest)

    def test_vision_only_completes_a_run_that_stopped_between_its_two_moves(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            convert(source, dest)
            # The tower file is in, the config that switches it on is not.
            model = json.loads((dest / "config.json").read_text())
            for field in VISION_FIELDS:
                model.pop(field)
            (dest / "config.json").write_text(json.dumps(model))
            (dest / VISION_FILE).write_bytes(b"half")
            add_vision(source, dest)
            self.assertEqual(
                set(mx.load(str(dest / VISION_FILE))),
                {"vision_tower." + n for n in vision_names(DEPTH)},
            )
            self.assertIn(
                "vision_config", json.loads((dest / "config.json").read_text())
            )

    def test_vision_only_refuses_a_folder_that_is_not_a_converted_checkpoint(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "out"
            write_source(source)
            dest.mkdir()
            (dest / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
            with self.assertRaisesRegex(ValueError, "not a Lumen Qwen4"):
                add_vision(source, dest)
            self.assertFalse((dest / VISION_FILE).exists())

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
