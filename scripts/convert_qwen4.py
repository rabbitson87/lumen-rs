#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.4"]
# ///
"""Convert a local Qwen/Qwen4-35B-A3B BF16 snapshot to Lumen's layout.

hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir SOURCE
uv run scripts/convert_qwen4.py SOURCE OUTPUT
The source needs the original index, shards, config, generation_config and the
tokenizer-compat directory. No model code is imported or executed.

The text weights are quantized (affine 4-bit, group 64) into the indexed shards. The
image tower rides beside them, untouched in BF16, as `vision.safetensors` (outside the
index, as `mtp.safetensors` is): the server reads it only under LUMEN_VISION=1 and the
text path never sees it. No preprocessor_config.json is kept: the server normalizes pixels
with CLIP's constants, which read text in images far better than that file's 0.5 / 0.5. A
checkpoint converted before the tower was kept gets it added,
without touching its shards, by `--vision-only`:

uv run scripts/convert_qwen4.py --vision-only SOURCE EXISTING_OUTPUT
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx

PREFIX = "model.language_model."
INDEX = "model.safetensors.index.json"
DEFAULT = {"bits": 4, "group_size": 64, "mode": "affine"}

VISION_PREFIX = "model.visual."
VISION_FILE = "vision.safetensors"
# What a converted checkpoint's config.json takes from the source to describe its tower. The
# video token id stays behind: video input is not served.
VISION_FIELDS = (
    "vision_config",
    "image_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
)


def vision_names(depth: int) -> set[str]:
    """Every tensor a `depth`-block tower holds, under `model.visual.`."""
    names = {"pos_embed.weight", "patch_embed.proj.weight", "patch_embed.proj.bias"}
    for part in ("linear_fc1", "linear_fc2", "norm"):
        names |= {f"merger.{part}.weight", f"merger.{part}.bias"}
    for i in range(depth):
        for part in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            names |= {f"blocks.{i}.{part}.weight", f"blocks.{i}.{part}.bias"}
        for part in ("norm1", "norm2"):
            names |= {f"blocks.{i}.{part}.weight", f"blocks.{i}.{part}.bias"}
    return names


def convert_vision(
    source: Path, config: dict, weights: dict[str, str]
) -> dict[str, mx.array]:
    """The image tower as BF16 `vision_tower.*` tensors, the names Lumen's loader reads.

    The patch-embedding kernel stays in the source's `[out, in, kT, kH, kW]` order: the
    loader recognizes that order by shape and permutes it. Nothing is quantized.
    """
    vision = config.get("vision_config") or {}
    if vision.get("model_type") != "qwen4_moe_vision" or vision.get(
        "deepstack_visual_indexes"
    ):
        raise ValueError("expected the Qwen4 MoE vision tower, without deepstack")
    for field in VISION_FIELDS[1:]:
        if not isinstance(config.get(field), int):
            raise ValueError(f"config.json has no integer {field}")
    wanted = {VISION_PREFIX + name for name in vision_names(vision["depth"])}
    present = {key for key in weights if key.startswith(VISION_PREFIX)}
    if present != wanted:
        raise ValueError(
            f"unexpected vision tensors: missing {sorted(wanted - present)[:3]}, "
            f"extra {sorted(present - wanted)[:3]}"
        )
    by_shard: dict[str, set[str]] = {}
    for key in wanted:
        name = weights[key]
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name: {name}")
        by_shard.setdefault(name, set()).add(key)
    tower: dict[str, mx.array] = {}
    for name, keys in sorted(by_shard.items()):
        shard = mx.load(str(source / name))
        if not isinstance(shard, dict) or not keys.issubset(shard):
            raise ValueError(f"{name}: missing indexed tensors")
        for key in sorted(keys):
            if shard[key].dtype != mx.bfloat16:
                raise ValueError(f"{key}: expected BF16")
            tower["vision_tower." + key.removeprefix(VISION_PREFIX)] = shard[key]
        # Read this shard's part now, so the shard is not held open for the next one.
        mx.eval(list(tower.values()))
    return tower


def write_vision(
    source: Path, config: dict, weights: dict[str, str], folder: Path
) -> None:
    """Write the tower into `folder`."""
    tower = convert_vision(source, config, weights)
    print(f"vision tower: {len(tower)} tensors", flush=True)
    mx.save_safetensors(str(folder / VISION_FILE), tower, metadata={"format": "mlx"})


def add_vision(source: Path, dest: Path) -> None:
    """Give a checkpoint converted without its tower the tower, leaving its shards alone."""
    lumen = json.loads((dest / "config.json").read_text())
    if lumen.get("lumen_layout") != "qwen4_moe_affine_v1":
        raise ValueError(f"{dest} is not a Lumen Qwen4 MoE checkpoint")
    # The config is what describes the tower, so it is what says one is there; a tower file
    # without it is a run that stopped between the two moves, and this run completes it.
    if "vision_config" in lumen:
        raise FileExistsError(f"{dest} already has an image tower")
    config = json.loads((source / "config.json").read_text())
    weights = json.loads((source / INDEX).read_text())["weight_map"]
    # Staged beside the checkpoint and moved in whole: the loader reads every *.safetensors in
    # its folder, so a half-written file must never sit in it. The config goes in last, since it
    # is what switches the tower on; an interrupted run leaves the checkpoint as it was, or (if it
    # stopped between the two moves) the tower file without its config, which a rerun replaces.
    with TemporaryDirectory(dir=dest.parent, prefix=".qwen4-vision-") as tmp:
        stage = Path(tmp)
        write_vision(source, config, weights, stage)
        lumen.update({field: config[field] for field in VISION_FIELDS})
        (stage / "config.json").write_text(json.dumps(lumen, indent=2) + "\n")
        for name in (VISION_FILE, "config.json"):
            os.replace(stage / name, dest / name)


def text_shards(weights: dict[str, str]) -> dict[str, set[str]]:
    shards: dict[str, set[str]] = {}
    for key, name in weights.items():
        if not (key.startswith(PREFIX) or key == "lm_head.weight"):
            continue
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name: {name}")
        shards.setdefault(name, set()).add(key)
    return shards


def projections(key: str, value: mx.array) -> dict[str, mx.array]:
    if key == "lm_head.weight":
        return {"language_model.lm_head.weight": value}
    name = "language_model.model." + key.removeprefix(PREFIX)
    name = re.sub(
        r"\.ngram_embedding\.shard_(\d+)\.", r".ngram_embedding.shards.\1.", name
    )
    if name.endswith(".experts.gate_up_proj"):
        if value.ndim != 3 or value.shape[1] % 2:
            raise ValueError(f"invalid fused expert shape for {key}: {value.shape}")
        gate, up = mx.split(value, 2, axis=1)
        base = name.removesuffix("experts.gate_up_proj") + "switch_mlp."
        return {base + "gate_proj.weight": gate, base + "up_proj.weight": up}
    if name.endswith(".experts.down_proj"):
        name = name.removesuffix("experts.down_proj") + "switch_mlp.down_proj.weight"
    if name.endswith(".conv1d.weight"):
        if value.ndim != 3 or value.shape[1] != 1:
            raise ValueError(f"expected depthwise convolution for {key}")
        value = value.swapaxes(1, 2)
    return {name: value}


def convert_shard(
    path: Path, keys: set[str], overrides: dict[str, dict[str, int | str]]
) -> dict[str, mx.array]:
    # MLX loads lazily. Evaluate each packed tensor before touching the next
    # so source matrices and temporary quantization buffers can be released.
    source = mx.load(str(path))
    if not isinstance(source, dict) or not keys.issubset(source):
        raise ValueError(f"{path}: missing indexed tensors")
    output: dict[str, mx.array] = {}
    for key in sorted(keys):
        tensor = source.pop(key)
        integer = key.endswith(
            (".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes")
        )
        if tensor.dtype != (mx.int64 if integer else mx.bfloat16):
            raise ValueError(f"{key}: expected {'I64' if integer else 'BF16'}")
        for name, value in projections(key, tensor).items():
            if value.ndim == 1 or name.endswith(".conv1d.weight"):
                # The Rust loader handles zero-centered norms exactly once.
                output[name] = value
                continue
            if not name.endswith(".weight") or value.ndim not in (2, 3):
                raise ValueError(f"unsupported tensor {key} {value.shape}")
            base = name.removesuffix(".weight")
            bits = 8 if base.endswith((".mlp.gate", ".mlp.shared_expert_gate")) else 4
            group = 64 if value.shape[-1] % 64 == 0 else 32
            if bits != 4 or group != 64:
                overrides[base] = {"bits": bits, "group_size": group, "mode": "affine"}
            packed, scales, biases = mx.quantize(value, group_size=group, bits=bits)
            mx.eval(packed, scales, biases)
            output[name] = packed
            output[base + ".scales"] = scales
            output[base + ".biases"] = biases
    return output


def convert(source: Path, dest: Path, vision: bool = True) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", {})
    if (
        config.get("model_type") != "qwen4_moe"
        or text.get("model_type") != "qwen4_moe_text"
        or text.get("dtype") != "bfloat16"
        or text.get("output_gate_type") != "sigmoid"
        or not isinstance(text.get("eos_token_id"), int)
        or "quantization_config" in config
        or "quantization" in config
    ):
        raise ValueError("expected the original Qwen4 MoE BF16 checkpoint")
    weights = json.loads((source / INDEX).read_text())["weight_map"]
    required = {"lm_head.weight", PREFIX + "embed_tokens.weight"}
    for i in range(text["num_hidden_layers"]):
        for projection in ("gate_up_proj", "down_proj"):
            required.add(f"{PREFIX}layers.{i}.mlp.experts.{projection}")
    for layer in text["ple_layer_ids"]:
        for i in range(text["split_ngram_parts"]):
            required.add(
                f"{PREFIX}layers.{layer - 1}.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            )
    if missing := required.difference(weights):
        raise ValueError(f"missing indexed weight: {min(missing)}")
    shards = text_shards(weights)
    for name in shards:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    generation = json.loads((source / "generation_config.json").read_text())
    overrides: dict[str, dict[str, int | str]] = {}
    mapping: dict[str, str] = {}
    size = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".qwen4-") as tmp:
        stage = Path(tmp)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copyfile(source / "tokenizer-compat" / name, stage / name)
        shutil.copyfile(
            source / "generation_config.json", stage / "generation_config.json"
        )
        if (source / "LICENSE").is_file():
            shutil.copyfile(source / "LICENSE", stage / "LICENSE")
        if vision:
            # First, so a source without the tower fails before the long part.
            write_vision(source, config, weights, stage)
        for index, (name, keys) in enumerate(sorted(shards.items()), 1):
            print(f"[{index}/{len(shards)}] {name}", flush=True)
            arrays = convert_shard(source / name, keys, overrides)
            if mapping.keys() & arrays.keys():
                raise ValueError(f"duplicate output tensor in {name}")
            size += sum(t.nbytes for t in arrays.values())
            mx.save_safetensors(str(stage / name), arrays, metadata={"format": "mlx"})
            mapping.update(dict.fromkeys(arrays, name))
            del arrays
        config.update(
            language_model_only=True,
            lumen_layout="qwen4_moe_affine_v1",
            eos_token_id=generation["eos_token_id"],
            quantization={**DEFAULT, **overrides},
        )
        for field in ("video_token_id", *(() if vision else VISION_FIELDS)):
            config.pop(field, None)
        text.pop("mtp", None)
        text.pop("mtp_num_hidden_layers", None)
        text.pop("mtp_use_dedicated_embeddings", None)
        index_data = {"metadata": {"total_size": size}, "weight_map": mapping}
        (stage / INDEX).write_text(json.dumps(index_data, indent=2) + "\n")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument(
        "--vision-only",
        action="store_true",
        help="add the image tower to the existing converted checkpoint OUTPUT",
    )
    kind.add_argument(
        "--no-vision",
        action="store_true",
        help="convert the text model only, leaving the image tower out",
    )
    args = parser.parse_args()
    mx.set_cache_limit(256 * 1024**2)
    if args.vision_only:
        add_vision(args.source, args.output)
    else:
        convert(args.source, args.output, vision=not args.no_vision)
