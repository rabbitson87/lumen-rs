#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.4"]
# ///
"""Hold Lumen's Qwen3-VL-style image tower against the reference MLX implementation.

    cargo run --release -p lumen-mlx --features mlx-native --example qwen_vision_dump -- \
        MODEL_DIR image.png out.safetensors [clip|half]
    uv run scripts/golden/qwen_vision_ref.py out.safetensors MODEL_DIR REFERENCE_VISION_PY

REFERENCE_VISION_PY is mlx-vlm's `mlx_vlm/models/qwen3_vl/vision.py` (the Qwen4 MoE tower is an
empty subclass of it). It is read as text and run with the three helpers it imports defined here,
so mlx-vlm itself, transformers and torch stay uninstalled. The dump holds the normalized pixels
Lumen fed its tower; the reference gets the same pixels in its own feature order and the same
`vision.safetensors` weights, and the two sets of features are compared row by row.

The tower runs in bfloat16 on Lumen's side. The reference is run both in bfloat16 and in float32
(its activations promote when the pixels are float32): read the Lumen-vs-reference distance
against how far the reference's own two runs are from each other.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import mlx.core as mx


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mx.concatenate([-x2, x1], axis=-1)


def ensure_fused_sdpa(q, k, v, scale, mask=None):
    fused_dims = (64, 80, 128)
    d = q.shape[-1]
    target = next((t for t in fused_dims if d <= t), d)
    if target != d:
        pad = [(0, 0)] * (q.ndim - 1) + [(0, target - d)]
        q, k, v = mx.pad(q, pad), mx.pad(k, pad), mx.pad(v, pad)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)[
        ..., :d
    ]


def load_reference(path: Path) -> ModuleType:
    source = path.read_text()
    for line, defined in (
        ("from ..base import ensure_fused_sdpa\n", ""),
        ("from ..rope_utils import rotate_half\n", ""),
        ("from .config import VisionConfig\n", "VisionConfig = object\n"),
    ):
        if line not in source:
            raise SystemExit(
                f"{path}: expected `{line.strip()}`; the reference has changed"
            )
        source = source.replace(line, defined)
    module = ModuleType("reference_vision")
    module.ensure_fused_sdpa, module.rotate_half = ensure_fused_sdpa, rotate_half
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def stats(a: mx.array, b: mx.array) -> str:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    dot = (a * b).sum(axis=-1)
    cos = dot / mx.maximum(
        mx.sqrt((a * a).sum(axis=-1)) * mx.sqrt((b * b).sum(axis=-1)), 1e-30
    )
    rel = mx.sqrt(((a - b) ** 2).sum()) / mx.sqrt((b * b).sum())
    return (
        f"min cos {mx.min(cos).item():.6f}  mean cos {mx.mean(cos).item():.6f}  "
        f"rel L2 {rel.item():.5f}  max|a-b| {mx.max(mx.abs(a - b)).item():.4f}  "
        f"max|ref| {mx.max(mx.abs(b)).item():.2f}"
    )


def main() -> None:
    dump, model_dir, reference = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    import json

    config = json.loads((model_dir / "config.json").read_text())["vision_config"]
    ref = load_reference(reference)
    cfg = SimpleNamespace(**config)
    model = ref.VisionModel(cfg)
    weights = {
        k.removeprefix("vision_tower."): v
        for k, v in mx.load(str(model_dir / "vision.safetensors")).items()
    }
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    mx.eval(model.parameters())

    tensors = mx.load(str(dump))
    patches, grid, ours = (
        tensors["patches"],
        tensors["grid"].tolist(),
        tensors["features"],
    )
    gh, gw = grid
    # Lumen's rows are (t, py, px, c); the reference flattens its kernel as (c, t, py, px).
    t, p, c = cfg.temporal_patch_size, cfg.patch_size, cfg.in_channels
    px = (
        patches.reshape(-1, t, p, p, c)
        .transpose(0, 4, 1, 2, 3)
        .reshape(patches.shape[0], -1)
    )
    grid_thw = mx.array([[1, gh, gw]], dtype=mx.int32)
    print(f"grid {gh}x{gw}, {ours.shape[0]} tokens, features width {ours.shape[1]}")

    out = {}
    for name, dtype in (("float32", mx.float32), ("bfloat16", mx.bfloat16)):
        feats, deepstack = model(px.astype(dtype), grid_thw)
        assert not deepstack, "deepstack must be empty"
        mx.eval(feats)
        out[name] = feats.astype(mx.float32)
    print("lumen (bf16) vs reference float32 :", stats(ours, out["float32"]))
    print("lumen (bf16) vs reference bfloat16:", stats(ours, out["bfloat16"]))
    print("reference bf16 vs reference f32   :", stats(out["bfloat16"], out["float32"]))


if __name__ == "__main__":
    main()
