//! The two tensor layouts an `inkling2_loop` checkpoint comes in, and the reading of the second.
//!
//! The loader asks for tensors by the names oMLX's conversion gives them: `model.layers.N.attn.in_proj`
//! (q, k, v, r, gate and sink rows in one projection), `mlp.experts.w13` (gate and up rows
//! interleaved), `loop_down`, `attn_conv`. A checkpoint converted with mlx-vlm keeps them apart and
//! names them as that package's model does: `language_model.model.layers.N.self_attn.q_proj`,
//! `mlp.switch_mlp.gate_proj`, `controllers.attn.down_weight`, `attn_sconv.conv.weight`. It is the
//! same model with the same quantization recipe, so reading it takes no new compute, only new
//! names and the joins the loader already expects:
//!
//! | here                                  | mlx-vlm                                                                |
//! |---------------------------------------|------------------------------------------------------------------------|
//! | `attn.in_proj` / `attn.{q,k,v}_proj`  | `self_attn.*_proj` rows joined, `sink_proj` and `*_sconv.weight_proj` quantized like them |
//! | `mlp.experts.w13`                     | `switch_mlp.gate_proj` and `up_proj`, rows interleaved                 |
//! | `...global_scale`                     | `...weight_scale_2` times `6 * 448` (the loader divides it again)      |
//! | `loop_down`, `loop_gain_forget`       | the four `controllers.*` (attn, k, v, mlp)                             |
//! | `loop_message.query`                  | row `layer - core_start` of `message_queries`                          |
//! | `vision_tower.backbone.layers.N.*`    | `vision_tower.layers.N.*`, 8-bit linears dequantized to bf16           |
//!
//! Every correspondence was checked against a native checkpoint of the same model: the loop
//! controllers and message queries are equal bit for bit, and every other text tensor has the shape
//! the loader checks. A checkpoint in the native layout passes through untouched.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::{Array, Dtype};
use serde_json::{Value, json};

use super::model::NVFP4_DENOMINATOR;
use super::ops::scalar;
use super::quant::{QuantMode, QuantSpec, QuantTable};
use super::text_config::TextArgs;
use crate::native_quant::{MODE_AFFINE, dequantize_with_mode, quantize_with_mode};
use crate::qwen3_5_moe::NativeWeights;

/// A tensor only a checkpoint in the native layout has.
const NATIVE_MARK: &str = "model.embed.weight";
/// A tensor only a checkpoint in the mlx-vlm layout has.
const MLX_VLM_MARK: &str = "language_model.model.embed_tokens.weight";
/// The loop controllers, in the order the loader stacks them.
const CONTROLLERS: [&str; 4] = ["attn", "k", "v", "mlp"];

/// What the text loader reads: the tensors under the names it asks for, and the `quantization`
/// block that describes them under the same names.
pub(super) struct TextCheckpoint {
    pub weights: NativeWeights,
    pub quant_block: BTreeMap<String, Value>,
}

/// Opens the text part of the checkpoint in `dir`, whichever layout it has. Runs on the loading
/// thread: the translated tensors are evaluated here, a layer at a time, so the file-backed
/// sources are not kept alive behind a graph.
pub(super) fn open_text(dir: &Path, args: &TextArgs) -> Result<TextCheckpoint> {
    let block = quantization_block(dir)?;
    let weights = NativeWeights::load_dir(dir)?;
    if weights.get(NATIVE_MARK).is_some() {
        return Ok(TextCheckpoint {
            weights,
            quant_block: block,
        });
    }
    ensure!(
        weights.get(MLX_VLM_MARK).is_some(),
        "{} has neither `{NATIVE_MARK}` nor `{MLX_VLM_MARK}`: not a layout this loader reads",
        dir.display()
    );
    let table = QuantTable::from_block(&block)?;
    let (tensors, quant_block) =
        translate_text(&weights, args, &table, &block).context("read the mlx-vlm layout")?;
    Ok(TextCheckpoint {
        weights: NativeWeights::from_tensors(tensors),
        quant_block,
    })
}

/// Opens the tensors of the vision tower in `dir` under the names the tower asks for, whichever
/// layout the checkpoint has. The tower's linears of an mlx-vlm checkpoint are 8-bit: they are
/// dequantized here to the dense bf16 the tower reads, as large as the native checkpoint's.
pub(super) fn open_vision(dir: &Path) -> Result<NativeWeights> {
    let weights = NativeWeights::load_dir(dir)?;
    if weights.get(MLX_VLM_MARK).is_none() {
        return Ok(weights);
    }
    let table = QuantTable::from_block(&quantization_block(dir)?)?;
    let tensors = translate_vision(&weights, &table).context("read the mlx-vlm vision tower")?;
    Ok(NativeWeights::from_tensors(tensors))
}

fn quantization_block(dir: &Path) -> Result<BTreeMap<String, Value>> {
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("config.json")).context("read config.json")?,
    )?;
    let block = config
        .get("quantization")
        .and_then(Value::as_object)
        .context("config.json has no quantization block")?;
    Ok(block.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}

fn spec_json(spec: QuantSpec) -> Value {
    json!({"bits": spec.bits, "group_size": spec.group_size, "mode": spec.mode.name()})
}

/// One quantized projection of the source: its packed weight, group scales and, for affine, the
/// group biases; an NVFP4 expert projection also carries its per-expert outer scale.
struct QProj {
    weight: Array,
    scales: Array,
    biases: Option<Array>,
    outer_scale: Option<Array>,
    spec: QuantSpec,
}

struct Translate<'a> {
    src: &'a NativeWeights,
    table: &'a QuantTable,
    out: HashMap<String, Array>,
    block: BTreeMap<String, Value>,
    /// Arrays made since the last [`Self::flush`].
    pending: Vec<Array>,
}

impl<'a> Translate<'a> {
    fn new(
        src: &'a NativeWeights,
        table: &'a QuantTable,
        default: &BTreeMap<String, Value>,
    ) -> Self {
        let block = ["bits", "group_size", "mode"]
            .into_iter()
            .filter_map(|k| default.get(k).map(|v| (k.to_string(), v.clone())))
            .collect();
        Self {
            src,
            table,
            out: HashMap::new(),
            block,
            pending: Vec::new(),
        }
    }

    fn get(&self, name: &str) -> Result<Array> {
        Ok(self.src.require(name)?.clone())
    }

    fn put(&mut self, name: impl Into<String>, array: Array) {
        self.pending.push(array.clone());
        self.out.insert(name.into(), array);
    }

    /// `name` of the source, under `to`.
    fn copy(&mut self, from: &str, to: impl Into<String>) -> Result<()> {
        let a = self.get(from)?;
        self.put(to, a);
        Ok(())
    }

    /// A vector as the one-row matrix the loader reads (`[n]` becomes `[1, n]`); a matrix stays.
    fn copy_rows(&mut self, from: &str, to: impl Into<String>) -> Result<()> {
        let a = self.get(from)?;
        let a = match a.shape() {
            [n] => mlx_rs::ops::reshape(&a, &[1, *n])?,
            _ => a,
        };
        self.put(to, a);
        Ok(())
    }

    /// A short convolution `[channels, taps, 1]` as `[channels, taps]`.
    fn copy_conv(&mut self, from: &str, to: impl Into<String>) -> Result<()> {
        let a = self.get(from)?;
        let a = match a.shape() {
            [c, k, 1] => mlx_rs::ops::reshape(&a, &[*c, *k])?,
            other => bail!("{from}: shape {other:?}, expected [channels, taps, 1]"),
        };
        self.put(to, a);
        Ok(())
    }

    fn qproj(&self, module: &str) -> Result<QProj> {
        let spec = self.table.resolve(module);
        let weight = self.get(&format!("{module}.weight"))?;
        let scales = self.get(&format!("{module}.scales"))?;
        let (biases, outer_scale) = match spec.mode {
            QuantMode::Affine => (Some(self.get(&format!("{module}.biases"))?), None),
            QuantMode::Nvfp4 => (None, Some(self.get(&format!("{module}.weight_scale_2"))?)),
        };
        Ok(QProj {
            weight,
            scales,
            biases,
            outer_scale,
            spec,
        })
    }

    /// Rows of several affine projections joined in order, then `extra` (a dense matrix the source
    /// keeps unquantized) quantized as they are and appended.
    fn join_rows(&self, parts: &[QProj], extra: Option<&Array>) -> Result<QProj> {
        let spec = parts[0].spec;
        ensure!(
            spec.mode == QuantMode::Affine,
            "attention projections are affine-quantized, the config says {}",
            spec.mode.name()
        );
        ensure!(
            parts.iter().all(|p| p.spec == spec),
            "the projections of one fused matrix are quantized differently"
        );
        let (mut weights, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
        for part in parts {
            weights.push(part.weight.clone());
            scales.push(part.scales.clone());
            biases.push(
                part.biases
                    .clone()
                    .context("an affine projection without biases")?,
            );
        }
        if let Some(dense) = extra {
            let (w, s, b) =
                quantize_with_mode(dense, spec.group_size as i32, spec.bits as i32, MODE_AFFINE)?;
            weights.push(w);
            scales.push(s);
            biases.push(b.context("quantizing the extra rows gave no biases")?);
        }
        let join = |items: &[Array]| -> Result<Array> {
            let refs: Vec<&Array> = items.iter().collect();
            Ok(mlx_rs::ops::concatenate_axis(&refs, 0)?)
        };
        Ok(QProj {
            weight: join(&weights)?,
            scales: join(&scales)?,
            biases: Some(join(&biases)?),
            outer_scale: None,
            spec,
        })
    }

    /// Gate and up experts as the loader's one `w13`: the rows of the two interleaved, gate row
    /// first. Both halves carry the same outer scale (checked), which stays one per expert.
    fn join_experts(&self, gate: QProj, up: QProj) -> Result<QProj> {
        ensure!(
            gate.spec == up.spec,
            "the gate and up experts are quantized differently"
        );
        let outer_scale = match (&gate.outer_scale, &up.outer_scale) {
            (Some(g), Some(u)) => {
                same_values(g, u).context("gate and up experts have different outer scales")?;
                Some(g.clone())
            }
            (None, None) => None,
            _ => bail!("only one of the gate and up experts has an outer scale"),
        };
        let biases = match (&gate.biases, &up.biases) {
            (Some(g), Some(u)) => Some(interleave_rows(g, u)?),
            (None, None) => None,
            _ => bail!("only one of the gate and up experts has biases"),
        };
        Ok(QProj {
            weight: interleave_rows(&gate.weight, &up.weight)?,
            scales: interleave_rows(&gate.scales, &up.scales)?,
            biases,
            outer_scale,
            spec: gate.spec,
        })
    }

    /// Stores a projection under the loader's names and its spec in the block.
    fn put_proj(&mut self, module: &str, proj: QProj) -> Result<()> {
        self.put(format!("{module}.weight"), proj.weight);
        self.put(format!("{module}.scales"), proj.scales);
        if let Some(biases) = proj.biases {
            self.put(format!("{module}.biases"), biases);
        }
        if let Some(outer) = proj.outer_scale {
            // The loader multiplies `global_scale` by 1 / (6 * 448); the source stores the product.
            let global =
                mlx_rs::ops::multiply(outer.as_dtype(Dtype::Float32)?, scalar(NVFP4_DENOMINATOR))?;
            self.put(format!("{module}.global_scale"), global);
        }
        self.block.insert(module.to_string(), spec_json(proj.spec));
        Ok(())
    }

    /// Evaluates what was made since the last call, on this thread, and lets go of the graph.
    fn flush(&mut self) -> Result<()> {
        for batch in self.pending.chunks(256) {
            mlx_rs::transforms::eval(batch.iter())?;
        }
        self.pending.clear();
        Ok(())
    }
}

/// Rows of `a` and `b` (`[..., rows, x]`) interleaved: `a0, b0, a1, b1, ...`.
fn interleave_rows(a: &Array, b: &Array) -> Result<Array> {
    ensure!(a.shape() == b.shape(), "interleaved halves differ in shape");
    let shape = a.shape();
    ensure!(shape.len() >= 2, "interleaving needs rows");
    let rows_axis = shape.len() as i32 - 2;
    let stacked = mlx_rs::ops::stack_axis(&[a, b], rows_axis + 1)?;
    let mut joined = shape.to_vec();
    joined[rows_axis as usize] *= 2;
    Ok(mlx_rs::ops::reshape(&stacked, &joined)?)
}

/// Whether two small float32 tensors hold the same values.
fn same_values(a: &Array, b: &Array) -> Result<()> {
    ensure!(a.shape() == b.shape(), "shapes differ");
    let (a, b) = (a.as_dtype(Dtype::Float32)?, b.as_dtype(Dtype::Float32)?);
    mlx_rs::transforms::eval([&a, &b])?;
    ensure!(a.as_slice::<f32>() == b.as_slice::<f32>(), "values differ");
    Ok(())
}

fn translate_text(
    src: &NativeWeights,
    args: &TextArgs,
    table: &QuantTable,
    default: &BTreeMap<String, Value>,
) -> Result<(HashMap<String, Array>, BTreeMap<String, Value>)> {
    let mut t = Translate::new(src, table, default);
    let lm = "language_model.model.";

    let embed = t.qproj(&format!("{lm}embed_tokens"))?;
    ensure!(
        embed.spec.mode == QuantMode::Affine,
        "the embedding is affine-quantized, the config says {}",
        embed.spec.mode.name()
    );
    t.put_proj("model.embed", embed)?;
    t.copy(&format!("{lm}embed_norm.weight"), "model.embed_norm.weight")?;
    t.copy(&format!("{lm}norm.weight"), "model.norm.weight")?;
    t.copy_rows(&format!("{lm}final_input.query"), "model.final_input.query")?;
    let head = t.qproj("language_model.lm_head")?;
    t.put_proj("lm_head", head)?;
    t.flush()?;

    // The message queries of the loop's layers, one row of four per layer.
    let messages = t.get(&format!("{lm}message_queries"))?;

    for layer in 0..args.num_hidden_layers {
        translate_layer(&mut t, args, layer, &messages)
            .with_context(|| format!("layer {layer}"))?;
        t.flush()?;
    }
    Ok((t.out, t.block))
}

fn translate_layer(
    t: &mut Translate<'_>,
    args: &TextArgs,
    layer: usize,
    messages: &Array,
) -> Result<()> {
    let sliding = args.is_sliding(layer);
    let p = format!("language_model.model.layers.{layer}.");
    let o = format!("model.layers.{layer}.");

    if sliding {
        t.copy(
            &format!("{p}input_layernorm.weight"),
            format!("{o}attn_norm.weight"),
        )?;
    } else {
        for x in ["q", "k", "v"] {
            t.copy(
                &format!("{p}{x}_input_layernorm.weight"),
                format!("{o}{x}_input_norm.weight"),
            )?;
        }
    }
    t.copy(
        &format!("{p}post_attention_layernorm.weight"),
        format!("{o}mlp_norm.weight"),
    )?;
    if layer > 0 {
        t.copy_rows(
            &format!("{p}attention_input.query"),
            format!("{o}attn_input.query"),
        )?;
    }
    t.copy_rows(
        &format!("{p}mlp_input.query"),
        format!("{o}mlp_input.query"),
    )?;
    t.copy_conv(
        &format!("{p}attn_sconv.conv.weight"),
        format!("{o}attn_conv"),
    )?;
    t.copy_conv(&format!("{p}mlp_sconv.conv.weight"), format!("{o}mlp_conv"))?;

    // Attention.
    let a = format!("{p}self_attn.");
    let ao = format!("{o}attn.");
    t.copy(&format!("{a}q_scale"), format!("{ao}q_scale"))?;
    t.copy(&format!("{a}rel_scale"), format!("{ao}r_scale"))?;
    t.copy(&format!("{a}rel_proj"), format!("{ao}rel_proj"))?;
    let out_proj = t.qproj(&format!("{a}o_proj"))?;
    t.put_proj(&format!("{ao}o_proj"), out_proj)?;
    let sink = t.get(&format!("{a}sink_proj.weight"))?;
    let part = |t: &Translate<'_>, name: &str| t.qproj(&format!("{a}{name}"));
    if sliding {
        let parts = [
            part(t, "q_proj")?,
            part(t, "k_proj")?,
            part(t, "v_proj")?,
            part(t, "r_proj")?,
            part(t, "gate_proj")?,
        ];
        let fused = t.join_rows(&parts, Some(&sink))?;
        t.put_proj(&format!("{ao}in_proj"), fused)?;
        t.copy_conv(&format!("{a}k_sconv.conv.weight"), format!("{ao}k_conv"))?;
        t.copy_conv(&format!("{a}v_sconv.conv.weight"), format!("{ao}v_conv"))?;
    } else {
        let parts = [
            part(t, "q_proj")?,
            part(t, "r_proj")?,
            part(t, "gate_proj")?,
        ];
        let fused = t.join_rows(&parts, Some(&sink))?;
        t.put_proj(&format!("{ao}q_proj"), fused)?;
        for x in ["k", "v"] {
            // The dynamic convolution's weights ride along as extra rows of the k and v projections.
            let weight_proj = t.get(&format!("{a}{x}_sconv.weight_proj.weight"))?;
            let fused = t.join_rows(&[part(t, &format!("{x}_proj"))?], Some(&weight_proj))?;
            t.put_proj(&format!("{ao}{x}_proj"), fused)?;
            t.copy(
                &format!("{a}{x}_sconv.static_weight"),
                format!("{ao}{x}_static"),
            )?;
        }
    }

    // The experts.
    let m = format!("{p}mlp.");
    t.copy(&format!("{m}gate_weight"), format!("{o}mlp.router_weight"))?;
    t.copy(
        &format!("{m}e_score_correction_bias"),
        format!("{o}mlp.router_bias"),
    )?;
    let gate = t.qproj(&format!("{m}switch_mlp.gate_proj"))?;
    let up = t.qproj(&format!("{m}switch_mlp.up_proj"))?;
    let down = t.qproj(&format!("{m}switch_mlp.down_proj"))?;
    let w13 = t.join_experts(gate, up)?;
    t.put_proj(&format!("{o}mlp.experts.w13"), w13)?;
    t.put_proj(&format!("{o}mlp.experts.w2"), down)?;

    // The loop's controllers and message queries.
    if args.in_core(layer) {
        let (mut down, mut gain_forget) = (Vec::new(), Vec::new());
        for c in CONTROLLERS {
            let w = |leaf: &str| t.get(&format!("{p}controllers.{c}.{leaf}_weight"));
            let (d, forget, gain) = (w("down")?, w("forget")?, w("gain")?);
            let (rank, two_h) = match d.shape() {
                [rank, two_h] => (*rank, *two_h),
                other => bail!("controllers.{c}.down_weight has shape {other:?}"),
            };
            let down_t = mlx_rs::ops::transpose_axes(&d, &[1, 0])?;
            down.push(
                mlx_rs::ops::reshape(&down_t, &[2, two_h / 2, rank])?.as_dtype(Dtype::Float32)?,
            );
            let gain_t = mlx_rs::ops::transpose_axes(&gain, &[1, 0])?;
            let forget_t = mlx_rs::ops::transpose_axes(&forget, &[1, 0])?;
            gain_forget.push(
                mlx_rs::ops::concatenate_axis(&[&gain_t, &forget_t], 1)?
                    .as_dtype(Dtype::Float32)?,
            );
        }
        let stack = |items: &[Array]| -> Result<Array> {
            let refs: Vec<&Array> = items.iter().collect();
            Ok(mlx_rs::ops::stack_axis(&refs, 0)?)
        };
        t.put(format!("{o}loop_down"), stack(&down)?);
        t.put(format!("{o}loop_gain_forget"), stack(&gain_forget)?);
        let row = (layer - args.loop_config.core_start) as i32;
        let query = messages
            .try_index(row)
            .map_err(|e| anyhow!("message_queries[{row}]: {e}"))?;
        t.put(
            format!("{o}loop_message.query"),
            query.as_dtype(Dtype::Float32)?,
        );
    }
    Ok(())
}

/// The name the tower asks for of a tensor of the mlx-vlm layout: the encoder sits under
/// `backbone`, its norms and layer scales are named after the reference's `ln_*` and `ls_*`.
fn vision_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("vision_tower.layers.") {
        let rest = rest
            .replace(".layernorm_before.", ".ln_1.")
            .replace(".layernorm_after.", ".ln_2.")
            .replace(".lambda_1", ".ls_1.gamma")
            .replace(".lambda_2", ".ls_2.gamma")
            .replace(".mlp.fc1.", ".mlp.c_fc.")
            .replace(".mlp.fc2.", ".mlp.c_proj.");
        return format!("vision_tower.backbone.layers.{rest}");
    }
    if let Some(rest) = name.strip_prefix("vision_tower.embeddings.") {
        return format!("vision_tower.backbone.embeddings.{rest}");
    }
    if let Some(rest) = name.strip_prefix("vision_tower.pre_layernorm.") {
        return format!("vision_tower.backbone.ln_pre.{rest}");
    }
    name.to_string()
}

/// Maps the vision tower's names, and dequantizes its quantized linears to bf16.
fn translate_vision(src: &NativeWeights, table: &QuantTable) -> Result<HashMap<String, Array>> {
    let mut out = HashMap::new();
    for (name, array) in src.tensors() {
        if !name.starts_with("vision_tower.") {
            continue;
        }
        let (stem, leaf) = name.rsplit_once('.').unwrap_or((name.as_str(), ""));
        // `scales` and `biases` belong to the `weight` they quantize (the `bias` of a linear stays).
        if matches!(leaf, "scales" | "biases") {
            continue;
        }
        let value = if leaf == "weight" && src.get(&format!("{stem}.scales")).is_some() {
            let spec = table.resolve(stem);
            ensure!(
                spec.mode == QuantMode::Affine,
                "{stem}: the vision tower is affine-quantized, the config says {}",
                spec.mode.name()
            );
            dequantize_with_mode(
                array,
                src.require(&format!("{stem}.scales"))?,
                Some(src.require(&format!("{stem}.biases"))?),
                spec.group_size as i32,
                spec.bits as i32,
                MODE_AFFINE,
            )?
        } else {
            array.clone()
        };
        out.insert(vision_name(name), value);
    }
    ensure!(
        !out.is_empty(),
        "the checkpoint has no vision tower tensors"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2::model::{Inkling2Model, LoadOptions};
    use crate::inkling2::tests::{compare, fixture_dir, host_f32};
    use mlx_rs::ops::indexing::{TryIndexOp, take_axis};

    /// Every bit of `a`, widened to u32 (the dtype tells how).
    fn bits(a: &Array) -> Vec<u32> {
        a.eval().unwrap();
        match a.dtype() {
            Dtype::Uint32 => a.as_slice::<u32>().to_vec(),
            Dtype::Uint8 => a.as_slice::<u8>().iter().map(|&b| u32::from(b)).collect(),
            Dtype::Float32 => a.as_slice::<f32>().iter().map(|x| x.to_bits()).collect(),
            other => panic!("bits of {other:?}"),
        }
    }

    fn rows(a: &Array, lo: i32, hi: i32) -> Array {
        a.try_index((lo..hi, ..)).unwrap()
    }

    /// The replica's tensors as an mlx-vlm conversion writes them: the inverse of
    /// [`translate_text`], written out the long way so a mistake in one is not repeated in the other.
    struct Vlm<'a> {
        native: &'a HashMap<String, Array>,
        table: QuantTable,
        out: HashMap<String, Array>,
        block: BTreeMap<String, Value>,
    }

    impl<'a> Vlm<'a> {
        fn new(native: &'a HashMap<String, Array>, block: &BTreeMap<String, Value>) -> Self {
            Self {
                native,
                table: QuantTable::from_block(block).unwrap(),
                out: HashMap::new(),
                // What the 16 GB build's config says by default.
                block: BTreeMap::from([
                    ("bits".to_string(), json!(4)),
                    ("group_size".to_string(), json!(16)),
                    ("mode".to_string(), json!("nvfp4")),
                ]),
            }
        }

        fn n(&self, name: &str) -> Array {
            self.native[name].clone()
        }

        fn put(&mut self, name: &str, a: Array) {
            self.out.insert(name.to_string(), a);
        }

        fn reshaped(&mut self, from: &str, to: &str, shape: &[i32]) {
            let a = mlx_rs::ops::reshape(self.n(from), shape).unwrap();
            self.put(to, a);
        }

        fn same(&mut self, from: &str, to: &str) {
            let a = self.n(from);
            self.put(to, a);
        }

        /// The pieces of a quantized module `from` that exist, under the module name `to`, cut to
        /// `lo..hi` rows when given.
        fn module(&mut self, from: &str, to: &str, cut: Option<(i32, i32)>) {
            for leaf in ["weight", "scales", "biases"] {
                if let Some(a) = self.native.get(&format!("{from}.{leaf}")) {
                    let a = cut.map_or_else(|| a.clone(), |(lo, hi)| rows(a, lo, hi));
                    self.out.insert(format!("{to}.{leaf}"), a);
                }
            }
            self.block
                .insert(to.to_string(), spec_json(self.table.resolve(from)));
        }

        /// Rows `lo..hi` of an affine module as the dense matrix mlx-vlm keeps unquantized.
        fn dense(&mut self, from: &str, to: &str, lo: i32, hi: i32) {
            let spec = self.table.resolve(from);
            let part = |leaf: &str| rows(&self.native[&format!("{from}.{leaf}")], lo, hi);
            let dense = dequantize_with_mode(
                &part("weight"),
                &part("scales"),
                Some(&part("biases")),
                spec.group_size as i32,
                spec.bits as i32,
                MODE_AFFINE,
            )
            .unwrap();
            self.put(&format!("{to}.weight"), dense);
        }

        /// The gate (even rows) and up (odd rows) of a `w13`, each as an expert module of its own.
        fn gate_up(&mut self, from: &str, to: &str) {
            let spec = self.table.resolve(from);
            for leaf in ["weight", "scales", "biases"] {
                let Some(a) = self.native.get(&format!("{from}.{leaf}")) else {
                    continue;
                };
                let [e, rows2, x] = a.shape() else {
                    panic!("{from}.{leaf}: {:?}", a.shape())
                };
                let split = mlx_rs::ops::reshape(a, &[*e, rows2 / 2, 2, *x]).unwrap();
                for (which, name) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                    let part = take_axis(&split, Array::from_int(which as i32), 2).unwrap();
                    self.out.insert(format!("{to}.{name}.{leaf}"), part);
                }
            }
            if let Some(g) = self.native.get(&format!("{from}.global_scale")) {
                let scale = mlx_rs::ops::divide(g, scalar(NVFP4_DENOMINATOR)).unwrap();
                for name in ["gate_proj", "up_proj"] {
                    self.out
                        .insert(format!("{to}.{name}.weight_scale_2"), scale.clone());
                }
            }
            for name in ["gate_proj", "up_proj"] {
                self.block.insert(format!("{to}.{name}"), spec_json(spec));
            }
        }

        fn down(&mut self, from: &str, to: &str) {
            self.module(from, to, None);
            if let Some(g) = self.native.get(&format!("{from}.global_scale")) {
                let scale = mlx_rs::ops::divide(g, scalar(NVFP4_DENOMINATOR)).unwrap();
                self.put(&format!("{to}.weight_scale_2"), scale);
            }
        }

        fn layer(&mut self, args: &TextArgs, layer: usize) {
            let (o, p) = (
                format!("model.layers.{layer}."),
                format!("language_model.model.layers.{layer}."),
            );
            let sliding = args.is_sliding(layer);
            let (h, taps) = (args.hidden_size as i32, args.sconv_kernel_size as i32);
            let dims = args.dims(sliding);
            let (nh, nkv, hd) = (
                dims.heads as i32,
                dims.kv_heads as i32,
                dims.head_dim as i32,
            );
            let (dq, dkv, dr) = (nh * hd, nkv * hd, nh * args.d_rel as i32);

            if sliding {
                self.same(
                    &format!("{o}attn_norm.weight"),
                    &format!("{p}input_layernorm.weight"),
                );
            } else {
                for x in ["q", "k", "v"] {
                    self.same(
                        &format!("{o}{x}_input_norm.weight"),
                        &format!("{p}{x}_input_layernorm.weight"),
                    );
                }
            }
            self.same(
                &format!("{o}mlp_norm.weight"),
                &format!("{p}post_attention_layernorm.weight"),
            );
            if layer > 0 {
                let n = self.n(&format!("{o}attn_input.query"));
                let shape: Vec<i32> = if sliding { vec![h] } else { n.shape().to_vec() };
                self.reshaped(
                    &format!("{o}attn_input.query"),
                    &format!("{p}attention_input.query"),
                    &shape,
                );
            }
            self.reshaped(
                &format!("{o}mlp_input.query"),
                &format!("{p}mlp_input.query"),
                &[h],
            );
            self.reshaped(
                &format!("{o}attn_conv"),
                &format!("{p}attn_sconv.conv.weight"),
                &[h, taps, 1],
            );
            self.reshaped(
                &format!("{o}mlp_conv"),
                &format!("{p}mlp_sconv.conv.weight"),
                &[h, taps, 1],
            );

            let (a, ao) = (format!("{p}self_attn."), format!("{o}attn."));
            self.same(&format!("{ao}q_scale"), &format!("{a}q_scale"));
            self.same(&format!("{ao}r_scale"), &format!("{a}rel_scale"));
            self.same(&format!("{ao}rel_proj"), &format!("{a}rel_proj"));
            self.module(&format!("{ao}o_proj"), &format!("{a}o_proj"), None);
            if sliding {
                let from = format!("{ao}in_proj");
                let cuts = [
                    ("q_proj", 0, dq),
                    ("k_proj", dq, dq + dkv),
                    ("v_proj", dq + dkv, dq + 2 * dkv),
                    ("r_proj", dq + 2 * dkv, dq + 2 * dkv + dr),
                    ("gate_proj", dq + 2 * dkv + dr, 2 * dq + 2 * dkv + dr),
                ];
                for (name, lo, hi) in cuts {
                    self.module(&from, &format!("{a}{name}"), Some((lo, hi)));
                }
                let total = 2 * dq + 2 * dkv + dr + nh;
                self.dense(&from, &format!("{a}sink_proj"), total - nh, total);
                for x in ["k", "v"] {
                    self.reshaped(
                        &format!("{ao}{x}_conv"),
                        &format!("{a}{x}_sconv.conv.weight"),
                        &[dkv, taps, 1],
                    );
                }
            } else {
                let from = format!("{ao}q_proj");
                for (name, lo, hi) in [
                    ("q_proj", 0, dq),
                    ("r_proj", dq, dq + dr),
                    ("gate_proj", dq + dr, 2 * dq + dr),
                ] {
                    self.module(&from, &format!("{a}{name}"), Some((lo, hi)));
                }
                let total = 2 * dq + dr + nh;
                self.dense(&from, &format!("{a}sink_proj"), total - nh, total);
                for x in ["k", "v"] {
                    let from = format!("{ao}{x}_proj");
                    self.module(&from, &format!("{a}{x}_proj"), Some((0, dkv)));
                    self.dense(
                        &from,
                        &format!("{a}{x}_sconv.weight_proj"),
                        dkv,
                        dkv + nkv * taps,
                    );
                    self.same(
                        &format!("{ao}{x}_static"),
                        &format!("{a}{x}_sconv.static_weight"),
                    );
                }
            }

            let (m, mo) = (format!("{p}mlp."), format!("{o}mlp."));
            self.same(&format!("{mo}router_weight"), &format!("{m}gate_weight"));
            self.same(
                &format!("{mo}router_bias"),
                &format!("{m}e_score_correction_bias"),
            );
            self.gate_up(&format!("{mo}experts.w13"), &format!("{m}switch_mlp"));
            self.down(
                &format!("{mo}experts.w2"),
                &format!("{m}switch_mlp.down_proj"),
            );

            if args.in_core(layer) {
                let rank = args.loop_config.gate_rank as i32;
                let down = self.n(&format!("{o}loop_down"));
                let gain_forget = self.n(&format!("{o}loop_gain_forget"));
                for (c, name) in CONTROLLERS.into_iter().enumerate() {
                    let c = c as i32;
                    let one = |a: &Array| take_axis(a, Array::from_int(c), 0).unwrap();
                    // [2, h, rank] -> [2h, rank] -> [rank, 2h]
                    let d = mlx_rs::ops::reshape(one(&down), &[2 * h, rank]).unwrap();
                    self.put(
                        &format!("{p}controllers.{name}.down_weight"),
                        mlx_rs::ops::transpose_axes(&d, &[1, 0]).unwrap(),
                    );
                    let gf = one(&gain_forget);
                    for (leaf, lo) in [("gain", 0), ("forget", h)] {
                        let half = gf.try_index((.., lo..lo + h)).unwrap();
                        self.put(
                            &format!("{p}controllers.{name}.{leaf}_weight"),
                            mlx_rs::ops::transpose_axes(&half, &[1, 0]).unwrap(),
                        );
                    }
                }
            }
        }

        fn all(mut self, args: &TextArgs) -> (HashMap<String, Array>, BTreeMap<String, Value>) {
            let (h, lm) = (args.hidden_size as i32, "language_model.model.");
            self.module("model.embed", &format!("{lm}embed_tokens"), None);
            self.same("model.embed_norm.weight", &format!("{lm}embed_norm.weight"));
            self.same("model.norm.weight", &format!("{lm}norm.weight"));
            self.reshaped(
                "model.final_input.query",
                &format!("{lm}final_input.query"),
                &[h],
            );
            self.module("lm_head", "language_model.lm_head", None);
            for layer in 0..args.num_hidden_layers {
                self.layer(args, layer);
            }
            let queries: Vec<Array> = args
                .core()
                .map(|l| self.n(&format!("model.layers.{l}.loop_message.query")))
                .collect();
            let refs: Vec<&Array> = queries.iter().collect();
            self.put(
                &format!("{lm}message_queries"),
                mlx_rs::ops::stack_axis(&refs, 0).unwrap(),
            );
            (self.out, self.block)
        }
    }

    /// The replica's checkpoint directory rewritten in the mlx-vlm layout, with the same replica in
    /// the native layout alongside.
    ///
    /// The rows the source keeps dense are the rows of a quantization that took the dense matrix's
    /// minimum and maximum of every group: those are the rows that quantize back to themselves, so
    /// the native copy has them that way (the replica's own codes were drawn at random, and a
    /// random code is not the code of its own dequantized value).
    struct Written {
        dir: tempfile::TempDir,
        native_dir: tempfile::TempDir,
        native: HashMap<String, Array>,
        native_block: BTreeMap<String, Value>,
        args: TextArgs,
    }

    fn written(
        edit: impl FnOnce(&mut HashMap<String, Array>, &mut BTreeMap<String, Value>),
    ) -> Written {
        let fixture = fixture_dir();
        let mut native = Array::load_safetensors(fixture.join("model.safetensors")).unwrap();
        let config: Value =
            serde_json::from_str(&std::fs::read_to_string(fixture.join("config.json")).unwrap())
                .unwrap();
        let native_block: BTreeMap<String, Value> = config["quantization"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let args = TextArgs::load(&fixture).unwrap();
        for layer in 0..args.num_hidden_layers {
            let modules: &[&str] = if args.is_sliding(layer) {
                &["in_proj"]
            } else {
                &["q_proj", "k_proj", "v_proj"]
            };
            for module in modules {
                let name = format!("model.layers.{layer}.attn.{module}");
                let extra = requantized_rows(&name, &args).unwrap();
                let total = native[&format!("{name}.weight")].shape()[0];
                let part =
                    |leaf: &str| rows(&native[&format!("{name}.{leaf}")], total - extra, total);
                let dense = dequantize_with_mode(
                    &part("weight"),
                    &part("scales"),
                    Some(&part("biases")),
                    64,
                    8,
                    MODE_AFFINE,
                )
                .unwrap();
                let (w, s, b) = quantize_with_mode(&dense, 64, 8, MODE_AFFINE).unwrap();
                for (leaf, tail) in [("weight", w), ("scales", s), ("biases", b.unwrap())] {
                    let key = format!("{name}.{leaf}");
                    let head = rows(&native[&key], 0, total - extra);
                    let both = mlx_rs::ops::concatenate_axis(&[&head, &tail], 0).unwrap();
                    native.insert(key, both);
                }
            }
        }
        let (mut tensors, mut block) = Vlm::new(&native, &native_block).all(&args);
        edit(&mut tensors, &mut block);
        let dir = tempfile::tempdir().unwrap();
        for a in tensors.values().chain(native.values()) {
            a.eval().unwrap();
        }
        Array::save_safetensors(&tensors, None, dir.path().join("model.safetensors")).unwrap();
        let native_dir = tempfile::tempdir().unwrap();
        Array::save_safetensors(&native, None, native_dir.path().join("model.safetensors"))
            .unwrap();
        std::fs::write(native_dir.path().join("config.json"), config.to_string()).unwrap();
        let mut config = config;
        config["quantization"] = Value::Object(block.into_iter().collect());
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        Written {
            dir,
            native_dir,
            native,
            native_block,
            args,
        }
    }

    /// Tensors whose last rows the mlx-vlm layout keeps dense and the loader quantizes again, and
    /// how many rows those are.
    fn requantized_rows(name: &str, args: &TextArgs) -> Option<i32> {
        let layer: usize = name
            .strip_prefix("model.layers.")?
            .split('.')
            .next()?
            .parse()
            .ok()?;
        let dims = args.dims(args.is_sliding(layer));
        let leaf = name.strip_prefix(&format!("model.layers.{layer}.attn."))?;
        let module = leaf.split('.').next()?;
        match module {
            "in_proj" | "q_proj" => Some(dims.heads as i32),
            "k_proj" | "v_proj" => Some((dims.kv_heads * args.sconv_kernel_size) as i32),
            _ => None,
        }
    }

    #[test]
    fn a_replica_in_the_mlx_vlm_layout_is_read_as_the_native_one() {
        let w = written(|_, _| {});
        let got = open_text(w.dir.path(), &w.args).expect("the mlx-vlm layout opens");
        assert_eq!(
            got.weights.tensors().len(),
            w.native.len(),
            "the translation makes exactly the native tensors"
        );
        for (name, want) in &w.native {
            let have = got
                .weights
                .get(name)
                .unwrap_or_else(|| panic!("{name} is not made"));
            assert_eq!(have.shape(), want.shape(), "{name}: shape");
            assert_eq!(have.dtype(), want.dtype(), "{name}: dtype");
            if name.ends_with(".global_scale") {
                let (a, b) = (host_f32(have), host_f32(want));
                let (max_abs, _) = compare(&a, &b, a.len());
                let big = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                assert!(max_abs <= 1e-6 * big, "{name}: {max_abs} of {big}");
                continue;
            }
            // The rows the source kept dense are quantized again here: their codes are the same, and
            // their group scales and biases are the same to the last place or two. Everything else
            // comes through untouched, bit for bit.
            let again = requantized_rows(name, &w.args).is_some()
                && (name.ends_with(".scales") || name.ends_with(".biases"));
            if again {
                let (a, b) = (host_f32(have), host_f32(want));
                let (max_abs, _) = compare(&a, &b, a.len());
                let big = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                assert!(max_abs <= 1e-6 * big, "{name}: {max_abs} of {big}");
            } else {
                assert_eq!(bits(have), bits(want), "{name}: bits");
            }
        }
        for (module, spec) in &w.native_block {
            if spec.is_object() {
                assert_eq!(got.quant_block.get(module), Some(spec), "{module}: spec");
            }
        }
    }

    /// The rows the loader quantizes again mean what they meant: dequantized, they are the dense
    /// rows the source kept, to within a step of the new grid.
    #[test]
    fn the_dense_rows_are_quantized_to_what_they_were() {
        let w = written(|_, _| {});
        let got = open_text(w.dir.path(), &w.args).unwrap();
        let mut worst = 0.0f32;
        for layer in 0..w.args.num_hidden_layers {
            let sliding = w.args.is_sliding(layer);
            let modules: &[&str] = if sliding {
                &["in_proj"]
            } else {
                &["q_proj", "k_proj", "v_proj"]
            };
            for module in modules {
                let name = format!("model.layers.{layer}.attn.{module}");
                let extra = requantized_rows(&name, &w.args).unwrap();
                let total = w.native[&format!("{name}.weight")].shape()[0];
                let dequantized = |source: &dyn Fn(&str) -> Array| {
                    let part =
                        |leaf: &str| rows(&source(&format!("{name}.{leaf}")), total - extra, total);
                    host_f32(
                        &dequantize_with_mode(
                            &part("weight"),
                            &part("scales"),
                            Some(&part("biases")),
                            64,
                            8,
                            MODE_AFFINE,
                        )
                        .unwrap(),
                    )
                };
                let have = dequantized(&|k| got.weights.get(k).unwrap().clone());
                let want = dequantized(&|k| w.native[k].clone());
                let range = want.iter().fold(0.0f32, |m, x| m.max(x.abs())) * 2.0;
                let (max_abs, _) = compare(&have, &want, have.len());
                worst = worst.max(max_abs / range);
                assert!(
                    max_abs <= range / 255.0,
                    "{name}: {max_abs} away on a range of {range}"
                );
            }
        }
        eprintln!("the requantized rows are at most {worst:.3e} of their range from the source");
    }

    #[test]
    fn a_replica_in_the_mlx_vlm_layout_gives_the_logits_of_the_native_one() {
        let w = written(|_, _| {});
        let options = LoadOptions {
            round_loop_mix: false,
        };
        let vlm = Inkling2Model::load(w.dir.path(), options).expect("the mlx-vlm replica loads");
        let native =
            Inkling2Model::load(w.native_dir.path(), options).expect("the native replica loads");
        let ids: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 250).collect();
        let logits = |m: &Inkling2Model| {
            let mut cache = m.make_cache();
            let mut parts = vec![m.forward(&ids[..30], &mut cache, false).unwrap()];
            for t in 30..ids.len() {
                parts.push(m.forward(&ids[t..=t], &mut cache, false).unwrap());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            host_f32(&mlx_rs::ops::concatenate_axis(&refs, 1).unwrap())
        };
        let (a, b) = (logits(&vlm), logits(&native));
        let live: Vec<usize> = (0..a.len()).filter(|i| b[*i].is_finite()).collect();
        let pick = |v: &[f32]| live.iter().map(|&i| v[i]).collect::<Vec<f32>>();
        let (max_abs, min_cos) = compare(&pick(&a), &pick(&b), 250);
        eprintln!(
            "mlx-vlm layout against native: max |diff| {max_abs:.3e}, min cosine {min_cos:.8}"
        );
        assert!(min_cos > 0.999_999, "min cosine {min_cos}");
        assert!(max_abs < 1e-3, "max |diff| {max_abs}");
    }

    #[test]
    fn gate_and_up_experts_with_different_outer_scales_are_refused() {
        let w = written(|tensors, _| {
            let key = "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight_scale_2";
            let doubled = mlx_rs::ops::multiply(&tensors[key], scalar(2.0)).unwrap();
            tensors.insert(key.to_string(), doubled);
        });
        let err = open_text(w.dir.path(), &w.args)
            .err()
            .expect("different outer scales are refused");
        assert!(
            format!("{err:#}").contains("different outer scales"),
            "{err:#}"
        );
    }

    #[test]
    fn projections_of_one_fused_matrix_quantized_differently_are_refused() {
        let w = written(|_, block| {
            block.insert(
                "language_model.model.layers.0.self_attn.k_proj".to_string(),
                json!({"bits": 4, "group_size": 64, "mode": "affine"}),
            );
        });
        let err = open_text(w.dir.path(), &w.args)
            .err()
            .expect("mixed bit widths are refused");
        assert!(
            format!("{err:#}").contains("quantized differently"),
            "{err:#}"
        );
    }

    #[test]
    fn a_directory_of_neither_layout_is_refused_by_name() {
        let w = written(|tensors, _| {
            tensors.remove("language_model.model.embed_tokens.weight");
            tensors.remove("language_model.model.embed_tokens.scales");
            tensors.remove("language_model.model.embed_tokens.biases");
        });
        let err = open_text(w.dir.path(), &w.args)
            .err()
            .expect("an unknown layout is refused");
        assert!(
            format!("{err:#}").contains("not a layout this loader reads"),
            "{err:#}"
        );
    }

    #[test]
    fn interleaving_puts_a_row_of_each_half_in_turn() {
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 3, 2]);
        let b = Array::from_slice(&[-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0], &[1, 3, 2]);
        let joined = interleave_rows(&a, &b).unwrap();
        assert_eq!(joined.shape(), &[1, 6, 2]);
        assert_eq!(
            host_f32(&joined),
            [
                1.0, 2.0, -1.0, -2.0, 3.0, 4.0, -3.0, -4.0, 5.0, 6.0, -5.0, -6.0
            ]
        );
    }

    #[test]
    fn the_vision_names_are_the_towers() {
        for (from, to) in [
            (
                "vision_tower.layers.7.layernorm_before.weight",
                "vision_tower.backbone.layers.7.ln_1.weight",
            ),
            (
                "vision_tower.layers.7.layernorm_after.bias",
                "vision_tower.backbone.layers.7.ln_2.bias",
            ),
            (
                "vision_tower.layers.7.lambda_1",
                "vision_tower.backbone.layers.7.ls_1.gamma",
            ),
            (
                "vision_tower.layers.7.lambda_2",
                "vision_tower.backbone.layers.7.ls_2.gamma",
            ),
            (
                "vision_tower.layers.7.mlp.fc1.weight",
                "vision_tower.backbone.layers.7.mlp.c_fc.weight",
            ),
            (
                "vision_tower.layers.7.mlp.fc2.bias",
                "vision_tower.backbone.layers.7.mlp.c_proj.bias",
            ),
            (
                "vision_tower.layers.7.self_attn.out_proj.weight",
                "vision_tower.backbone.layers.7.self_attn.out_proj.weight",
            ),
            (
                "vision_tower.embeddings.patch_embedding.weight",
                "vision_tower.backbone.embeddings.patch_embedding.weight",
            ),
            (
                "vision_tower.pre_layernorm.bias",
                "vision_tower.backbone.ln_pre.bias",
            ),
            ("vision_tower.proj_in.weight", "vision_tower.proj_in.weight"),
        ] {
            assert_eq!(vision_name(from), to);
        }
    }

    /// A quantized linear of the vision tower comes out dense, close to what was quantized, and the
    /// linear's own `bias` is left alone.
    #[test]
    fn a_quantized_vision_linear_is_dequantized_and_its_bias_kept() {
        let dense: Vec<f32> = (0..4 * 64)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0)
            .collect();
        let dense = Array::from_slice(&dense, &[4, 64]);
        let (packed, scales, biases) = quantize_with_mode(&dense, 64, 8, MODE_AFFINE).unwrap();
        let bias = Array::from_slice(&[0.5f32, 1.5, 2.5, 3.5], &[4]);
        let stem = "vision_tower.layers.0.mlp.fc1";
        let src = NativeWeights::from_tensors(HashMap::from([
            (format!("{stem}.weight"), packed),
            (format!("{stem}.scales"), scales),
            (format!("{stem}.biases"), biases.unwrap()),
            (format!("{stem}.bias"), bias.clone()),
        ]));
        let table = QuantTable::from_block(&BTreeMap::from([
            ("bits".to_string(), json!(4)),
            ("group_size".to_string(), json!(16)),
            ("mode".to_string(), json!("nvfp4")),
            (
                stem.to_string(),
                json!({"bits": 8, "group_size": 64, "mode": "affine"}),
            ),
        ]))
        .unwrap();
        let out = translate_vision(&src, &table).unwrap();
        let mut names: Vec<&String> = out.keys().collect();
        names.sort();
        assert_eq!(
            names,
            [
                "vision_tower.backbone.layers.0.mlp.c_fc.bias",
                "vision_tower.backbone.layers.0.mlp.c_fc.weight",
            ]
        );
        let got = &out["vision_tower.backbone.layers.0.mlp.c_fc.weight"];
        assert_eq!(got.shape(), &[4, 64]);
        let (max_abs, _) = compare(&host_f32(got), &host_f32(&dense), 64);
        // 8 bits over a range of 2.5: half a step is 0.005.
        assert!(
            max_abs < 0.006,
            "dequantized {max_abs} away from what was quantized"
        );
        assert_eq!(
            host_f32(&out["vision_tower.backbone.layers.0.mlp.c_fc.bias"]),
            host_f32(&bias)
        );
    }

    /// Every bit of any tensor of the checkpoints (bf16 widened to f32, which loses nothing).
    fn bits_of_any(a: &Array) -> Vec<u32> {
        match a.dtype() {
            Dtype::Uint32 | Dtype::Uint8 | Dtype::Float32 => bits(a),
            _ => bits(&a.as_dtype(Dtype::Float32).unwrap()),
        }
    }

    /// The 16 GB build in the mlx-vlm layout against oMLX's build of the same model, name by name:
    /// the checkpoint the loader was written for is the oracle for the reading of the other.
    /// Every tensor that is not a quantized code must be the same bit for bit. The codes are counted
    /// and reported, not required: the 16 GB build is the abliterated model, whose weights are
    /// another model's, so its quantized matrices are not the native build's.
    /// A missing directory fails the test: a skip here would read as a pass.
    #[test]
    #[ignore = "needs two real checkpoints: LUMEN_INKLING2_ORCA_DIR and LUMEN_INKLING2_NATIVE_DIR"]
    fn the_real_mlx_vlm_build_agrees_with_the_native_build() {
        let dir = |var: &str| {
            std::path::PathBuf::from(
                std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set")),
            )
        };
        let (orca, native) = (
            dir("LUMEN_INKLING2_ORCA_DIR"),
            dir("LUMEN_INKLING2_NATIVE_DIR"),
        );
        let args = TextArgs::load(&native).unwrap();
        let got = open_text(&orca, &args).expect("the mlx-vlm build opens");
        let want = NativeWeights::load_dir(&native).expect("the native build opens");
        let (mut equal, mut unequal_codes, mut other_shape) = (0usize, Vec::new(), Vec::new());
        let (mut missing, mut unequal_dense) = (Vec::new(), Vec::new());
        let mut names: Vec<&String> = want
            .tensors()
            .keys()
            .filter(|k| k.starts_with("model.") || k.starts_with("lm_head."))
            .collect();
        names.sort();
        for name in names {
            let Some(have) = got.weights.get(name) else {
                missing.push(name.clone());
                continue;
            };
            let target = &want.tensors()[name];
            if have.shape() != target.shape() || have.dtype() != target.dtype() {
                other_shape.push(format!(
                    "{name}: {:?} {:?} against {:?} {:?}",
                    have.dtype(),
                    have.shape(),
                    target.dtype(),
                    target.shape()
                ));
                continue;
            }
            if bits_of_any(have) == bits_of_any(target) {
                equal += 1;
                continue;
            }
            let packed = name.ends_with(".weight")
                && want.get(&name.replace(".weight", ".scales")).is_some()
                || name.ends_with(".scales")
                || name.ends_with(".biases")
                || name.ends_with(".global_scale");
            if packed {
                unequal_codes.push(name.clone());
            } else {
                unequal_dense.push(name.clone());
            }
        }
        eprintln!("equal bit for bit: {equal}");
        eprintln!(
            "not made by the translation: {} {:?}",
            missing.len(),
            &missing[..missing.len().min(8)]
        );
        eprintln!("another shape or dtype: {}", other_shape.len());
        for line in other_shape.iter().take(12) {
            eprintln!("  {line}");
        }
        eprintln!("quantized tensors that differ: {}", unequal_codes.len());
        for name in unequal_codes.iter().take(12) {
            eprintln!("  {name}");
        }
        eprintln!(
            "unquantized tensors that differ: {} {:?}",
            unequal_dense.len(),
            &unequal_dense[..unequal_dense.len().min(12)]
        );
        // The one thing the native build has that this one has not: the biases of an affine module
        // that the mlx-vlm build stores as NVFP4 (the `down_proj` of layers 20-23).
        for name in &missing {
            let module = name.strip_suffix(".biases").unwrap_or(name);
            assert!(
                name.ends_with(".biases")
                    && got.quant_block.get(module).and_then(|s| s["mode"].as_str())
                        == Some("nvfp4"),
                "{name} is asked for and not made"
            );
        }
        assert!(
            unequal_dense.is_empty(),
            "unquantized tensors differ from the native build"
        );
    }
}
