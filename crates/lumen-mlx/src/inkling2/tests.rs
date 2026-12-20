//! Parity of the port with the oMLX reference on a small random-weights replica of the checkpoint
//! (`scripts/golden/inkling2_tiny_fixture.py` builds it with the reference code and
//! `tests/fixtures/inkling2_tiny/` holds the result: 24 layers, loop core 6..18 with 3 passes
//! (48 layer visits), global layers 5/11/17/23, NVFP4 experts in layers 0-19 and affine 4-bit in
//! 20-23, the same tensor names, float32 scales so both sides run in float32).
//!
//! The replica exercises every mechanism of the shipped model: local and global attention, the
//! window and the relative band both binding against the 48-token prompt, log scaling, the L2
//! clips, sinks, the short convolutions, the attention residual, the loop with its controllers,
//! and top-4 routing over 16 experts. The fixture script prints how far the reference's logits
//! move when each is switched off.
//!
//! The loop controllers' bf16 rounding is off in the end-to-end runs (on both sides; see the
//! fixture script for why) and pinned on its own in `the_loop_controllers_match_the_reference`.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use mlx_rs::Array;

use super::model::{ImageRows, Inkling2Model, LoadOptions};
use super::ops::mix_messages;
use super::visit_kv::QuantSpec;

/// The committed replica. A missing fixture fails the test: a skip here would read as a pass.
pub(super) fn fixture_dir() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling2_tiny");
    assert!(
        dir.join("config.json").is_file(),
        "{} is missing; regenerate it with scripts/golden/inkling2_tiny_fixture.py",
        dir.display()
    );
    dir
}

fn reference(name: &str) -> HashMap<String, Array> {
    Array::load_safetensors(fixture_dir().join("reference").join(name)).expect("reference file")
}

pub(super) fn host_f32(a: &Array) -> Vec<f32> {
    // Flattened first: a transposed view read as a slice would come out in storage order.
    let a = mlx_rs::ops::reshape(a.as_dtype(mlx_rs::Dtype::Float32).unwrap(), &[-1]).unwrap();
    a.eval().unwrap();
    a.try_as_slice::<f32>().unwrap().to_vec()
}

/// (max |a-b|, min cosine over rows of `width`) between two flat buffers.
pub(super) fn compare(a: &[f32], b: &[f32], width: usize) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    let mut min_cos = 1.0f32;
    for (ra, rb) in a.chunks(width).zip(b.chunks(width)) {
        let dot: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
        let na: f32 = ra.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = rb.iter().map(|x| x * x).sum::<f32>().sqrt();
        min_cos = min_cos.min(dot / (na * nb).max(1e-30));
    }
    (max_abs, min_cos)
}

fn argmax_rows(logits: &[f32], width: usize) -> Vec<usize> {
    logits
        .chunks(width)
        .map(|r| {
            r.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        })
        .collect()
}

pub(super) fn load_replica() -> Inkling2Model {
    Inkling2Model::load(
        &fixture_dir(),
        LoadOptions {
            round_loop_mix: false,
        },
    )
    .expect("load the replica")
}

fn prompt_ids(want: &HashMap<String, Array>) -> Vec<u32> {
    want["ids"]
        .as_slice::<i32>()
        .iter()
        .map(|&t| t as u32)
        .collect()
}

/// Checks `got` (`[1, L, vocab]`) against the reference rows: the ids past the unpadded vocabulary
/// are `-inf` on both sides, and the rest meet the parity bar.
fn assert_logits_match(label: &str, got: &Array, want: &Array, model: &Inkling2Model) {
    let vocab = model.args().vocab_size;
    let live = model.args().unpadded_vocab_size;
    let (got, want) = (host_f32(got), host_f32(want));
    let strip = |all: &[f32]| -> Vec<f32> {
        all.chunks(vocab)
            .flat_map(|row| {
                assert!(
                    row[live..].iter().all(|&x| x == f32::NEG_INFINITY),
                    "{label}: a padded id has a finite logit"
                );
                row[..live].iter().copied()
            })
            .collect()
    };
    let (got, want) = (strip(&got), strip(&want));
    let (max_abs, min_cos) = compare(&got, &want, live);
    eprintln!("{label}: max |diff| {max_abs:.3e}, min cosine {min_cos:.7}");
    assert_eq!(
        argmax_rows(&got, live),
        argmax_rows(&want, live),
        "{label}: top-1 per position"
    );
    assert!(min_cos > 0.9999, "{label}: min cosine {min_cos}");
    assert!(max_abs < 5e-3, "{label}: max |diff| {max_abs}");
}

/// The loop controllers on the same arrays the reference ran them on, with the reference's bf16
/// rounding and without. Identical inputs, so no upstream difference can cross a rounding boundary.
#[test]
fn the_loop_controllers_match_the_reference() {
    let want = reference("mix_messages.safetensors");
    for n in [3, 1] {
        for (suffix, round) in [("bf16", true), ("plain", false)] {
            let got = mix_messages(
                &want[&format!("x{n}")],
                &want[&format!("m{n}")],
                &want[&format!("down{n}")],
                &want[&format!("gf{n}")],
                round,
            )
            .unwrap();
            let expected = &want[&format!("out{n}_{suffix}")];
            let (max_abs, _) = compare(&host_f32(&got), &host_f32(expected), 64);
            eprintln!("mix_messages N={n} {suffix}: max |diff| {max_abs:.3e}");
            assert!(max_abs < 1e-5, "N={n} {suffix}: {max_abs}");
        }
    }
}

#[test]
fn the_replica_loads_with_48_layer_visits() {
    let model = load_replica();
    assert_eq!(model.num_visits(), 48);
    assert_eq!(model.args().num_hidden_layers, 24);
}

/// The residual stream after every layer visit, so a mismatch names the visit it starts at
/// instead of surfacing only in the logits.
///
/// Today every one of the 49 tensors is bit-identical (the fixture's reference runs the same plain
/// MLX ops the port does). The bound is relative, 1e-3 of the tensor's largest value, for the day
/// MLX changes a kernel's reduction order: that moved the same quantity by 8e-5 when the
/// reference's Metal kernel replaced the plain ops. A wrong formula moves it by 1e-2 or more.
#[test]
fn every_layer_visit_matches_the_reference() {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let mut cache = model.make_cache();
    let (_, captured) = model.forward_captured(&ids, &mut cache).expect("forward");
    assert_eq!(captured.len(), model.num_visits() + 1);
    let hidden = model.args().hidden_size;
    let mut worst = 0.0f32;
    for (i, got) in captured.iter().enumerate() {
        let expected = host_f32(&want[&format!("visit_{i:02}")]);
        let (max_abs, min_cos) = compare(&host_f32(got), &expected, hidden);
        let scale = expected.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        worst = worst.max(max_abs / scale);
        eprintln!("visit {i:02}: max |diff| {max_abs:.3e} of {scale:.1}, min cosine {min_cos:.7}");
        assert!(
            max_abs <= 1e-3 * scale,
            "visit {i}: max |diff| {max_abs} against a largest value of {scale}"
        );
    }
    eprintln!("worst residual-stream difference: {worst:.3e} of the largest value");
}

#[test]
fn a_full_prefill_matches_the_reference_logits() {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let mut cache = model.make_cache();
    let logits = model.forward(&ids, &mut cache, false).expect("forward");
    assert_logits_match("prefill", &logits, &want["logits_full"], &model);
    assert_eq!(cache.len(), ids.len());
}

fn prefill_then_single_token_decode_against_the_reference(label: &str) {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let mut cache = model.make_cache();
    let mut parts = vec![model.forward(&ids[..40], &mut cache, false).unwrap()];
    for t in 40..ids.len() {
        parts.push(model.forward(&ids[t..t + 1], &mut cache, false).unwrap());
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let logits = mlx_rs::ops::concatenate(&refs, 1).unwrap();
    assert_logits_match(label, &logits, &want["logits_split"], &model);
    assert_eq!(cache.len(), ids.len());
}

#[test]
fn prefill_then_single_token_decode_matches_the_reference() {
    prefill_then_single_token_decode_against_the_reference("prefill + decode");
}

/// The same with the kernels off, so that every decode step runs the compiled regions (`fused.rs`)
/// the kernels replace by default: the guard of a defect in a region's arithmetic that only a decode
/// step with a convolution state shows (the first chunk of a prefill starts from a state of zeros).
#[test]
fn prefill_then_single_token_decode_matches_the_reference_through_the_compiled_regions() {
    without_kernels(|| {
        prefill_then_single_token_decode_against_the_reference("prefill + decode, compiled regions")
    });
}

/// The same prompt fed in uneven chunks must land on the same logits as one prefill: every carried
/// state (the KV caches of all 48 visits and the four convolution states of each) crosses the
/// boundaries, including a chunk shorter than the convolution and one that straddles the window.
#[test]
fn chunked_prefill_matches_a_single_prefill() {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let mut cache = model.make_cache();
    let mut parts = Vec::new();
    let mut at = 0;
    for len in [13, 1, 20, 7, 7] {
        parts.push(
            model
                .forward(&ids[at..at + len], &mut cache, false)
                .unwrap(),
        );
        at += len;
    }
    assert_eq!(at, ids.len());
    let refs: Vec<&Array> = parts.iter().collect();
    let logits = mlx_rs::ops::concatenate(&refs, 1).unwrap();
    assert_logits_match("chunked prefill", &logits, &want["logits_full"], &model);
}

#[test]
fn last_only_returns_the_last_position_of_the_full_logits() {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let mut cache = model.make_cache();
    let last = model.forward(&ids, &mut cache, true).expect("forward");
    assert_eq!(last.shape(), &[1, 1, model.args().vocab_size as i32]);
    let full = host_f32(&want["logits_full"]);
    let vocab = model.args().vocab_size;
    let expected = &full[full.len() - vocab..];
    let got = host_f32(&last);
    let live = model.args().unpadded_vocab_size;
    let (max_abs, _) = compare(&got[..live], &expected[..live], live);
    assert!(max_abs < 5e-3, "last-only: {max_abs}");
}

/// The positions a spliced prompt marks as images in the splice tests: a run of 8 and a run of 3,
/// with text between and after, so a chunk boundary can fall inside a run, between runs and on a
/// run's edge.
const IMAGE_RUNS: [(usize, usize); 2] = [(10, 8), (30, 3)];

/// `ids` with an image-token stand-in at the marked positions, and the rows that must take the
/// place of the embeddings those positions had: the model's own embeddings of the original ids, so
/// the spliced forward pass has to land on exactly what the plain one computes.
fn marked_prompt(model: &Inkling2Model, ids: &[u32]) -> (Vec<u32>, ImageRows) {
    let stand_in = ids.iter().max().unwrap() + 1;
    let mut marked = ids.to_vec();
    let mut slots = vec![-1i32; ids.len()];
    let mut originals = Vec::new();
    for &(start, len) in &IMAGE_RUNS {
        for p in start..start + len {
            slots[p] = originals.len() as i32;
            originals.push(ids[p]);
            marked[p] = stand_in;
        }
    }
    let features =
        mlx_rs::ops::squeeze_axes(model.embed_tokens(&originals).unwrap(), &[0]).unwrap();
    (marked, ImageRows::new(slots, features).unwrap())
}

#[test]
fn spliced_rows_stand_in_for_the_embeddings_they_replace() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let (marked, rows) = marked_prompt(&model, &ids);

    let plain = model.forward(&ids, &mut model.make_cache(), false).unwrap();
    let spliced = model
        .forward_with(&marked, &mut model.make_cache(), false, Some(&rows))
        .unwrap();
    assert_eq!(
        host_f32(&plain),
        host_f32(&spliced),
        "a splice of the same rows is the same pass"
    );

    // The test can tell: the stand-in tokens alone are a different prompt.
    let unspliced = model
        .forward(&marked, &mut model.make_cache(), false)
        .unwrap();
    let (max_abs, _) = compare(
        &host_f32(&unspliced),
        &host_f32(&plain),
        model.args().vocab_size,
    );
    assert!(
        max_abs > 1e-2 || max_abs.is_nan(),
        "the stand-ins did not change the logits: {max_abs}"
    );
}

#[test]
fn a_prompt_fed_in_chunks_splices_each_chunk_with_its_own_rows() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let (marked, rows) = marked_prompt(&model, &ids);
    let plain = model.forward(&ids, &mut model.make_cache(), true).unwrap();
    // 7 cuts the first run, 4 leaves chunk edges on both runs' edges, 1 feeds a token at a time.
    for chunk in [7usize, 4, 1, 13] {
        let mut cache = model.make_cache();
        let last_start = (marked.len() - 1) / chunk * chunk;
        for piece in marked[..last_start].chunks(chunk) {
            model.advance_with(piece, &mut cache, Some(&rows)).unwrap();
        }
        let got = model
            .forward_with(&marked[last_start..], &mut cache, true, Some(&rows))
            .unwrap();
        assert_logits_match(&format!("chunk {chunk}"), &got, &plain, &model);
    }
}

#[test]
fn image_rows_that_do_not_fit_the_pass_are_refused() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let (marked, rows) = marked_prompt(&model, &ids);
    let hidden = model.args().hidden_size as i32;
    let one_row = || Array::zeros::<f32>(&[1, hidden]).unwrap();

    // A slot past the rows, or below the plain marker.
    assert!(ImageRows::new(vec![-1, 1], one_row()).is_err());
    assert!(ImageRows::new(vec![-2], one_row()).is_err());
    // Features that are not a matrix, or not as wide as the embeddings.
    assert!(ImageRows::new(vec![0], Array::zeros::<f32>(&[hidden]).unwrap()).is_err());
    let narrow = ImageRows::new(
        vec![0; marked.len()],
        Array::zeros::<f32>(&[1, hidden - 1]).unwrap(),
    )
    .unwrap();
    assert!(
        model
            .forward_with(&marked, &mut model.make_cache(), true, Some(&narrow))
            .is_err()
    );
    // Slots for fewer tokens than the pass feeds.
    let short = ImageRows::new(vec![-1; marked.len() - 1], one_row()).unwrap();
    assert!(
        model
            .forward_with(&marked, &mut model.make_cache(), true, Some(&short))
            .is_err()
    );
    // The intact set still works.
    assert!(
        model
            .forward_with(&marked, &mut model.make_cache(), true, Some(&rows))
            .is_ok()
    );
}

/// The draft head reads the stream entering visits 5, 23 and 41 and the final-norm output. They
/// are the reference's own residual-stream tensors (the fixture keeps one per visit), side by
/// side on the feature axis in the order of the ids.
#[test]
fn taps_are_the_stream_entering_the_chosen_visits() {
    let model = load_replica();
    let want = reference("outputs.safetensors");
    let ids = prompt_ids(&want);
    let hidden = model.args().hidden_size;
    let tap_ids = [5usize, 23, 41, model.num_visits()];
    let taps = model
        .advance_taps(&ids, &mut model.make_cache(), &tap_ids, None)
        .expect("taps");
    assert_eq!(taps.shape(), &[1, ids.len() as i32, (4 * hidden) as i32]);
    let got = host_f32(&taps);
    for (k, &id) in tap_ids.iter().enumerate() {
        let expected = host_f32(&want[&format!("visit_{id:02}")]);
        let scale = expected.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let slice: Vec<f32> = got
            .chunks(4 * hidden)
            .flat_map(|row| row[k * hidden..(k + 1) * hidden].iter().copied())
            .collect();
        let (max_abs, _) = compare(&slice, &expected, hidden);
        assert!(max_abs <= 1e-3 * scale, "tap {id}: {max_abs} of {scale}");
    }
    // An id that names nothing is refused, and so is no id at all.
    let mut cache = model.make_cache();
    assert!(model.advance_taps(&ids, &mut cache, &[999], None).is_err());
    assert!(
        model
            .advance_taps(&ids, &mut model.make_cache(), &[], None)
            .is_err()
    );
}

/// A verify pass of 8 tokens rolled back to its first `kept` leaves the caches where a fresh
/// prefill of just those tokens does: the next logits agree. `kept` of 8 is a no-op, 1 keeps only
/// the anchor.
#[test]
fn a_rolled_back_verify_pass_leaves_the_caches_a_shorter_prefill_would() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let (start, block) = (30usize, 8usize);
    for kept in [1usize, 3, 5, 8] {
        let mut cache = model.make_cache();
        model.advance(&ids[..start], &mut cache).unwrap();
        let (logits, _) = model
            .verify(&ids[start..start + block], &mut cache, &[5, 48])
            .unwrap();
        logits.eval().unwrap();
        cache.rollback(block - kept).expect("rollback");
        assert_eq!(cache.len(), start + kept);

        let mut fresh = model.make_cache();
        model.advance(&ids[..start + kept], &mut fresh).unwrap();
        // What follows is the next tokens of the same prompt after the kept ones; they differ from
        // the verified block's, which is the point: nothing of the rejected tokens may remain.
        let next: Vec<u32> = ids[start + block..start + block + 4].to_vec();
        let a = model.forward(&next, &mut cache, false).unwrap();
        let b = model.forward(&next, &mut fresh, false).unwrap();
        let vocab = model.args().unpadded_vocab_size;
        let live = |x: &Array| -> Vec<f32> {
            host_f32(x)
                .chunks(model.args().vocab_size)
                .flat_map(|r| r[..vocab].iter().copied())
                .collect()
        };
        let (max_abs, min_cos) = compare(&live(&a), &live(&b), vocab);
        eprintln!("kept {kept}: max |diff| {max_abs:.2e}, min cosine {min_cos:.7}");
        // A pass of 8 tokens and a pass of `kept` differ by the routing and reduction noise of the
        // replica (up to ~6e-4, as the chunking tests do); a wrong conv state or a KV row left
        // behind moves the logits by 1 or more (checked with planted faults).
        assert!(
            max_abs < 3e-3 && min_cos > 0.999_99,
            "kept {kept}: {max_abs}, {min_cos}"
        );
    }
}

#[test]
fn a_rollback_needs_the_windows_a_verify_pass_keeps() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    // A plain pass keeps none.
    let mut cache = model.make_cache();
    model.advance(&ids[..16], &mut cache).unwrap();
    assert!(cache.rollback(1).is_err());
    // A verify pass keeps them, and cannot give back the whole pass or more.
    let mut cache = model.make_cache();
    model
        .verify(&ids[..8], &mut cache, &[5])
        .unwrap()
        .0
        .eval()
        .unwrap();
    assert!(cache.rollback(8).is_err());
    assert!(cache.rollback(9).is_err());
    let mut cache = model.make_cache();
    model
        .verify(&ids[..8], &mut cache, &[5])
        .unwrap()
        .0
        .eval()
        .unwrap();
    cache.rollback(7).unwrap();
    assert_eq!(cache.len(), 1);
    // The windows are used up by the rollback: a second one has none to read.
    assert!(cache.rollback(1).is_err());
}

/// RED before: a refused rollback had already taken the first visit's windows, so the corrected
/// one that followed failed with "did not keep its convolution windows".
#[test]
fn a_refused_rollback_leaves_the_caches_as_they_were() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let mut cache = model.make_cache();
    model
        .verify(&ids[..8], &mut cache, &[5])
        .unwrap()
        .0
        .eval()
        .unwrap();
    assert!(cache.rollback(8).is_err());
    assert!(cache.rollback(9).is_err());
    assert_eq!(cache.len(), 8, "the refusals changed nothing");
    cache.rollback(7).expect("the windows are still there");
    assert_eq!(cache.len(), 1);
}

/// RED before: a tap id past the final norm was found after the pass, which had advanced every
/// cache; a token id past the vocabulary was handed to a lookup that does not check it.
#[test]
fn a_bad_tap_or_token_id_is_refused_before_anything_runs() {
    let model = load_replica();
    let ids = prompt_ids(&reference("outputs.safetensors"));
    let mut cache = model.make_cache();
    assert!(model.verify(&ids[..4], &mut cache, &[999]).is_err());
    assert_eq!(cache.len(), 0, "the pass did not run");
    let mut cache = model.make_cache();
    assert!(model.advance(&[u32::MAX], &mut cache).is_err());
    assert!(model.advance(&[1 << 30], &mut cache).is_err());
    assert_eq!(cache.len(), 0);
}

/// A replica as serving loads it: the loop controllers round through bf16 (`round_loop_mix`), which
/// the float32 parity replica turns off because the rounding is a staircase two implementations
/// cross at different places.
fn load_replica_rounded() -> Inkling2Model {
    Inkling2Model::load(
        &fixture_dir(),
        LoadOptions {
            round_loop_mix: true,
        },
    )
    .expect("load the replica")
}

/// The same steps with the compiled regions on and off: token by token, then over a prefill, single
/// tokens and a verify block. Returns each step's logits.
fn steps_with(model: &Inkling2Model, fused_on: bool) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let ids = prompt_ids(&reference("outputs.safetensors"));
    super::fused::fuse::with(fused_on, || {
        let mut cache = model.make_cache();
        let by_token = ids[..10]
            .iter()
            .map(|&t| host_f32(&model.forward(&[t], &mut cache, true).unwrap()))
            .collect();
        let mut cache = model.make_cache();
        let mut in_blocks = vec![host_f32(
            &model.forward(&ids[..8], &mut cache, true).unwrap(),
        )];
        for &t in &ids[8..12] {
            in_blocks.push(host_f32(&model.forward(&[t], &mut cache, true).unwrap()));
        }
        let (logits, _) = model.verify(&ids[12..16], &mut cache, &[5]).unwrap();
        in_blocks.push(host_f32(&logits));
        (by_token, in_blocks)
    })
}

fn assert_same_logits(label: &str, plain: &[Vec<f32>], fused: &[Vec<f32>]) {
    assert_eq!(plain.len(), fused.len());
    for (step, (p, f)) in plain.iter().zip(fused).enumerate() {
        assert_eq!(p.len(), f.len());
        let (mut worst, mut scale) = (0.0f32, 0.0f32);
        for (a, b) in p.iter().zip(f) {
            assert_eq!(
                a.is_finite(),
                b.is_finite(),
                "{label}, step {step}: a masked id differs"
            );
            if a.is_finite() {
                worst = worst.max((a - b).abs());
                scale = scale.max(a.abs());
            }
        }
        assert!(
            worst <= 1e-6 * scale.max(1.0),
            "{label}, step {step}: the compiled regions differ from the plain ops by {worst} of {scale}"
        );
    }
}

/// The mix kernel (`mix_kernel.rs`) gives the logits the composed mix gives: the same steps with it
/// on and off, over single tokens and over blocks of rows. It sums in another order than the
/// composed matmuls, so one mix differs by float32 rounding (the unit test bounds that, at 6e-7) and
/// the 48 visits of the replica amplify it a thousandfold: the bound here, 2e-3 of the largest
/// logit, is where the reference-parity tests put theirs, and a wrong formula moves the logits by
/// 1e-2 or more. The replica as serving runs it rounds the loop controllers through bf16, a
/// staircase that float32 noise crosses at a few elements and the 48 visits turn into jumps of
/// order one (any change of numerics does, and the continuation of the real model can part at a near
/// tie for the same reason), so there no bound means anything: that replica only checks that the
/// kernel runs and the logits stay finite. A run with the kernel on launches it, one with it off does
/// not.
#[test]
fn the_mix_kernel_gives_the_logits_the_composed_mix_gives() {
    for (name, model, bound) in [
        ("replica", load_replica(), Some(2e-3f32)),
        ("rounded replica", load_replica_rounded(), None),
    ] {
        let before = super::mix_kernel::launches();
        let off = super::mix_kernel::kernel::with(false, || steps_with(&model, true));
        assert_eq!(
            super::mix_kernel::launches(),
            before,
            "{name}: the kernel ran while it was off"
        );
        // The fold off: the layer's mix then goes through `AttnResQuery::mix`, the choice between the
        // kernel and the compiled form that this test is about (the fold has its own test, and with
        // it on the kernel is launched from another place, which would hide a broken choice here).
        let on = super::mix_kernel::kernel::with(true, || {
            super::mix_kernel::fold::with(false, || steps_with(&model, true))
        });
        assert!(
            super::mix_kernel::launches() > before,
            "{name}: the kernel never ran while it was on"
        );
        for (label, a, b) in [("single tokens", &off.0, &on.0), ("blocks", &off.1, &on.1)] {
            assert_eq!(a.len(), b.len());
            for (step, (p, k)) in a.iter().zip(b).enumerate() {
                let (mut worst, mut scale) = (0.0f32, 0.0f32);
                for (x, y) in p.iter().zip(k) {
                    assert_eq!(
                        x.is_finite(),
                        y.is_finite(),
                        "{name}, {label}, step {step}: a masked id differs"
                    );
                    if x.is_finite() {
                        worst = worst.max((x - y).abs());
                        scale = scale.max(x.abs());
                    }
                }
                eprintln!(
                    "{name}, {label}, step {step}: mix kernel differs by {worst:.2e} of {scale:.1}"
                );
                if let Some(bound) = bound {
                    assert!(
                        worst <= bound * scale.max(1.0),
                        "{name}, {label}, step {step}: the mix kernel differs from the composed mix by {worst} of {scale}"
                    );
                }
            }
        }
    }
}

/// The router kernel (`route_kernel.rs`) gives the logits the composed router gives: the same steps
/// with it on and off, over single tokens and over blocks of rows. It picks the same experts with
/// the same weights to float32 rounding (the unit test bounds that) but returns them best first and
/// not in `argpartition`'s order, so the experts' weighted sum adds in another order: the float32
/// replica is bounded at the reference-parity tests' 2e-3 of the largest logit, and the replica as
/// serving runs it, whose bf16 loop rounding turns any change of numerics into jumps of order one,
/// only has to run and stay finite. A run with the kernel on launches it, one with it off does not.
#[test]
fn the_route_kernel_gives_the_logits_the_composed_router_gives() {
    for (name, model, bound) in [
        ("replica", load_replica(), Some(2e-3f32)),
        ("rounded replica", load_replica_rounded(), None),
    ] {
        let before = super::route_kernel::launches();
        let off = super::route_kernel::kernel::with(false, || steps_with(&model, true));
        assert_eq!(
            super::route_kernel::launches(),
            before,
            "{name}: the kernel ran while it was off"
        );
        let on = super::route_kernel::kernel::with(true, || steps_with(&model, true));
        assert!(
            super::route_kernel::launches() > before,
            "{name}: the kernel never ran while it was on"
        );
        // Only decode-sized passes take the kernel: a pass over more rows than that keeps the composed router.
        let launched = super::route_kernel::launches();
        super::route_kernel::kernel::with(true, || {
            let mut cache = model.make_cache();
            let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
            host_f32(&model.forward(&ids, &mut cache, true).unwrap());
        });
        assert_eq!(
            super::route_kernel::launches(),
            launched,
            "{name}: the kernel took a pass of more than {} rows",
            super::ops::DECODE_ROWS
        );
        for (label, a, b) in [("single tokens", &off.0, &on.0), ("blocks", &off.1, &on.1)] {
            assert_eq!(a.len(), b.len());
            for (step, (p, k)) in a.iter().zip(b).enumerate() {
                let (mut worst, mut scale) = (0.0f32, 0.0f32);
                for (x, y) in p.iter().zip(k) {
                    assert_eq!(
                        x.is_finite(),
                        y.is_finite(),
                        "{name}, {label}, step {step}: a masked id differs"
                    );
                    if x.is_finite() {
                        worst = worst.max((x - y).abs());
                        scale = scale.max(x.abs());
                    }
                }
                eprintln!(
                    "{name}, {label}, step {step}: route kernel differs by {worst:.2e} of {scale:.1}"
                );
                if let Some(bound) = bound {
                    assert!(
                        worst <= bound * scale.max(1.0),
                        "{name}, {label}, step {step}: the route kernel differs from the composed router by {worst} of {scale}"
                    );
                }
            }
        }
    }
}

/// The fold (`mix_kernel::fold`) is an `Optimization`: the logits with it on are the bits they are
/// with it off (the mix kernel on both times), over single tokens and over blocks of rows, on the
/// float32 replica and on the replica as serving runs it (bf16 loop rounding, where any change of
/// numerics would show as jumps of order one). A run with the fold on launches the normalising
/// kernel, one with it off does not, and a pass of more rows than a decode takes never does.
#[test]
fn the_folded_mix_gives_the_logits_the_unfolded_kernel_gives() {
    for (name, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let run = |fold: bool| {
            super::mix_kernel::kernel::with(true, || {
                super::mix_kernel::fold::with(fold, || steps_with(&model, true))
            })
        };
        let before = super::mix_kernel::folded_launches();
        let off = run(false);
        assert_eq!(
            super::mix_kernel::folded_launches(),
            before,
            "{name}: the fold ran while it was off"
        );
        let on = run(true);
        assert!(
            super::mix_kernel::folded_launches() > before,
            "{name}: the fold never ran while it was on"
        );
        let launched = super::mix_kernel::folded_launches();
        super::mix_kernel::kernel::with(true, || {
            super::mix_kernel::fold::with(true, || {
                let mut cache = model.make_cache();
                let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
                host_f32(&model.forward(&ids, &mut cache, true).unwrap());
            })
        });
        assert_eq!(
            super::mix_kernel::folded_launches(),
            launched,
            "{name}: the fold took a pass of more than {} rows",
            super::ops::DECODE_ROWS
        );
        let bits = |steps: &[Vec<f32>]| -> Vec<Vec<u32>> {
            steps
                .iter()
                .map(|s| s.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(
            bits(&off.0),
            bits(&on.0),
            "{name}: single tokens: the fold changed a logit"
        );
        assert_eq!(
            bits(&off.1),
            bits(&on.1),
            "{name}: blocks: the fold changed a logit"
        );
    }
}

/// The convolution kernel (`conv_kernel.rs`) is an `Optimization`: the logits with it on are the bits
/// they are with it off (the compiled regions run instead), over single tokens and over blocks of
/// rows, on the float32 replica and on the replica as serving runs it. A run with the kernel on
/// launches it after the attention and after the MLP, one with it off launches neither, and a pass of
/// more rows than a decode takes never does.
#[test]
fn the_conv_kernel_gives_the_logits_the_compiled_regions_give() {
    for (name, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let run = |on: bool| super::conv_kernel::kernel::with(on, || steps_with(&model, true));
        let before = super::conv_kernel::launches();
        let off = run(false);
        assert_eq!(
            super::conv_kernel::launches(),
            before,
            "{name}: the kernel ran while it was off"
        );
        let on = run(true);
        let after = super::conv_kernel::launches();
        assert!(
            after[0] > before[0],
            "{name}: the kernel never ran after the attention while it was on"
        );
        assert!(
            after[1] > before[1],
            "{name}: the kernel never ran after the MLP while it was on"
        );
        let launched = super::conv_kernel::launches();
        super::conv_kernel::kernel::with(true, || {
            let mut cache = model.make_cache();
            let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
            host_f32(&model.forward(&ids, &mut cache, true).unwrap());
        });
        assert_eq!(
            super::conv_kernel::launches(),
            launched,
            "{name}: the kernel took a pass of more than {} rows",
            super::ops::DECODE_ROWS
        );
        let bits = |steps: &[Vec<f32>]| -> Vec<Vec<u32>> {
            steps
                .iter()
                .map(|s| s.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(
            bits(&off.0),
            bits(&on.0),
            "{name}: single tokens: the kernel changed a logit"
        );
        assert_eq!(
            bits(&off.1),
            bits(&on.1),
            "{name}: blocks: the kernel changed a logit"
        );
    }
}

/// The local projection kernel (`project_kernel.rs`) is an `Optimization`: the logits with it on are
/// the bits they are with it off (the compiled region runs instead), over single tokens and over
/// blocks of rows, on the float32 replica and on the replica as serving runs it (its local layers run
/// both the single-input projection and, in the loop's later passes, the stacked one). A run with the
/// kernel on launches it, one with it off does not, and a pass of more rows than a decode takes never
/// does.
#[test]
fn the_project_kernel_gives_the_logits_the_compiled_region_gives() {
    for (name, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let run = |on: bool| super::project_kernel::kernel::with(on, || steps_with(&model, true));
        let before = super::project_kernel::launches();
        let off = run(false);
        assert_eq!(
            super::project_kernel::launches(),
            before,
            "{name}: the kernel ran while it was off"
        );
        let on = run(true);
        assert!(
            super::project_kernel::launches() > before,
            "{name}: the kernel never ran while it was on"
        );
        let launched = super::project_kernel::launches();
        super::project_kernel::kernel::with(true, || {
            let mut cache = model.make_cache();
            let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
            host_f32(&model.forward(&ids, &mut cache, true).unwrap());
        });
        assert_eq!(
            super::project_kernel::launches(),
            launched,
            "{name}: the kernel took a pass of more than {} rows",
            super::ops::DECODE_ROWS
        );
        let bits = |steps: &[Vec<f32>]| -> Vec<Vec<u32>> {
            steps
                .iter()
                .map(|s| s.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(
            bits(&off.0),
            bits(&on.0),
            "{name}: single tokens: the kernel changed a logit"
        );
        assert_eq!(
            bits(&off.1),
            bits(&on.1),
            "{name}: blocks: the kernel changed a logit"
        );
    }
}

/// A flag that must not move a bit: the logits of both replicas (the float32 one and the one as
/// serving runs it) with it on are the bits they are with it off, over single tokens and over blocks of
/// rows. `run` sets the flag as asked and takes the steps; `ran` reads the counter of what the flag
/// switches: nothing runs while it is off and something runs while it is on.
fn a_flag_keeps_the_logits(
    what: &str,
    run: &dyn Fn(&Inkling2Model, bool) -> (Vec<Vec<f32>>, Vec<Vec<f32>>),
    ran: &dyn Fn() -> usize,
) {
    let bits = |steps: &[Vec<f32>]| -> Vec<Vec<u32>> {
        steps
            .iter()
            .map(|s| s.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    for (name, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let before = ran();
        let off = run(&model, false);
        assert_eq!(ran(), before, "{name}: {what} ran while it was off");
        let on = run(&model, true);
        assert!(ran() > before, "{name}: {what} never ran while it was on");
        assert_eq!(
            bits(&off.0),
            bits(&on.0),
            "{name}: single tokens: {what} changed a logit"
        );
        assert_eq!(
            bits(&off.1),
            bits(&on.1),
            "{name}: blocks: {what} changed a logit"
        );
    }
}

/// The loop controllers' first matmul as a kernel is an `Optimization`: with the loop kernels on, the
/// logits with it on are the bits MLX's matmul gives.
#[test]
fn the_down_kernel_gives_the_logits_the_matmul_gives() {
    a_flag_keeps_the_logits(
        "the down kernel",
        &|model, on| {
            super::loop_kernel::kernel::with(true, || {
                super::loop_kernel::gemv::with(on, || steps_with(model, true))
            })
        },
        &super::loop_kernel::down_launches,
    );
}

/// The loop controllers' gate kernel (the sum of the halves, the second matmul and the tail in one
/// launch) is an `Optimization`: with the loop kernels on, the logits with it on are the bits the
/// three launches give.
#[test]
fn the_gate_kernel_gives_the_logits_the_three_launches_give() {
    a_flag_keeps_the_logits(
        "the gate kernel",
        &|model, on| {
            super::loop_kernel::kernel::with(true, || {
                super::loop_kernel::gate::with(on, || steps_with(model, true))
            })
        },
        &super::loop_kernel::gate_launches,
    );
}

/// Handing a pass to the GPU in slices (`async_eval` while the rest is built) is an `Optimization`:
/// the logits with it on are the bits a whole pass gives. A pass of more rows than a decode takes
/// never starts a slice.
#[test]
fn starting_a_pass_early_gives_the_logits_a_whole_pass_gives() {
    a_flag_keeps_the_logits(
        "starting early",
        &|model, on| super::early_eval::early::with(on, || steps_with(model, true)),
        &super::early_eval::started,
    );
    let model = load_replica();
    // The slices of one decode pass start where the schedule says: after visit 2, 6, 10, ... of the
    // visits there are (the call site counts the visits it has built, not the index of the last).
    let before = super::early_eval::started_at().len();
    super::early_eval::early::with(true, || {
        let mut cache = model.make_cache();
        host_f32(&model.forward(&[1], &mut cache, true).unwrap());
    });
    let slices = super::early_eval::started_at().split_off(before);
    let want: Vec<usize> = (1..=model.num_visits())
        .filter(|&built| super::early_eval::early::with(true, || super::early_eval::due(built, 1)))
        .collect();
    assert!(!want.is_empty());
    assert_eq!(slices, want, "the slices of a one-token pass");
    let started = super::early_eval::started();
    super::early_eval::early::with(true, || {
        let mut cache = model.make_cache();
        let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
        host_f32(&model.forward(&ids, &mut cache, true).unwrap());
    });
    assert_eq!(
        super::early_eval::started(),
        started,
        "a slice started in a pass of more than {} rows",
        super::ops::DECODE_ROWS
    );
}

/// The loop message kernels are an `Optimization`: the logits with them on are the bits they are
/// with them off (the compiled region runs instead), over single tokens and over blocks of rows, on
/// the float32 replica and on the replica as serving runs it (the bfloat16 roundings on). A run with
/// the kernels on launches them, one with them off does not, and a pass of more rows than a decode
/// takes never does.
#[test]
fn the_loop_kernel_gives_the_logits_the_compiled_region_gives() {
    for (name, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let run = |on: bool| super::loop_kernel::kernel::with(on, || steps_with(&model, true));
        let before = super::loop_kernel::launches();
        let off = run(false);
        assert_eq!(
            super::loop_kernel::launches(),
            before,
            "{name}: the kernels ran while they were off"
        );
        let on = run(true);
        assert!(
            super::loop_kernel::launches() > before,
            "{name}: the kernels never ran while they were on"
        );
        let launched = super::loop_kernel::launches();
        super::loop_kernel::kernel::with(true, || {
            let mut cache = model.make_cache();
            let ids = vec![1u32; super::ops::DECODE_ROWS + 1];
            host_f32(&model.forward(&ids, &mut cache, true).unwrap());
        });
        assert_eq!(
            super::loop_kernel::launches(),
            launched,
            "{name}: the kernels took a pass of more than {} rows",
            super::ops::DECODE_ROWS
        );
        let bits = |steps: &[Vec<f32>]| -> Vec<Vec<u32>> {
            steps
                .iter()
                .map(|s| s.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(
            bits(&off.0),
            bits(&on.0),
            "{name}: single tokens: the kernels changed a logit"
        );
        assert_eq!(
            bits(&off.1),
            bits(&on.1),
            "{name}: blocks: the kernels changed a logit"
        );
    }
}

/// Values in `[-gain, gain)` with a zero every thirteenth element, as `dtype`.
fn spread(seed: u64, shape: &[i32], gain: f32, dtype: mlx_rs::Dtype) -> Array {
    let n: i32 = shape.iter().product();
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let v: Vec<f32> = (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
            if i % 13 == 0 { 0.0 } else { x * gain }
        })
        .collect();
    Array::from_slice(&v, shape).as_dtype(dtype).unwrap()
}

fn bit_pattern(a: &Array) -> Vec<u32> {
    host_f32(a).into_iter().map(f32::to_bits).collect()
}

/// The experts' output scale as one region is the product it replaced: the scale cast to the
/// projection's dtype, times the projection, rounded as a product of two arrays of that dtype is
/// (the same bits, in the plain form and the compiled one).
#[test]
fn the_expert_scale_region_is_the_cast_product() {
    use mlx_rs::Dtype;
    for dtype in [Dtype::Bfloat16, Dtype::Float32] {
        for (n, k, width) in [(1, 8, 2304), (5, 8, 48), (16, 4, 14)] {
            let y = spread(1, &[n, k, 1, width], 40.0, dtype);
            let scale = spread(2, &[n, k], 3.0, Dtype::Float32);
            let scale4 = mlx_rs::ops::reshape(&scale, &[n, k, 1, 1]).unwrap();
            let want = mlx_rs::ops::multiply(&y, scale4.as_dtype(dtype).unwrap()).unwrap();
            let plain = super::ops::scaled(&y, &scale4).unwrap();
            let compiled = super::fused::scaled(&y, &scale4).unwrap();
            let label = format!("{dtype:?} {n}x{k}x{width}");
            assert_eq!(bit_pattern(&want), bit_pattern(&plain), "{label}: plain");
            assert_eq!(
                bit_pattern(&want),
                bit_pattern(&compiled),
                "{label}: compiled"
            );
        }
    }
}

/// The combine region is the composed sequence it replaced: the routing weights times the second
/// scale, the experts' outputs in float32 times them, the sum over the experts, the cast.
#[test]
fn the_combine_region_is_the_composed_sum() {
    use mlx_rs::Dtype;
    for dtype in [Dtype::Bfloat16, Dtype::Float32] {
        for (n, k, h) in [(1, 8, 2304), (5, 8, 64), (16, 4, 100)] {
            let z = spread(3, &[n, k, h], 6.0, dtype);
            let weights = spread(4, &[n, k], 1.0, Dtype::Float32);
            let s2 = spread(5, &[n, k], 2.0, Dtype::Float32);
            for scaled in [true, false] {
                let w = if scaled {
                    mlx_rs::ops::multiply(&weights, &s2).unwrap()
                } else {
                    weights.clone()
                };
                let weighted = mlx_rs::ops::multiply(
                    z.as_dtype(Dtype::Float32).unwrap(),
                    mlx_rs::ops::expand_dims(&w, -1).unwrap(),
                )
                .unwrap();
                let want = mlx_rs::ops::sum_axis(&weighted, -2, false)
                    .unwrap()
                    .as_dtype(dtype)
                    .unwrap();
                let mut args: Vec<&Array> = vec![&z, &weights];
                if scaled {
                    args.push(&s2);
                }
                let [plain] = super::regions::moe_combine(dtype, &args).unwrap();
                let [compiled] = super::fused::moe_combine(dtype, &args).unwrap();
                let label = format!("{dtype:?} {n}x{k}x{h} scaled {scaled}");
                assert_eq!(bit_pattern(&want), bit_pattern(&plain), "{label}: plain");
                assert_eq!(
                    bit_pattern(&want),
                    bit_pattern(&compiled),
                    "{label}: compiled"
                );
            }
        }
    }
}

/// Scaling the table of per-expert scales once and gathering from it gives the bits that gathering
/// first and scaling after gave.
#[test]
fn a_prescaled_scale_table_gathers_the_same_scales() {
    use mlx_rs::Dtype;
    let table = spread(6, &[128], 400.0, Dtype::Float32);
    let factor = (1.0f64 / 2688.0) as f32;
    let idx = Array::from_slice(&[3u32, 127, 0, 64, 64, 9, 1, 100], &[1, 8]);
    let old = mlx_rs::ops::multiply(
        mlx_rs::ops::indexing::take_axis(&table, &idx, 0).unwrap(),
        Array::from_f32(factor),
    )
    .unwrap();
    let new = mlx_rs::ops::indexing::take_axis(
        mlx_rs::ops::multiply(&table, Array::from_f32(factor)).unwrap(),
        &idx,
        0,
    )
    .unwrap();
    assert_eq!(bit_pattern(&old), bit_pattern(&new));
}

/// A norm weight kept in float32 for a float32 input is the weight `rms_norm` would cast it to: the
/// same bits, and one launch fewer in a decode step (the cast of the weight, which `rms_norm` makes on
/// every call when the weight is narrower than the input; the launches are counted by the stage
/// profile, not here: the counter is the process's and other tests run beside this one). A bfloat16
/// input keeps the stored weight, as its result has to stay bfloat16.
#[test]
fn a_float32_input_is_normed_with_the_widened_weight() {
    use mlx_rs::Dtype;
    let weight = super::model::NormWeight::of(spread(1, &[2304], 1.0, Dtype::Bfloat16)).unwrap();
    let eps = 1e-6;
    for rows in [1, 5, 16] {
        let x = spread(2, &[1, rows, 2304], 3.0, Dtype::Float32);
        let narrow =
            mlx_rs::fast::rms_norm(&x, Some(&spread(1, &[2304], 1.0, Dtype::Bfloat16)), eps)
                .unwrap();
        let wide = mlx_rs::fast::rms_norm(&x, Some(weight.for_input(&x)), eps).unwrap();
        assert_eq!(wide.dtype(), narrow.dtype());
        assert_eq!(bit_pattern(&narrow), bit_pattern(&wide), "{rows} rows");
    }
    let x = spread(2, &[1, 1, 2304], 3.0, Dtype::Float32);
    assert_eq!(
        weight.for_input(&x).dtype(),
        Dtype::Float32,
        "a float32 input"
    );
    let half = x.as_dtype(Dtype::Bfloat16).unwrap();
    assert_eq!(
        weight.for_input(&half).dtype(),
        Dtype::Bfloat16,
        "a bfloat16 input"
    );
}

/// A block added after a stack was built is in the next stack: the stack is kept between mixes, and
/// a stale one would drop the block a boundary layer just added from every later mix.
#[test]
fn a_block_added_after_a_stack_is_in_the_next_one() {
    let block = |v: f32| Array::from_slice(&[v; 16], &[1, 2, 8]);
    let mut blocks = super::model::Blocks::default();
    assert!(blocks.stacked().unwrap().is_none(), "no blocks, no stack");
    blocks.push(block(1.0));
    assert_eq!(blocks.stacked().unwrap().unwrap().shape(), &[2, 1, 8]);
    blocks.push(block(2.0));
    let stacked = blocks.stacked().unwrap().unwrap().clone();
    assert_eq!(stacked.shape(), &[2, 2, 8], "the new block is in the stack");
    assert_eq!(
        host_f32(&stacked)[8..16],
        [2.0; 8],
        "after the first, in order"
    );
    // A copy keeps its own list: the prelude's blocks are restored for each pass of the loop.
    let mut other = blocks.clone();
    other.push(block(3.0));
    assert_eq!(other.stacked().unwrap().unwrap().shape(), &[2, 3, 8]);
    assert_eq!(blocks.stacked().unwrap().unwrap().shape(), &[2, 2, 8]);
}

/// The regions `fused.rs` compiles, under the names it counts them by.
const REGIONS: [&str; 10] = [
    "swiglu",
    "expert scale",
    "local projection",
    "global projection",
    "conv residual",
    "conv next",
    "mix messages",
    "attention-residual mix",
    "attention gate",
    "moe combine",
];

/// Runs `f` with the kernels (the mix, the router, the convolution, the local projection and the loop
/// message mix) off. The
/// compiled regions are an `Optimization`: bit for bit the plain ops, and the compiled
/// attention-residual mix, convolutions and local projection are the forms a pass takes when their
/// kernels are off. The tests of that contract compare the composed forms, which the kernels replace
/// when they are on (as they are by default).
fn without_kernels<R>(f: impl FnOnce() -> R) -> R {
    super::mix_kernel::kernel::with(false, || {
        super::route_kernel::kernel::with(false, || {
            super::conv_kernel::kernel::with(false, || {
                super::project_kernel::kernel::with(false, || {
                    super::loop_kernel::kernel::with(false, f)
                })
            })
        })
    })
}

/// How many times each region has been served since `before`.
fn served_since(before: &BTreeMap<&'static str, usize>) -> Vec<(&'static str, usize)> {
    let now = super::fused::served();
    REGIONS
        .into_iter()
        .map(|name| {
            let then = before.get(name).copied().unwrap_or(0);
            (name, now.get(name).copied().unwrap_or(0) - then)
        })
        .collect()
}

fn assert_every_region_served(label: &str, before: &BTreeMap<&'static str, usize>) {
    for (name, ran) in served_since(before) {
        assert!(ran > 0, "{label}: the {name} region was never served");
    }
}

/// The compiled regions (`fused.rs`) run the plain ops' arithmetic in the same order and dtypes:
/// the same steps with them on and off give the same logits (bit for bit on the replica; the bound
/// allows float noise on another GPU), over single tokens and over blocks of rows, with the loop
/// controllers' bf16 rounding off (the parity replica) and on (as serving runs them). Every region
/// is also served: a run with them on counts calls of each, one with them off counts none. Both
/// models load in one process, the second after the first has compiled its regions.
#[test]
fn the_compiled_regions_give_the_logits_the_plain_ops_give() {
    without_kernels(|| {
        for (label, model) in [
            ("replica", load_replica()),
            ("rounded replica", load_replica_rounded()),
        ] {
            let before = super::fused::served();
            let off = steps_with(&model, false);
            assert_eq!(
                super::fused::served(),
                before,
                "{label}: the plain run served a region"
            );
            let on = steps_with(&model, true);
            assert_every_region_served(label, &before);
            assert_same_logits(&format!("{label}, token by token"), &off.0, &on.0);
            assert_same_logits(&format!("{label}, in blocks"), &off.1, &on.1);
        }
    });
}

/// A full prefill chunk (`PREFILL_CHUNK` rows) takes the compiled regions and gives the plain ops'
/// logits. A pass one row shorter or longer, and a run with `LUMEN_INKLING2_FUSE_PREFILL` off, serve
/// none of the regions that compile per shape (the shapeless swiglu and expert scale serve every
/// length), so a long prompt adds one compiled shape a region and its tail chunk stays plain. The
/// Metal kernels are made for a few rows: a chunk never launches one, with them on.
#[test]
fn a_full_prefill_chunk_takes_the_compiled_regions() {
    const PER_SHAPE: [&str; 8] = [
        "local projection",
        "global projection",
        "conv residual",
        "conv next",
        "mix messages",
        "attention-residual mix",
        "attention gate",
        "moe combine",
    ];
    let rows = super::backend::PREFILL_CHUNK;
    let model = load_replica();
    let base = prompt_ids(&reference("outputs.safetensors"));
    let ids = |n: usize| -> Vec<u32> { (0..n).map(|i| base[i % base.len()]).collect() };
    let logits = |n: usize, fused: bool, prefill: bool| {
        super::fused::fuse::with(fused, || {
            super::fused::fuse_prefill::with(prefill, || {
                let mut cache = model.make_cache();
                host_f32(&model.forward(&ids(n), &mut cache, true).unwrap())
            })
        })
    };
    let per_shape = |before: &BTreeMap<&'static str, usize>| -> usize {
        served_since(before)
            .into_iter()
            .filter(|(name, _)| PER_SHAPE.contains(name))
            .map(|(_, ran)| ran)
            .sum()
    };
    without_kernels(|| {
        let plain = logits(rows, false, true);
        let before = super::fused::served();
        let compiled = logits(rows, true, true);
        for name in PER_SHAPE {
            let ran = served_since(&before)
                .into_iter()
                .find_map(|(n, ran)| (n == name).then_some(ran))
                .unwrap();
            assert!(ran > 0, "a full chunk never served the {name} region");
        }
        assert_same_logits("a full prefill chunk", &[plain], &[compiled]);
        let before = super::fused::served();
        logits(rows, true, false);
        assert_eq!(per_shape(&before), 0, "the flag is off");
        for n in [rows - 1, rows + 1] {
            let before = super::fused::served();
            logits(n, true, true);
            assert_eq!(per_shape(&before), 0, "a pass of {n} rows served a region");
        }
    });
    let launched = || {
        let [conv_a, conv_b] = super::conv_kernel::launches();
        [
            super::mix_kernel::launches(),
            super::route_kernel::launches(),
            super::project_kernel::launches(),
            super::loop_kernel::launches(),
            conv_a,
            conv_b,
        ]
    };
    let before = launched();
    logits(rows, true, true);
    assert_eq!(
        launched(),
        before,
        "a prefill chunk launched a decode kernel"
    );
}

/// The band mask kernel (`mask_kernel.rs`) gives the logits the composed mask gives, to the bit: a
/// pass of more than a decode step's rows, a second block after earlier keys, then single tokens,
/// with it on and off. A run with it on launches it, one with it off does not, and a single token
/// (a decode step) never does.
#[test]
fn the_band_mask_kernel_gives_the_logits_the_composed_mask_gives() {
    let model = load_replica();
    let base = prompt_ids(&reference("outputs.safetensors"));
    let ids = |n: usize| -> Vec<u32> { (0..n).map(|i| base[i % base.len()]).collect() };
    let run = |on: bool| {
        super::mask_kernel::kernel::with(on, || {
            let mut cache = model.make_cache();
            let first = host_f32(&model.forward(&ids(40), &mut cache, true).unwrap());
            let second = host_f32(&model.forward(&ids(24), &mut cache, true).unwrap());
            let launched = super::mask_kernel::launches();
            let singles: Vec<Vec<f32>> = ids(3)
                .into_iter()
                .map(|t| host_f32(&model.forward(&[t], &mut cache, true).unwrap()))
                .collect();
            assert_eq!(
                super::mask_kernel::launches(),
                launched,
                "a decode step launched the mask kernel"
            );
            (first, second, singles)
        })
    };
    let before = super::mask_kernel::launches();
    let off = run(false);
    assert_eq!(
        super::mask_kernel::launches(),
        before,
        "the kernel ran while it was off"
    );
    let on = run(true);
    assert!(
        super::mask_kernel::launches() > before,
        "the kernel never ran while it was on"
    );
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&off.0), bits(&on.0), "the first block's logits");
    assert_eq!(bits(&off.1), bits(&on.1), "the second block's logits");
    for (step, (a, b)) in off.2.iter().zip(&on.2).enumerate() {
        assert_eq!(bits(a), bits(b), "single token {step}'s logits");
    }
}

/// A loop revisit on a local layer projects each input with the columns it reads and not with one
/// stacked matmul of every column (`LoopColumns` in `model.rs`), and gives the stack's logits to
/// the bit: blocks of rows, a second block after earlier keys, then single tokens, with the
/// bf16 rounding of the loop controllers off and on. A block of `MIN_SLICED_ROWS` rows takes the
/// columns and one row fewer keeps the stack, so does a decode step and a run with the flag off.
#[test]
fn the_sliced_loop_projection_gives_the_stacked_logits_to_the_bit() {
    let base = prompt_ids(&reference("outputs.safetensors"));
    let ids = |n: usize| -> Vec<u32> { (0..n).map(|i| base[i % base.len()]).collect() };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    // 33 is above every GPU generation's vector limit in MLX (at most 33): written here as a number so
    // that lowering the constant fails this test.
    let min = 33usize;
    assert_eq!(super::model::MIN_SLICED_ROWS as usize, min);
    for (label, model) in [
        ("replica", load_replica()),
        ("rounded replica", load_replica_rounded()),
    ] {
        let run = |on: bool| {
            super::model::slice_loop_projection::with(on, || {
                let mut cache = model.make_cache();
                let mut sliced = Vec::new();
                let mut step = |tokens: Vec<u32>| {
                    let before = super::model::sliced_projections();
                    let logits = host_f32(&model.forward(&tokens, &mut cache, true).unwrap());
                    sliced.push(super::model::sliced_projections() - before);
                    bits(&logits)
                };
                let mut out = vec![step(ids(48)), step(ids(40))];
                out.push(step(ids(min - 1)));
                out.push(step(ids(min)));
                for t in ids(3) {
                    out.push(step(vec![t]));
                }
                (out, sliced)
            })
        };
        let (off, off_sliced) = run(false);
        assert!(
            off_sliced.iter().all(|&n| n == 0),
            "{label}: the stack was off the columns while the flag was off: {off_sliced:?}"
        );
        let (on, on_sliced) = run(true);
        assert!(
            on_sliced[0] > 0 && on_sliced[1] > 0,
            "{label}: a block of rows never took the columns: {on_sliced:?}"
        );
        assert_eq!(
            on_sliced[2],
            0,
            "{label}: {} rows took the columns",
            min - 1
        );
        assert_eq!(on_sliced[3], on_sliced[0], "{label}: {min} rows");
        assert!(
            on_sliced[4..].iter().all(|&n| n == 0),
            "{label}: a decode step took the columns: {on_sliced:?}"
        );
        for (n, (a, b)) in off.iter().zip(&on).enumerate() {
            assert_eq!(a, b, "{label}: step {n}'s logits differ");
        }
    }
}

/// The replica with other clip thresholds in its config: the same shapes and weights, other
/// constants for the compiled projection regions. The directory lives as long as the returned guard.
fn load_replica_with_clips(qk: f32, rel: f32) -> (Inkling2Model, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let config = std::fs::read_to_string(fixture_dir().join("config.json")).expect("config.json");
    let edit = |text: &str, key: &str, value: f32| {
        let at = text.find(&format!("\"{key}\":")).expect("the key is there");
        let end = at + text[at..].find(',').expect("the value ends");
        format!("{}\"{key}\": {value:?}{}", &text[..at], &text[end..])
    };
    let config = edit(
        &edit(&config, "qk_l2_clip_threshold", qk),
        "rel_l2_clip_threshold",
        rel,
    );
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    std::fs::copy(
        fixture_dir().join("model.safetensors"),
        dir.path().join("model.safetensors"),
    )
    .unwrap();
    let model = Inkling2Model::load(
        dir.path(),
        LoadOptions {
            round_loop_mix: true,
        },
    )
    .expect("load the replica with other clips");
    (model, dir)
}

/// The largest difference between two runs' logits (finite entries).
fn worst_difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y))
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// A compiled region is keyed on the constants it was traced with, so a model whose layers have
/// other constants (here other clip thresholds, with the same shapes MLX also keys on) gets graphs
/// of its own in the same process, and the first model's are untouched. Run in the order A, B, A,
/// each region is served compiled for B, B's compiled logits equal its plain ones, and A's logits
/// are the same before and after B ran. (RED if the constants were left out of the key: B would
/// replay A's graphs, or A the ones B traced.) The configs do differ: the clip thresholds move the
/// logits, so the test cannot pass by the two models computing the same thing.
#[test]
fn a_model_with_other_constants_is_served_graphs_of_its_own() {
    without_kernels(|| {
        let a = load_replica_rounded();
        let (b, _dir) = load_replica_with_clips(0.4, 0.2);
        let a_first = steps_with(&a, true);
        let before_b = super::fused::served();
        let b_compiled = steps_with(&b, true);
        assert_every_region_served("the second model", &before_b);
        let a_again = steps_with(&a, true);
        let b_plain = steps_with(&b, false);
        assert_same_logits("the second model, compiled", &b_plain.0, &b_compiled.0);
        assert_same_logits(
            "the second model, compiled, in blocks",
            &b_plain.1,
            &b_compiled.1,
        );
        assert_same_logits(
            "the first model after the second ran",
            &a_first.0,
            &a_again.0,
        );
        assert!(
            worst_difference(&a_first.0, &b_compiled.0) > 1e-3,
            "the clip thresholds move nothing, so this test proves nothing"
        );
    });
}

/// A block's mask geometry is shared by the layer visits of a step (`ops::band_geometry`): a sliding
/// and a global layer on the same shapes, called alternately with the geometries kept, give what each
/// gives with none kept. (RED if the sharing keyed on the shapes alone: the second kind would read
/// the first's window.)
#[test]
fn a_blocks_mask_geometry_is_shared_only_by_layers_that_would_build_the_same() {
    use super::ops::{banded_sink_attention, forget_band_geometry};
    let filled = |n: usize, mul: usize, shape: &[i32]| {
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * mul + 3) % 101) as f32 / 50.0 - 1.0)
            .collect();
        Array::from_slice(&data, shape)
    };
    let (b, hq, hkv, d, length, s, r) = (1, 4, 2, 8, 3, 11, 5);
    let q = filled((b * hq * length * d) as usize, 7919, &[b, hq, length, d]);
    let k = filled((b * hkv * s * d) as usize, 6073, &[b, hkv, s, d]);
    let v = filled((b * hkv * s * d) as usize, 4421, &[b, hkv, s, d]);
    let rel = filled((b * length * hq * r) as usize, 3331, &[b, length, hq, r]);
    let sink = filled((b * length * hq) as usize, 1229, &[b, length, hq]);
    let run = |window: usize| {
        let out = banded_sink_attention(&q, &k, &v, &rel, &sink, 0.35, window).unwrap();
        host_f32(&out)
    };
    forget_band_geometry();
    let sliding = run(r as usize);
    forget_band_geometry();
    let global = run(0);
    let alone = (sliding, global);
    forget_band_geometry();
    let interleaved = [run(r as usize), run(0), run(r as usize), run(0)];
    assert_eq!(interleaved[0], alone.0, "sliding, first");
    assert_eq!(interleaved[1], alone.1, "global after sliding");
    assert_eq!(interleaved[2], alone.0, "sliding after global");
    assert_eq!(interleaved[3], alone.1, "global, again");
    assert_ne!(alone.0, alone.1, "the two kinds are told apart by the data");
}

// ---- the window KV cache -----------------------------------------------------------------------

/// A sequence that does not repeat within the lengths these tests feed (the 48-token prompt of the
/// replica would, and a repeating input could hide a window that reads the wrong rows).
fn long_ids(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 31 + i / 5 * 17 + 3) % 250) as u32)
        .collect()
}

fn bits_of(logits: &Array) -> Vec<u32> {
    host_f32(logits).iter().map(|x| x.to_bits()).collect()
}

/// The rows a sliding-window visit's cache holds at most between two growths: what it keeps (the
/// replica's window of 16 less one) and one growth step of the cache, which a pass of up to 256
/// rows asks for.
const WINDOW_BUFFER_ROWS: usize = 15 + crate::native_cache::KV_CACHE_STEP;

/// The rows the first sliding-window visit holds: the visits of the loop core are the same kind,
/// and the first one is on layer 0.
fn local_rows(cache: &super::model::Inkling2Cache) -> usize {
    cache.rows_held().unwrap()[0]
}

/// RED before the window cache: every sliding-window visit held every token of the sequence, 836
/// rows here against the 271 of the window and a growth step, so forty of the 48 visits grew with
/// the sequence. The logits are the full cache's to the bit: a pass of exactly the first buffer's
/// size and single tokens after it (the first of them outgrows the buffer, so a decode step is the
/// pass that trims), a longer pass, passes that do not meet the growth steps, single tokens again.
#[test]
fn the_window_cache_gives_the_full_cache_logits_to_the_bit_in_a_fraction_of_the_rows() {
    let model = load_replica();
    let ids = long_ids(900);
    let run = |on: bool| {
        super::model::window_kv::with(on, || {
            let mut cache = model.make_cache();
            let mut out = Vec::new();
            let mut at = 0;
            let mut feed = |cache: &mut super::model::Inkling2Cache, n: usize| {
                let logits = model.forward(&ids[at..at + n], cache, true).unwrap();
                at += n;
                out.push(bits_of(&logits));
            };
            feed(&mut cache, 256);
            for _ in 0..20 {
                feed(&mut cache, 1);
            }
            feed(&mut cache, 240);
            for _ in 0..3 {
                feed(&mut cache, 100);
            }
            for _ in 0..20 {
                feed(&mut cache, 1);
            }
            (out, cache.rows_held().unwrap(), cache.len())
        })
    };
    let (full, full_rows, full_len) = run(false);
    let (windowed, rows, len) = run(true);
    assert_eq!((len, full_len), (836, 836));
    assert!(
        full_rows.iter().all(|&r| r == 836),
        "with the flag off every visit holds the sequence: {full_rows:?}"
    );
    assert_eq!(
        rows.iter().filter(|&&r| r == 836).count(),
        8,
        "the eight global visits keep everything: {rows:?}"
    );
    assert!(
        rows.iter().filter(|&&r| r != 836).count() == 40
            && rows
                .iter()
                .filter(|&&r| r != 836)
                .all(|&r| r <= WINDOW_BUFFER_ROWS),
        "the forty sliding-window visits hold at most {WINDOW_BUFFER_ROWS} rows: {rows:?}"
    );
    for (step, (a, b)) in full.iter().zip(&windowed).enumerate() {
        assert_eq!(a, b, "step {step}'s logits differ from the full cache's");
    }
}

/// A rewind point carries the rows a sliding-window visit needs to go back to it: the reply that
/// followed pushed them out of the live cache (400 tokens against a window of 16), so a rewind
/// that only cut the cache back would find them gone. Two points a token apart (the backend
/// records `prompt - 1` and `prompt`), the later one first and then the earlier, each followed by
/// a pass and single tokens: the full cache's logits to the bit.
#[test]
fn a_rewind_point_brings_back_the_window_a_long_reply_trimmed() {
    let model = load_replica();
    let ids = long_ids(1000);
    let run = |on: bool| {
        super::model::window_kv::with(on, || {
            let mut cache = model.make_cache();
            for chunk in ids[..499].chunks(100) {
                model.advance(chunk, &mut cache).unwrap();
            }
            let early = cache.rewind_point().unwrap();
            model.advance(&ids[499..500], &mut cache).unwrap();
            let late = cache.rewind_point().unwrap();
            // The reply: passes enough to outgrow the buffer and let go of the window the points
            // were taken at.
            for chunk in ids[500..900].chunks(40) {
                model.advance(chunk, &mut cache).unwrap();
            }
            assert!(
                !on || local_rows(&cache) < 400,
                "the reply trimmed the window cache"
            );
            let mut out = Vec::new();
            for (len, point) in [(500, &late), (499, &early)] {
                cache.rewind(len, point).unwrap();
                assert_eq!(cache.len(), len);
                out.push(bits_of(
                    &model.forward(&ids[900..940], &mut cache, true).unwrap(),
                ));
                for &t in &ids[940..950] {
                    out.push(bits_of(&model.forward(&[t], &mut cache, true).unwrap()));
                }
            }
            out
        })
    };
    // The point's window is the cache's, so the flag off has no window to bring back and the
    // full cache is the oracle.
    let full = run(false);
    let windowed = run(true);
    assert_eq!(full.len(), windowed.len());
    for (step, (a, b)) in full.iter().zip(&windowed).enumerate() {
        assert_eq!(a, b, "step {step}'s logits differ from the full cache's");
    }
}

/// A rewind goes back, not forward, and to the length its point was taken at: a cache that took
/// any point would put the convolution states of another length under the sequence. Run with the
/// window on and off: with it on the window's own end is a second check that refuses the same
/// point, so only the full cache, where nothing else knows the point's length, sees the first.
#[test]
fn a_rewind_point_is_taken_back_to_its_own_length_and_no_further() {
    let model = load_replica();
    let ids = long_ids(400);
    for on in [true, false] {
        super::model::window_kv::with(on, || {
            let mut cache = model.make_cache();
            model.advance(&ids[..300], &mut cache).unwrap();
            let at_300 = cache.rewind_point().unwrap();
            model.advance(&ids[300..320], &mut cache).unwrap();
            let at_320 = cache.rewind_point().unwrap();
            assert!(
                cache.rewind(300, &at_320).is_err(),
                "window {on}: a point of another length"
            );
            assert!(
                cache.rewind(320, &at_300).is_err(),
                "window {on}: a point of another length"
            );
            assert_eq!(
                cache.len(),
                320,
                "window {on}: the refusals changed nothing"
            );
            cache.rewind(300, &at_300).unwrap();
            assert!(
                cache.rewind(320, &at_320).is_err(),
                "window {on}: the cache is at 300 and cannot go back to 320"
            );
            assert_eq!(cache.len(), 300);
        });
    }
}

/// A verify block of 8 rolled back by 1 to 7 tokens, where the block is the pass that outgrows the
/// window cache's buffer: the pass trims the window while it appends the block, and the rollback
/// takes some of the block back and none of the kept rows. Each epoch brings a sliding-window
/// visit to 3 rows short of its buffer's size, so the verify that follows is that pass, then
/// rolls back a different number of tokens. Each block's logits, and the length, are the full
/// cache's.
#[test]
fn a_rollback_across_the_trim_of_the_window_gives_the_full_cache_logits() {
    let model = load_replica();
    let ids = long_ids(1800);
    let run = |on: bool| {
        super::model::window_kv::with(on, || {
            let mut cache = model.make_cache();
            // A first pass of 255 rows makes a buffer of 256; `held` follows what a sliding-window
            // visit holds, and `cap` the buffer it holds it in (a trim builds the window and a
            // growth step).
            model.advance(&ids[..255], &mut cache).unwrap();
            let (mut pos, mut held, mut cap) = (255usize, 255usize, 256usize);
            let mut out = Vec::new();
            let mut trims = 0;
            for epoch in 0..5usize {
                if epoch > 0 {
                    let room = cap - 3 - held;
                    model.advance(&ids[pos..pos + room], &mut cache).unwrap();
                    pos += room;
                    held += room;
                }
                for round in 0..4usize {
                    let (logits, _) = model.verify(&ids[pos..pos + 8], &mut cache, &[5]).unwrap();
                    out.push(bits_of(&logits));
                    if held + 8 > cap {
                        (held, cap) = (15 + 8, WINDOW_BUFFER_ROWS);
                        trims += 1;
                    } else {
                        held += 8;
                    }
                    let rejected = 1 + (epoch * 4 + round) % 7;
                    cache.rollback(rejected).unwrap();
                    held -= rejected;
                    pos += 8 - rejected;
                    assert_eq!(cache.len(), pos);
                    if on {
                        assert_eq!(local_rows(&cache), held, "epoch {epoch}, round {round}");
                    }
                }
            }
            out.push(bits_of(
                &model.forward(&ids[pos..pos + 6], &mut cache, true).unwrap(),
            ));
            (out, cache.len(), trims)
        })
    };
    let (full, full_len, _) = run(false);
    let (windowed, len, trims) = run(true);
    assert_eq!(len, full_len);
    assert_eq!(trims, 5, "a verify block trimmed the window once an epoch");
    for (step, (a, b)) in full.iter().zip(&windowed).enumerate() {
        assert_eq!(a, b, "block {step}'s logits differ from the full cache's");
    }
}

// ---- the quantized global KV cache -------------------------------------------------------------

fn quantized(model: &Inkling2Model, bits: i32) -> super::model::Inkling2Cache {
    model.make_cache_with(Some(QuantSpec {
        bits,
        group_size: 32,
    }))
}

/// The residual stream after the first global layer (the stream entering visit 6) of a pass of
/// `tail` tokens fed after `head` tokens, from a quantized cache and a bfloat16 one: (the
/// largest difference over the stream's largest value, the smallest cosine of a token's row).
/// `head` of 0 is a prefill, and a pass of more rows than a decode step runs the dequantized
/// route; a short pass after a head runs the explicit scores over the quantized rows.
fn first_global_stream(model: &Inkling2Model, bits: i32, head: usize, tail: usize) -> (f32, f32) {
    let ids = long_ids(head + tail);
    let capture = |mut cache: super::model::Inkling2Cache| {
        if head > 0 {
            model.advance(&ids[..head], &mut cache).unwrap();
        }
        let (_, streams) = model.forward_captured(&ids[head..], &mut cache).unwrap();
        host_f32(&streams[6])
    };
    let (got, want) = (
        capture(quantized(model, bits)),
        capture(model.make_cache_with(None)),
    );
    let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let (max_abs, min_cos) = compare(&got, &want, model.args().hidden_size);
    (max_abs / scale, min_cos)
}

/// What 8 and 4 bits cost the stream where the quantized rows are first read: right after the
/// first global layer, before anything downstream can amplify it. The replica has random weights
/// and a top-4-of-16 router, so a rounding that moves a routing score across a tie sends a token
/// to another expert and the stream away from the dense one by an arbitrary amount a few layers
/// on (the logits of the 8-bit cache after 200 tokens have a worst row at cosine 0.91): the
/// layers after this one say nothing about the attention.
///
/// Random weights make the attention a weak instrument too. A planted fault, the softmax scale
/// 1.3 times too large in the explicit-scores form, moves the 8-bit stream of a decode step from
/// 3e-5 to 5e-4 and the 4-bit one not at all beyond its own rounding (3e-4 to 5e-4), so the 8-bit
/// bounds sit between the two; `quant_attention`'s own tests see the same fault by a wide margin
/// and are the ones that pin the arithmetic.
#[test]
fn a_quantized_global_cache_moves_the_stream_after_its_first_layer_by_no_more_than_its_width() {
    let model = load_replica();
    // (head, tail): a prefill, a decode step and a verify block after 200 tokens.
    for (head, tail) in [(0, 200), (200, 1), (200, 4)] {
        for (bits, max_rel, min_cos) in [(8, 2e-4, 0.999_999), (4, 5e-3, 0.9999)] {
            let (rel, cos) = first_global_stream(&model, bits, head, tail);
            eprintln!("{bits} bits, {head} + {tail}: rel max diff {rel:.3e}, min cos {cos:.7}");
            assert!(
                rel < max_rel && cos > min_cos,
                "{bits} bits, {head} + {tail}: {rel}, {cos}"
            );
        }
    }
}

/// Before the first global layer nothing is quantized: the stream entering visit 5 is the dense
/// cache's to the bit.
#[test]
fn the_stream_before_the_first_global_layer_is_the_dense_one_to_the_bit() {
    let model = load_replica();
    let ids = long_ids(120);
    let run = |mut cache: super::model::Inkling2Cache| {
        let (_, streams) = model.forward_captured(&ids, &mut cache).unwrap();
        streams[..=5].iter().map(bits_of).collect::<Vec<_>>()
    };
    assert_eq!(run(quantized(&model, 4)), run(model.make_cache_with(None)));
}

/// Only the eight global visits quantize: every other visit holds what it held, and the global
/// ones hold the sequence in a third of the bytes or less.
#[test]
fn only_the_global_visits_are_quantized_and_they_hold_fewer_bytes() {
    let model = load_replica();
    let ids = long_ids(300);
    let (mut dense, mut packed) = (model.make_cache_with(None), quantized(&model, 4));
    for chunk in ids.chunks(100) {
        model.advance(chunk, &mut dense).unwrap();
        model.advance(chunk, &mut packed).unwrap();
    }
    assert_eq!(packed.len(), 300);
    assert_eq!(packed.rows_held().unwrap(), dense.rows_held().unwrap());
    let (before, after) = (dense.kv_bytes().unwrap(), packed.kv_bytes().unwrap());
    assert!(after < before, "{after} bytes against {before}");
    // Eight global visits of 300 rows are the part that shrinks; the forty windowed ones are the
    // same bytes either way.
    let global_dense = 8 * 300 * 2 * (2 * 32) * 4;
    assert!(before - after > global_dense / 2, "{}", before - after);
}

/// A verify pass rolled back leaves a quantized cache where a prefill of the kept tokens does:
/// the rows past them are cut off (the next write overwrites them).
#[test]
fn a_rolled_back_verify_pass_leaves_a_quantized_cache_where_a_shorter_prefill_does() {
    let model = load_replica();
    let ids = long_ids(120);
    let (start, block) = (60usize, 8usize);
    for kept in [1usize, 3, 8] {
        let mut cache = quantized(&model, 8);
        model.advance(&ids[..start], &mut cache).unwrap();
        let (logits, _) = model
            .verify(&ids[start..start + block], &mut cache, &[5])
            .unwrap();
        logits.eval().unwrap();
        cache.rollback(block - kept).expect("rollback");
        assert_eq!(cache.len(), start + kept);
        let mut fresh = quantized(&model, 8);
        model.advance(&ids[..start + kept], &mut fresh).unwrap();
        let next = &ids[start + block..start + block + 4];
        let a = model.forward(next, &mut cache, false).unwrap();
        let b = model.forward(next, &mut fresh, false).unwrap();
        let live = model.args().unpadded_vocab_size;
        let strip = |x: &Array| -> Vec<f32> {
            host_f32(x)
                .chunks(model.args().vocab_size)
                .flat_map(|r| r[..live].iter().copied())
                .collect()
        };
        let (max_abs, min_cos) = compare(&strip(&a), &strip(&b), live);
        eprintln!("kept {kept}: max |diff| {max_abs:.2e}, min cosine {min_cos:.7}");
        assert!(
            max_abs < 3e-3 && min_cos > 0.999_99,
            "kept {kept}: {max_abs}, {min_cos}"
        );
    }
}

/// A rewind of a quantized cache is the same cache the sequence had at the point: what follows
/// it gives the logits of a cache that never went past, to the bit (the rows are quantized one
/// way, whichever pass wrote them).
#[test]
fn a_rewound_quantized_cache_gives_the_logits_of_one_that_never_went_past() {
    let model = load_replica();
    let ids = long_ids(500);
    let mut cache = quantized(&model, 4);
    for chunk in ids[..300].chunks(100) {
        model.advance(chunk, &mut cache).unwrap();
    }
    let point = cache.rewind_point().unwrap();
    for chunk in ids[300..420].chunks(40) {
        model.advance(chunk, &mut cache).unwrap();
    }
    cache.rewind(300, &point).unwrap();
    assert_eq!(cache.len(), 300);
    let mut fresh = quantized(&model, 4);
    for chunk in ids[..300].chunks(100) {
        model.advance(chunk, &mut fresh).unwrap();
    }
    for (step, next) in [&ids[420..460], &ids[460..461], &ids[461..465]]
        .into_iter()
        .enumerate()
    {
        let a = bits_of(&model.forward(next, &mut cache, true).unwrap());
        let b = bits_of(&model.forward(next, &mut fresh, true).unwrap());
        assert_eq!(a, b, "step {step}");
    }
}
