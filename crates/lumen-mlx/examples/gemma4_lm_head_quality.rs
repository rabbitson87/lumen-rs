//! How far a 4-bit copy of Gemma 4's tied LM head moves the model's predictions from the 8-bit
//! head it is made from (`LUMEN_GEMMA4_LM_HEAD_4BIT`).
//!
//! ```text
//! LUMEN_KV_DISK=0 cargo run --release -p lumen-mlx --features mlx-native \
//!     --example gemma4_lm_head_quality -- <model_dir> <text files...> \
//!     [--tokens 4096] [--chunk 512] [--out quality.tsv]
//! ```
//!
//! Loads the model once and builds every 4-bit copy (`LmHead4BitFormat::ALL`). Each text is
//! tokenized (BOS first), cut to its first `--tokens` tokens and teacher-forced through one prompt
//! cache in `--chunk`-token forwards. At every position the post-final-norm hidden state is
//! taken once and each head is applied to it, then the softcap, so the heads are compared on the
//! very same states: nothing but the head differs.
//!
//! Per text and overall, each candidate against the 8-bit head:
//! - `top-1`: how often the candidate's top token is the reference's;
//! - `KL`: mean KL(reference ‖ candidate) over the full vocabulary, in f32;
//! - `ppl`: perplexity of the text's own next token, under the reference and the candidate;
//! - `gap`: where the top tokens differ, the reference's log-prob of its own top token minus its
//!   log-prob of the candidate's (median and 90th percentile). A small gap is a near-tie broken
//!   the other way; a large one, a real miss;
//! - `max|Δ|`: the largest logit difference.
//!
//! The first candidate is the 8-bit head itself, applied a second time to the same states: the
//! harness check, which must read 100%, KL 0 and Δ 0. On each text's first chunk the run also
//! checks that the head applied to those states gives, bit for bit, the logits `forward` serves,
//! so the reference is the production path's. `--out` writes the same table as a TSV, one row per
//! (text or `overall`, candidate).

#[cfg(not(feature = "mlx-native"))]
fn main() {
    eprintln!("rebuild with --features mlx-native");
}

#[cfg(feature = "mlx-native")]
fn main() -> anyhow::Result<()> {
    imp::run()
}

#[cfg(feature = "mlx-native")]
mod imp {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use anyhow::{Context, Result, anyhow, bail};
    use lumen_mlx::TextTokenizer;
    use lumen_mlx::gemma4::{LmHead4Bit, LmHead4BitFormat, NativeGemma4Model, TOK_BOS};
    use mlx_rs::ops::indexing::{IndexOp, argmax_axis};
    use mlx_rs::{Array, Dtype};

    /// Positions whose logits are scored at a time: one such row block is 64 MB in f32 for a
    /// 262,144-token vocabulary, and a few live at once.
    const ROWS: i32 = 64;

    struct Args {
        model_dir: PathBuf,
        texts: Vec<PathBuf>,
        tokens: usize,
        chunk: usize,
        out: Option<PathBuf>,
    }

    fn parse_args() -> Result<Args> {
        let mut positional = Vec::new();
        let (mut tokens, mut chunk, mut out) = (4096, 512, None);
        let mut argv = std::env::args().skip(1);
        while let Some(arg) = argv.next() {
            let mut value = || argv.next().ok_or_else(|| anyhow!("{arg} needs a value"));
            match arg.as_str() {
                "--tokens" => tokens = value()?.parse().context("--tokens")?,
                "--chunk" => chunk = value()?.parse().context("--chunk")?,
                "--out" => out = Some(PathBuf::from(value()?)),
                flag if flag.starts_with("--") => bail!("unknown argument {flag:?}"),
                _ => positional.push(PathBuf::from(arg)),
            }
        }
        if positional.len() < 2 || tokens < 2 || chunk == 0 {
            bail!(
                "usage: gemma4_lm_head_quality <model_dir> <text files...> [--tokens N >= 2] \
                 [--chunk N >= 1] [--out file.tsv]"
            );
        }
        let model_dir = positional.remove(0);
        Ok(Args {
            model_dir,
            texts: positional,
            tokens,
            chunk,
            out,
        })
    }

    /// A head under test: the 8-bit head again (`copy` none) or a 4-bit copy.
    struct Candidate {
        name: &'static str,
        copy: Option<LmHead4Bit>,
    }

    /// One candidate against the reference over a set of positions.
    #[derive(Clone, Default)]
    struct Tally {
        positions: usize,
        agree: usize,
        kl_sum: f64,
        nll_ref: f64,
        nll_cand: f64,
        /// Reference log-prob gaps at the positions where the top tokens differ.
        gaps: Vec<f32>,
        max_dlogit: f32,
    }

    impl Tally {
        fn merge(&mut self, other: &Tally) {
            self.positions += other.positions;
            self.agree += other.agree;
            self.kl_sum += other.kl_sum;
            self.nll_ref += other.nll_ref;
            self.nll_cand += other.nll_cand;
            self.gaps.extend_from_slice(&other.gaps);
            self.max_dlogit = self.max_dlogit.max(other.max_dlogit);
        }

        /// `(median, 90th percentile)` of the disagreement gaps, if there are any.
        fn gap_quantiles(&self) -> Option<(f32, f32)> {
            let mut g = self.gaps.clone();
            if g.is_empty() {
                return None;
            }
            g.sort_by(f32::total_cmp);
            let at = |q: f64| g[((g.len() - 1) as f64 * q).round() as usize];
            Some((at(0.5), at(0.9)))
        }

        fn cells(&self) -> [String; 9] {
            let n = self.positions.max(1) as f64;
            let (median, p90) = self
                .gap_quantiles()
                .map_or(("-".into(), "-".into()), |(m, p)| {
                    (format!("{m:.4}"), format!("{p:.4}"))
                });
            [
                self.positions.to_string(),
                format!("{:.2}", 100.0 * self.agree as f64 / n),
                format!("{:.6}", self.kl_sum / n),
                format!("{:.4}", (self.nll_ref / n).exp()),
                format!("{:.4}", (self.nll_cand / n).exp()),
                (self.positions - self.agree).to_string(),
                median,
                p90,
                format!("{:.4}", self.max_dlogit),
            ]
        }
    }

    const HEADER: [&str; 11] = [
        "scope",
        "head",
        "positions",
        "top1_pct",
        "mean_kl",
        "ppl_ref",
        "ppl_cand",
        "misses",
        "gap_median",
        "gap_p90",
        "max_abs_dlogit",
    ];

    fn f32_values(a: &Array) -> Result<Vec<f32>> {
        let a = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
        a.eval()?;
        Ok(a.as_slice::<f32>().to_vec())
    }

    fn u32_values(a: &Array) -> Result<Vec<u32>> {
        let a = a.as_dtype(Dtype::Uint32)?.reshape(&[-1])?;
        a.eval()?;
        Ok(a.as_slice::<u32>().to_vec())
    }

    /// `[1, r, V]` logits as `[r, V]` f32 and their log-softmax.
    fn log_probs(logits: &Array, r: i32) -> Result<(Array, Array)> {
        let logits = logits.as_dtype(Dtype::Float32)?.reshape(&[r, -1])?;
        let lse = logits.logsumexp_axis(-1, true)?;
        let lp = logits.subtract(&lse)?;
        Ok((logits, lp))
    }

    /// Scores `h` (`[1, r, hidden]`, the positions predicting `targets`) under every candidate.
    fn score_rows(
        model: &NativeGemma4Model,
        h: &Array,
        targets: &[u32],
        candidates: &[Candidate],
        tallies: &mut [Tally],
    ) -> Result<()> {
        let r = targets.len() as i32;
        let targets = Array::from_slice(targets, &[r, 1]);
        let (ref_logits, ref_lp) = log_probs(&model.lm_head_logits(h, None)?, r)?;
        let ref_top = argmax_axis(&ref_logits, -1, true)?;
        let ref_p = ref_lp.exp()?;
        let ref_top_lp = ref_lp.take_along_axis(&ref_top, -1)?;
        let ref_nll = ref_lp.take_along_axis(&targets, -1)?.negative()?;
        mlx_rs::transforms::eval([
            &ref_logits,
            &ref_lp,
            &ref_top,
            &ref_p,
            &ref_top_lp,
            &ref_nll,
        ])?;
        let ref_tops = u32_values(&ref_top)?;
        let ref_nll = f32_values(&ref_nll)?;

        for (cand, tally) in candidates.iter().zip(tallies.iter_mut()) {
            let (logits, lp) = log_probs(&model.lm_head_logits(h, cand.copy.as_ref())?, r)?;
            let top = argmax_axis(&logits, -1, true)?;
            let kl = ref_p.multiply(ref_lp.subtract(&lp)?)?.sum_axis(-1, false)?;
            let nll = lp.take_along_axis(&targets, -1)?.negative()?;
            let gap = ref_top_lp.subtract(ref_lp.take_along_axis(&top, -1)?)?;
            let dmax = logits.subtract(&ref_logits)?.abs()?.max(false)?;
            mlx_rs::transforms::eval([&top, &kl, &nll, &gap, &dmax])?;
            let (top, kl, nll, gap) = (
                u32_values(&top)?,
                f32_values(&kl)?,
                f32_values(&nll)?,
                f32_values(&gap)?,
            );
            for i in 0..r as usize {
                tally.positions += 1;
                tally.kl_sum += f64::from(kl[i]);
                tally.nll_ref += f64::from(ref_nll[i]);
                tally.nll_cand += f64::from(nll[i]);
                if top[i] == ref_tops[i] {
                    tally.agree += 1;
                } else {
                    tally.gaps.push(gap[i]);
                }
            }
            tally.max_dlogit = tally.max_dlogit.max(f32_values(&dmax)?[0]);
        }
        Ok(())
    }

    /// Whether the logits `forward` serves for a text's first chunk are, bit for bit, the head
    /// applied to `h`, that chunk's hidden states: the reference this harness scores against is
    /// the production path's. The head is the one the forward reads (the load-time copy when
    /// `LUMEN_GEMMA4_LM_HEAD_4BIT` was on, else the 8-bit table).
    fn served_logits_match(model: &NativeGemma4Model, piece: &[u32], h: &Array) -> Result<()> {
        let served = model.forward(piece, &mut model.make_cache())?;
        let ours = model.lm_head_logits(h, model.lm_head_4bit())?;
        let bits = |a: &Array| a.view_dtype(Dtype::Uint16);
        let same = mlx_rs::ops::array_eq(bits(&served)?, bits(&ours)?, false)?;
        same.eval()?;
        if !same.item_cast::<bool>() {
            bail!(
                "the head on forward_hidden's states differs from the logits forward serves: \
                 the harness would not be scoring the production path"
            );
        }
        Ok(())
    }

    /// Teacher-forces `ids` and scores every position that has a next token.
    fn score_text(
        model: &NativeGemma4Model,
        ids: &[u32],
        chunk: usize,
        candidates: &[Candidate],
    ) -> Result<Vec<Tally>> {
        let mut tallies = vec![Tally::default(); candidates.len()];
        let (inputs, targets) = (&ids[..ids.len() - 1], &ids[1..]);
        let mut cache = model.make_cache();
        for (at, piece) in (0..).step_by(chunk).zip(inputs.chunks(chunk)) {
            let h = model.forward_hidden(piece, &mut cache)?;
            h.eval()?;
            if at == 0 {
                served_logits_match(model, piece, &h)?;
            }
            let len = piece.len() as i32;
            let mut row = 0;
            while row < len {
                let end = (row + ROWS).min(len);
                let rows = h.index((.., row..end, ..));
                let tgt = &targets[at + row as usize..at + end as usize];
                score_rows(model, &rows, tgt, candidates, &mut tallies)?;
                row = end;
            }
        }
        Ok(tallies)
    }

    fn print_table(candidates: &[Candidate], tallies: &[Tally]) {
        println!(
            "  {:<14} {:>9} {:>8} {:>10} {:>10} {:>10} {:>7} {:>9} {:>9} {:>9}",
            "head",
            "positions",
            "top-1 %",
            "mean KL",
            "ppl ref",
            "ppl cand",
            "misses",
            "gap med",
            "gap p90",
            "max|Δ|"
        );
        for (cand, tally) in candidates.iter().zip(tallies) {
            let c = tally.cells();
            println!(
                "  {:<14} {:>9} {:>8} {:>10} {:>10} {:>10} {:>7} {:>9} {:>9} {:>9}",
                cand.name, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
            );
        }
    }

    fn tsv_rows(tsv: &mut String, scope: &str, candidates: &[Candidate], tallies: &[Tally]) {
        for (cand, tally) in candidates.iter().zip(tallies) {
            let _ = writeln!(tsv, "{scope}\t{}\t{}", cand.name, tally.cells().join("\t"));
        }
    }

    fn file_name(path: &Path) -> String {
        path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into(),
        )
    }

    pub fn run() -> Result<()> {
        let args = parse_args()?;
        let tokenizer = TextTokenizer::from_file(args.model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("tokenizer: {e}"))?;
        let started = Instant::now();
        let model = NativeGemma4Model::load(&args.model_dir).context("load the checkpoint")?;
        println!(
            "loaded {} in {:.1} s",
            args.model_dir.display(),
            started.elapsed().as_secs_f64()
        );

        let mut candidates = vec![Candidate {
            name: "8-bit again",
            copy: None,
        }];
        for format in LmHead4BitFormat::ALL {
            let started = Instant::now();
            let copy = model.build_lm_head_4bit(format)?.ok_or_else(|| {
                anyhow!("the embedding is bf16 or 4-bit already: nothing to copy")
            })?;
            println!(
                "built {}: {} bytes ({:.1} MB) in {:.2} s",
                format.label(),
                copy.nbytes(),
                copy.nbytes() as f64 / 1e6,
                started.elapsed().as_secs_f64()
            );
            candidates.push(Candidate {
                name: format.label(),
                copy: Some(copy),
            });
        }

        let mut tsv = HEADER.join("\t") + "\n";
        let mut overall = vec![Tally::default(); candidates.len()];
        for path in &args.texts {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read {}", path.display()))?;
            let mut ids = vec![TOK_BOS];
            ids.extend(
                tokenizer
                    .encode_text(&text)
                    .map_err(|e| anyhow!("tokenize {}: {e}", path.display()))?,
            );
            ids.truncate(args.tokens);
            if ids.len() < 2 {
                bail!("{} has no text to score", path.display());
            }
            let started = Instant::now();
            let tallies = score_text(&model, &ids, args.chunk, &candidates)?;
            let scope = file_name(path);
            println!(
                "\n{scope}: {} tokens, {} positions scored in {:.1} s",
                ids.len(),
                ids.len() - 1,
                started.elapsed().as_secs_f64()
            );
            print_table(&candidates, &tallies);
            tsv_rows(&mut tsv, &scope, &candidates, &tallies);
            for (all, t) in overall.iter_mut().zip(&tallies) {
                all.merge(t);
            }
        }
        if args.texts.len() > 1 {
            println!("\noverall:");
            print_table(&candidates, &overall);
        }
        tsv_rows(&mut tsv, "overall", &candidates, &overall);

        let check = &overall[0];
        if check.agree != check.positions || check.kl_sum != 0.0 || check.max_dlogit != 0.0 {
            bail!(
                "harness check failed: the 8-bit head applied twice to the same states disagrees \
                 with itself ({} of {} positions, KL sum {}, max |Δ| {})",
                check.agree,
                check.positions,
                check.kl_sum,
                check.max_dlogit
            );
        }
        if let Some(out) = &args.out {
            std::fs::write(out, &tsv).with_context(|| format!("write {}", out.display()))?;
            println!("\nwrote {}", out.display());
        }
        Ok(())
    }
}
