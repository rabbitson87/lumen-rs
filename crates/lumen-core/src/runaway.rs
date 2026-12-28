//! Decode-loop runaway detector.
//!
//! Catches two pathological generation patterns that escape EOS guards:
//!
//! 1. **Single-token repeat** — same token emitted N times in a row
//!    (e.g. `the the the the ...`). Common quantization failure.
//!
//! 2. **N-gram cycle** — short cycle (`A B A B A B ...` or
//!    `당신의 선택은? 당신의 선택은? ...`) within a trailing window.
//!    Caught by counting occurrences of the trailing n-gram in the
//!    last K tokens.
//!
//! Default thresholds are loose enough that legitimate uses (poetry,
//! bulleted lists, tabular output) pass cleanly; they trip only on
//! degenerate loops. Tune via env vars at server start.
//!
//! [`ExactLoopDetector`] is the strict one, for a model whose good replies the
//! n-gram count would cut: it ends a reply only when nothing in the loop changes.

/// Detect repetition patterns in the recent decode trail.
///
/// Cheap (no allocation, O(window) per call) so the decode loop can
/// invoke it after every step. Construct once at the top of the
/// generate function and reuse across steps.
pub struct RunawayDetector {
    enabled: bool,
    /// Same token emitted this many times consecutively → trip.
    max_single_repeat: usize,
    /// Trailing window in which to look for n-gram cycles.
    ngram_window: usize,
    /// N-gram size to test (e.g. 4 catches `A B C D A B C D ...`).
    ngram_size: usize,
    /// Number of n-gram occurrences inside the window that constitutes
    /// a cycle. 8 means 8 repeats of the same n-gram in the trailing
    /// window — well outside any legitimate distribution.
    ngram_max_repeats: usize,
}

impl RunawayDetector {
    /// Construct from env. Returns a disabled detector when
    /// `LUMEN_RUNAWAY_DETECT=0` (default is enabled).
    pub fn from_env() -> Self {
        Self {
            enabled: detection_enabled(),
            max_single_repeat: env_usize("LUMEN_RUNAWAY_MAX_SINGLE_REPEAT", 64),
            ngram_window: env_usize("LUMEN_RUNAWAY_NGRAM_WINDOW", 128),
            ngram_size: env_usize("LUMEN_RUNAWAY_NGRAM", 4),
            ngram_max_repeats: env_usize("LUMEN_RUNAWAY_NGRAM_MAX_REPEATS", 8),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Check the trailing decode buffer. Returns a static reason
    /// string if a runaway pattern is detected, `None` otherwise.
    pub fn check(&self, recent: &[u32]) -> Option<&'static str> {
        if !self.enabled {
            return None;
        }
        if self.max_single_repeat > 0 && recent.len() >= self.max_single_repeat {
            let last = *recent.last().unwrap();
            let run = recent.iter().rev().take_while(|&&t| t == last).count();
            if run >= self.max_single_repeat {
                return Some("single-token repeat");
            }
        }
        let n = self.ngram_size;
        if n > 0 && self.ngram_max_repeats > 0 && recent.len() >= n * self.ngram_max_repeats {
            let window_start = recent.len().saturating_sub(self.ngram_window);
            let window = &recent[window_start..];
            if window.len() >= n {
                let tail = &window[window.len() - n..];
                let mut count = 0usize;
                let mut i = 0usize;
                while i + n <= window.len() {
                    if &window[i..i + n] == tail {
                        count += 1;
                        if count >= self.ngram_max_repeats {
                            return Some("n-gram cycle");
                        }
                    }
                    i += 1;
                }
            }
        }
        None
    }
}

/// A block that comes this often in a row is a loop. One more than 512, since tables of 256 or 512
/// equal entries are what people ask for.
pub const LOOP_ROUNDS: usize = 513;

/// Detects a reply that is stuck: its tail is one block said over and over, token for token.
///
/// This one guards the Qwen models. [`RunawayDetector`] counts a 4-gram inside a window, whatever
/// stands between two uses of it. Eight in 128 tokens is also a product of decimals, a price list
/// or a run of percentages, and for Qwen4 35B-A3B it cut good replies. In a real loop nothing
/// changes: of 1,374 kept replies of that model, the loops that never ended held 445 to 1,325
/// tokens of one block, the three that ended by themselves 98 at most, and no other text more
/// than 27.
///
/// The limit counts rounds and not tokens: a line that was asked for two hundred times, or a page
/// of equal cards, is any number of tokens long.
pub struct ExactLoopDetector {
    enabled: bool,
}

impl Default for ExactLoopDetector {
    /// On, whatever the environment says.
    fn default() -> Self {
        Self { enabled: true }
    }
}

impl ExactLoopDetector {
    /// On unless `LUMEN_RUNAWAY_DETECT` switches both detectors off. The n-gram thresholds are
    /// [`RunawayDetector`]'s alone.
    pub fn from_env() -> Self {
        Self {
            enabled: detection_enabled(),
        }
    }

    /// The length of the block `reply` is stuck on, `None` while it is not.
    ///
    /// Asked after every token: a block that does not fit is dropped at its first token that
    /// differs, nearly always the first one compared.
    pub fn stuck_on(&self, reply: &[u32]) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        (1..=reply.len() / LOOP_ROUNDS).find(|&block| {
            let tail = &reply[reply.len() - LOOP_ROUNDS * block..];
            tail[block..] == tail[..tail.len() - block]
        })
    }
}

/// `LUMEN_RUNAWAY_DETECT`: on unless it says `0`, `false` or `off`.
fn detection_enabled() -> bool {
    std::env::var("LUMEN_RUNAWAY_DETECT")
        .map(|v| {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        })
        .unwrap_or(true)
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detector(max_single: usize, window: usize, n: usize, max_rep: usize) -> RunawayDetector {
        RunawayDetector {
            enabled: true,
            max_single_repeat: max_single,
            ngram_window: window,
            ngram_size: n,
            ngram_max_repeats: max_rep,
        }
    }

    #[test]
    fn single_token_repeat_trips() {
        let d = detector(8, 64, 4, 8);
        let tokens = vec![5u32; 8];
        assert_eq!(d.check(&tokens), Some("single-token repeat"));
    }

    #[test]
    fn single_token_repeat_below_threshold_passes() {
        let d = detector(8, 64, 4, 8);
        let tokens = vec![5u32; 7];
        assert_eq!(d.check(&tokens), None);
    }

    #[test]
    fn ngram_cycle_trips() {
        let d = detector(64, 64, 2, 4);
        // 4 repeats of [1, 2] = "1 2 1 2 1 2 1 2"
        let tokens = vec![1u32, 2, 1, 2, 1, 2, 1, 2];
        assert_eq!(d.check(&tokens), Some("n-gram cycle"));
    }

    #[test]
    fn varied_sequence_passes() {
        let d = detector(8, 64, 4, 8);
        let tokens: Vec<u32> = (0..100).collect();
        assert_eq!(d.check(&tokens), None);
    }

    #[test]
    fn disabled_returns_none() {
        let mut d = detector(2, 8, 2, 2);
        d.enabled = false;
        let tokens = vec![7u32; 10];
        assert_eq!(d.check(&tokens), None);
    }

    /// The start of a reply, which none of the blocks below share a token with.
    fn opening() -> Vec<u32> {
        (10_000..10_300).collect()
    }

    /// `n` tokens of one block of `block` tokens, after an [`opening`].
    fn stuck(block: usize, n: usize) -> Vec<u32> {
        let mut reply = opening();
        reply.extend((0..n).map(|i| (i % block) as u32));
        reply
    }

    /// The limit from both sides, for blocks of a word, a short line and a paragraph.
    #[test]
    fn a_stuck_reply_trips_at_its_limit_and_not_a_token_before() {
        let d = ExactLoopDetector::default();
        for block in [1, 2, 3, 23, 60] {
            let limit = 513 * block;
            assert_eq!(d.stuck_on(&stuck(block, limit - 1)), None, "block {block}");
            assert_eq!(d.stuck_on(&stuck(block, limit)), Some(block));
            assert_eq!(d.stuck_on(&stuck(block, limit + 1)), Some(block));
        }
        // A reply that is nothing but the loop, and one of no tokens.
        assert_eq!(d.stuck_on(&[7; 513]), Some(1));
        assert_eq!(d.stuck_on(&[]), None);
    }

    /// Replies that repeat because they were asked to, in the rows Qwen4 writes them in. The
    /// n-gram count cuts every one of them.
    #[test]
    fn a_reply_that_repeats_because_it_was_asked_to_passes() {
        let (exact, ngram) = (ExactLoopDetector::default(), detector(64, 128, 4, 8));
        let row = |cell: &[u32], cells: usize| [cell.repeat(cells), vec![90, 91]].concat();
        for (what, block, rounds) in [
            ("a 32 x 32 matrix of zeros", row(&[1, 2, 3], 32), 32),
            ("256 zero bytes in C", row(&[1, 4, 1, 1, 2, 3], 8), 32),
            ("512 zeros, a line each", vec![1, 2], 512),
            ("512 times 0.0 on one line", vec![1, 5, 1, 2, 3], 512),
            (
                "a line of 11 tokens five hundred times",
                (10..21).collect(),
                500,
            ),
        ] {
            let reply = [opening(), block.repeat(rounds)].concat();
            let mut so_far = (1..=reply.len()).map(|n| &reply[..n]);
            assert!(
                so_far.clone().all(|r| exact.stuck_on(r).is_none()),
                "{what}"
            );
            assert!(so_far.any(|r| ngram.check(r).is_some()), "{what}");
        }
    }

    /// One token that differs anywhere in the stretch, and it is not a loop.
    #[test]
    fn a_change_inside_the_stretch_clears_it() {
        let d = ExactLoopDetector::default();
        let whole = stuck(2, 1026);
        assert_eq!(d.stuck_on(&whole), Some(2));
        for at in [whole.len() - 1026, whole.len() - 300, whole.len() - 1] {
            let mut reply = whole.clone();
            reply[at] = 20_000;
            assert_eq!(d.stuck_on(&reply), None, "a change at {at}");
        }
    }

    #[test]
    fn a_switched_off_exact_detector_never_trips() {
        let d = ExactLoopDetector { enabled: false };
        assert_eq!(d.stuck_on(&stuck(1, 4096)), None);
    }

    #[test]
    fn legitimate_short_repetition_passes() {
        // A bulleted list might emit the same bullet token several
        // times; with default max_single_repeat=64 a run of 10
        // identical tokens is fine.
        let d = detector(64, 128, 4, 8);
        let mut tokens = vec![1u32, 2, 3];
        tokens.extend(std::iter::repeat_n(99u32, 10));
        tokens.extend(vec![4u32, 5, 6]);
        assert_eq!(d.check(&tokens), None);
    }
}
