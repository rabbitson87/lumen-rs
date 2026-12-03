//! Start the GPU on a decode pass while the rest of the pass is still being built.
//!
//! A pass is one lazy graph of about 6,400 MLX primitives: the model code builds all of it (2.9 ms
//! of host time) and only then does `eval` walk it and encode it into command buffers (8 ms more,
//! overlapped with the GPU running what is encoded). The GPU waits for the whole build and the walk
//! before its first kernel: on the shader timeline a pass began 5.3 ms after the last one ended, a
//! fifth of the step, and the GPU ran 65% of the time.
//!
//! `async_eval` of the hidden state after a few layer visits encodes what is built and returns while
//! the GPU runs it; repeated every few visits it spreads the encoding over the pass, so the host
//! stays ahead of a GPU that needs 24 ms for what the host builds and encodes in 11. It evaluates
//! the same graph with the same kernels in the same order, so nothing changes but when the work is
//! handed to the GPU and the bits are the bits (the tests compare them).
//!
//! One `async_eval` early does little (0.0 to 0.5 ms): the encoding of the rest then stands in the
//! way of the GPU again. A sweep of the plain step (28.5 ms without) over where the first one is and
//! how often it repeats: first after 1, 2 or 3 visits and then every 1, 2, 3 or 4: 24.2 to 24.3 ms;
//! every 6: 24.4 to 24.5; every 8: 24.6; every 12: 25.0; every 16: 26.1; every 24: 27.0. After 2 visits
//! and then every 4 is the pick (the fewest command buffers).

use anyhow::Result;
use mlx_rs::Array;

use super::ops::DECODE_ROWS;

lumen_flags::flag! {
    /// Hand a decode pass to the GPU in slices while the rest of the pass is built (`async_eval` after
    /// the second layer visit and every fourth after it) instead of building the whole pass first:
    /// the pass starts about 4 ms sooner (a plain step 28.5 -> 24.3 ms). The same graph, kernels and
    /// order, so the bits do not move. Decode-sized passes only.
    pub(crate) early {
        env: "LUMEN_INKLING2_EARLY_EVAL",
        default: true,
        kind: Optimization,
    }
}

/// Layer visits built before the first slice goes to the GPU.
const FIRST: usize = 2;

/// Layer visits between one slice and the next.
const EVERY: usize = 4;

#[cfg(test)]
thread_local! {
    static STARTED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The layer visits each slice that has gone to the GPU early on this thread had built, in order (a
/// test's check that they did, and when).
#[cfg(test)]
pub(super) fn started_at() -> Vec<usize> {
    STARTED.with(|s| s.borrow().clone())
}

/// How many slices have gone to the GPU early on this thread.
#[cfg(test)]
pub(super) fn started() -> usize {
    STARTED.with(|s| s.borrow().len())
}

/// Whether a pass of `rows` rows that has built `built` layer visits hands what it has to the GPU now.
pub(super) fn due(built: usize, rows: usize) -> bool {
    early::get() && rows <= DECODE_ROWS && built >= FIRST && (built - FIRST).is_multiple_of(EVERY)
}

/// Hand the graph that ends in `h`, after `built` layer visits, to the GPU and return without waiting
/// for it.
pub(super) fn start(built: usize, h: &Array) -> Result<()> {
    #[cfg(test)]
    STARTED.with(|s| s.borrow_mut().push(built));
    #[cfg(not(test))]
    let _ = built;
    mlx_rs::transforms::async_eval([h])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slices of a pass of 48 visits: after the second and every fourth after it; none for a
    /// pass of more rows than a decode takes, none with the flag off.
    #[test]
    fn a_pass_is_handed_over_after_the_second_visit_and_every_fourth() {
        let at: Vec<usize> = (1..=48)
            .filter(|&built| early::with(true, || due(built, 1)))
            .collect();
        assert_eq!(at, [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46]);
        assert!((1..=48).all(|built| !early::with(true, || due(built, DECODE_ROWS + 1))));
        assert!(
            (1..=48).all(|built| early::with(true, || due(built, DECODE_ROWS))
                == (built >= 2 && (built - 2).is_multiple_of(4)))
        );
        assert!((1..=48).all(|built| !early::with(false, || due(built, 1))));
    }
}
