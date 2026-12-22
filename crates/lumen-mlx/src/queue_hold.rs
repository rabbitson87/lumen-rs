//! Giving the GPU work before the host has written what that work reads.
//!
//! MLX hands the GPU a command buffer when a graph is evaluated, and the GPU may start it at
//! once, so work that reads bytes the host is still to write (experts being read from the SSD,
//! their slot numbers) has to wait to be submitted. The GPU then idles through the submission: the
//! host's encoding, the driver's scheduling. A [`QueueHold`] is an empty command buffer that has
//! taken its place in MLX's queue and has not been committed. A Metal queue runs its buffers in
//! the order they took their places, so whatever MLX commits after the hold waits, already
//! encoded, until the hold is committed too, which dropping it does.
//!
//! Two things make this safe to build on, both measured on an M3 Max:
//! - *Fresh bytes.* A held buffer starts after the hold is committed, so it sees what the host
//!   wrote before that: 0 stale words in 394,000 held buffers whose data another thread wrote
//!   after they were committed. (Letting a *running* buffer spin until the host is done is not
//!   the same thing: it reads stale bytes nine times out of ten.)
//! - *No time limit.* Nothing is on the GPU while the hold stands; 12 s changed nothing. Waiting
//!   on an `MTLEvent` instead starts about 15 us sooner, but macOS ends a buffer that waits 5 s,
//!   and after the second such timeout refuses every later submission of the process.
//!
//! **The thread that drops a hold must not be the one that submits behind it.** MLX blocks inside
//! `async_eval` while memory is over its limit or more than ten buffers are unfinished, until some
//! finish, and held ones cannot. With a thread of its own to open the hold, that wait ends.

use anyhow::{Result, anyhow};
use mlx_rs::{Array, ops};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};

/// Keeps the GPU from starting anything the calling thread submits to MLX after it, until it is
/// dropped (on any thread, on every path: an error or a panic opens it too).
pub(crate) struct QueueHold(Retained<ProtocolObject<dyn MTLCommandBuffer>>);

// SAFETY: a command buffer must not be used from two threads at once. This one is empty, is never
// handed out, and is touched twice: enqueued where it is made, committed where it is dropped.
unsafe impl Send for QueueHold {}

impl QueueHold {
    /// Take the next place in the queue of this thread's default GPU stream, behind everything
    /// `async_eval` has been called for (it commits what it encodes before it returns).
    pub(crate) fn place() -> Result<Self> {
        // SAFETY: takes no arguments; returns MLX's own queue, or null when there is no GPU.
        let queue = unsafe { mlx_sys::_mlx_metal_default_command_queue() }
            as *const ProtocolObject<dyn MTLCommandQueue>;
        // SAFETY: a non-null pointer is an `id<MTLCommandQueue>` that MLX keeps for as long as this
        // thread's stream lives; the borrow ends with this call.
        let queue = unsafe { queue.as_ref() }.ok_or_else(|| anyhow!("no Metal command queue"))?;
        let buffer = autoreleasepool(|_| queue.commandBuffer())
            .ok_or_else(|| anyhow!("no Metal command buffer"))?;
        buffer.enqueue();
        Ok(Self(buffer))
    }
}

impl Drop for QueueHold {
    fn drop(&mut self) {
        self.0.commit();
    }
}

/// Wait until the GPU is done with everything this thread submitted to MLX, and return the error
/// it left there, if it left one. For a step that failed with work behind it still in the queue:
/// MLX raises a command buffer's error at whatever this thread submits next, which would be
/// another request. No hold of this thread's may still stand.
pub(crate) fn settle() -> Result<()> {
    let last = QueueHold::place()?;
    let buffer = last.0.clone();
    drop(last);
    buffer.waitUntilCompleted();
    // MLX raises what it kept when it next starts encoding.
    let one = Array::from_slice(&[1u32], &[1]);
    Ok(ops::add(&one, &one)?.eval()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::transforms;
    use std::time::Duration;

    fn available(a: &Array) -> bool {
        let mut out = false;
        // SAFETY: a live array and a valid out pointer.
        unsafe { mlx_sys::_mlx_array_is_available(&mut out, a.as_ptr()) };
        out
    }

    /// What is submitted behind a hold does not run while it stands, reads what the host wrote
    /// meanwhile, and what was submitted before it is not held.
    #[test]
    fn work_behind_a_hold_waits_and_reads_what_was_written_meanwhile() {
        let input = Array::from_slice(&[1u32; 1024], &[1024]);
        input.eval().unwrap();
        // SAFETY: evaluated just above, so it has a buffer.
        let base = unsafe { mlx_sys::mlx_array_data_uint8(input.as_ptr()) } as *mut u32;
        for round in 2..200u32 {
            let before = ops::add(&input, Array::from_slice(&[7u32], &[1])).unwrap();
            transforms::async_eval([&before]).unwrap();
            let hold = QueueHold::place().unwrap();
            let behind = ops::add(&input, Array::from_slice(&[1u32], &[1])).unwrap();
            transforms::async_eval([&behind]).unwrap();
            before.eval().unwrap();
            assert_eq!(before.as_slice::<u32>()[0], round - 1 + 7);
            if round < 6 {
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(
                !available(&behind),
                "round {round}: it ran through the hold"
            );
            // SAFETY: the only GPU work reading `input` is held back.
            unsafe { std::slice::from_raw_parts_mut(base, 1024) }.fill(round);
            // Opened from another thread, as the decode step does.
            std::thread::scope(|s| {
                s.spawn(move || drop(hold));
            });
            behind.eval().unwrap();
            assert!(
                behind.as_slice::<u32>().iter().all(|&v| v == round + 1),
                "round {round}: stale bytes"
            );
        }
    }

    /// Settling waits for work that is still held back, not only for what already runs.
    #[test]
    fn settling_waits_for_everything_submitted() {
        let input = Array::from_slice(&[1u32; 1024], &[1024]);
        for _ in 0..20 {
            let hold = QueueHold::place().unwrap();
            let behind = ops::add(&input, &input).unwrap();
            transforms::async_eval([&behind]).unwrap();
            std::thread::scope(|s| {
                s.spawn(move || {
                    std::thread::sleep(Duration::from_millis(5));
                    drop(hold);
                });
                settle().unwrap();
                assert!(available(&behind), "it returned with work in the queue");
            });
        }
    }
}
