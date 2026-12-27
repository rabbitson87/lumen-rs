//! Count committed decode IDs, including reasoning and stop tokens. A prompt,
//! rejected draft or forced tool prefix is not a decode result.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    static CURRENT: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
    static DECODED: Cell<u64> = const { Cell::new(0) };
}

/// How many decode IDs this thread has committed so far. The difference across a synchronous
/// backend call is what that call generated: every token the model wrote, whichever part of the
/// reply it went to, and also when the call failed.
#[must_use]
pub fn decoded_tokens() -> u64 {
    DECODED.get()
}

/// Count sequential MLX output for the duration of a synchronous engine call.
/// Wrap the engine thread's `block_on`, not the construction of its future.
/// The batch scheduler counts its own tokens at admission and decode.
pub fn with_output_counter<R>(counter: Arc<AtomicU64>, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<AtomicU64>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.replace(self.0.take());
        }
    }
    let _restore = Restore(CURRENT.replace(Some(counter)));
    run()
}

#[inline]
pub(crate) fn record() {
    DECODED.set(DECODED.get() + 1);
    CURRENT.with_borrow(|current| {
        if let Some(counter) = current {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_counter_is_thread_local_and_restored_on_unwind() {
        let outer = Arc::new(AtomicU64::new(0));
        let inner = Arc::new(AtomicU64::new(0));
        with_output_counter(outer.clone(), || {
            record();
            assert!(
                std::panic::catch_unwind(|| {
                    with_output_counter(inner.clone(), || {
                        record();
                        panic!("interrupted decode");
                    });
                })
                .is_err()
            );
            std::thread::spawn(record).join().unwrap();
            record();
        });
        record();
        assert_eq!(outer.load(Ordering::Relaxed), 2);
        assert_eq!(inner.load(Ordering::Relaxed), 1);
    }

    /// The usage of a reply is read from it, so it runs with no counter installed, keeps what a
    /// failed decode had written, and never takes in another thread's tokens.
    #[test]
    fn the_running_total_needs_no_counter_and_is_this_threads_own() {
        let before = decoded_tokens();
        record();
        with_output_counter(Arc::new(AtomicU64::new(0)), record);
        assert!(
            std::panic::catch_unwind(|| {
                record();
                panic!("interrupted decode");
            })
            .is_err()
        );
        let elsewhere = std::thread::spawn(|| {
            record();
            decoded_tokens()
        });
        assert_eq!(elsewhere.join().unwrap(), 1);
        assert_eq!(decoded_tokens() - before, 3);
    }
}
