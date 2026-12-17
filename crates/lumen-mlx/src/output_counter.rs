//! Count committed decode IDs, including reasoning and stop tokens. A prompt,
//! rejected draft or forced tool prefix is not a decode result.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    static CURRENT: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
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
}
