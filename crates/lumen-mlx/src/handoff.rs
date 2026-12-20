//! Moving a value that owns MLX arrays to the one thread that will use it.
//!
//! mlx-rs removed `unsafe impl Send for Array` (its CHARTER item 11: `Send` is kept only where
//! tests cover it). Lumen still has to hand a loaded model to the thread that runs it: the engine
//! and the embedding service load on the main thread and then live on a thread of their own, and a
//! few process-wide caches hold small constant arrays. [`Handoff`] is where that claim is made, so
//! it is one reviewable type instead of an `unsafe impl` on every array.
//!
//! What makes a handoff sound here:
//! - the value is *moved*: the sending thread keeps no handle to it, and any clone it keeps of an
//!   array that still has pending work is never evaluated while the receiver uses the original;
//! - MLX reference counts are atomic, and an evaluated array is only read;
//! - streams are thread-local in MLX and in mlx-rs, so the receiver evaluates on its own default
//!   stream rather than on one the sender is encoding to.
//!
//! It is not a way to share a value between threads that use it at once, and it does not make an
//! array `Sync`.

/// A value moved to exactly one other thread. See the module docs for the conditions.
pub struct Handoff<T>(T);

// SAFETY: see the module docs. The wrapper only ever transfers ownership; it exposes `&T` through
// `get` for callers that already serialise access (a `Mutex` around a cache).
unsafe impl<T> Send for Handoff<T> {}

impl<T> Handoff<T> {
    pub fn new(value: T) -> Self {
        Self(value)
    }

    /// Takes the value out on the receiving thread. A method, not a field access: a closure that
    /// used `.0` would capture only the field and lose the `Send` of the wrapper.
    pub fn into_inner(self) -> T {
        self.0
    }

    pub fn get(&self) -> &T {
        &self.0
    }
}
