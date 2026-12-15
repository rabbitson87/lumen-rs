//! What a backend keeps between requests, and how it is held to what the machine has.
//!
//! A backend that keeps state for its next request (a conversation's caches, rewind points,
//! prefix snapshots, sessions) holds memory the next request may not need, and the prefill
//! guard counts all of it as resident. Two things keep that from refusing a prompt that would
//! have fit, and both are here so that a backend adopts them instead of rewriting them:
//!
//! * **A bound on what piles up.** [`RewindPoints`] is a list of "the caches can go back to this
//!   length" records, one batch per request, that keeps only the newest requests' ([`Retention`]).
//!   Each record can pin buffers nothing else holds, so a list with no bound grows with the
//!   conversation until a prompt that fits is refused for the memory the old records hold.
//! * **Letting go on demand.** The guard cannot know what a prompt will reuse (it sees a token
//!   count), so it cannot subtract what a request would free. [`Sheddable`] is what it asks
//!   instead: let go of one unit of retained state ([`Shed::IN_ORDER`], cheapest first), measure
//!   again, and refuse only if the prefill still does not fit. A refusal that freed nothing would
//!   refuse the same prompt on every retry.
//!
//! To adopt it, a backend (1) answers `prefill_peak` (a backend without one is never asked),
//! (2) implements [`Sheddable`] over the state it keeps, and (3) gets an arm in
//! `MlxBackend::shed_retained`. The conversation-level step is gated by [`could_cover`], which
//! needs the checkpoint's size ([`weight_bytes_in`]).
//!
//! Ungated on purpose: nothing here touches the GPU, so the bounds and the rules are tested
//! without one. The backends read the machine (`get_active_memory`) and pass bytes in.

use std::path::Path;

/// What a backend can let go of before a prefill the machine would refuse is measured again, in
/// the order the server tries them: each costs the next request more than the one before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shed {
    /// Retained state that only shortens a later prompt: rewind points other than the newest
    /// request's, prefix snapshots. A later prompt can start from fewer places.
    OlderPoints,
    /// The conversation itself: sessions, the retained caches. The next request prefills from
    /// nothing.
    Conversation,
}

impl Shed {
    /// Cheapest first.
    pub const IN_ORDER: [Shed; 2] = [Shed::OlderPoints, Shed::Conversation];
}

/// Retained state the server can ask a backend to let go of (see the module docs).
pub trait Sheddable {
    /// Lets go of one unit of what `how` names, for the caller to measure again; whether
    /// anything was let go. The caller asks again while the prefill still does not fit and this
    /// says yes, so a backend that holds many small units (snapshots, sessions) gives up one a
    /// call, and one that holds a single block (a conversation) gives it up in one.
    ///
    /// It must say `false` when it had nothing to let go of, and must never touch state a running
    /// request holds. `overage` is how far the prefill is past the working set
    /// ([`crate::PrefillPeak::overage`]); a backend uses it only to decide whether a step that
    /// costs the next request something ([`Shed::Conversation`]) could be enough, never to size
    /// what it releases: the measure taken afterwards decides.
    fn shed(&mut self, how: Shed, overage: u64) -> bool;
}

/// Whether letting go of everything but the weights could cover `overage`: the GPU holds the
/// weights whatever happens, so what is resident beyond them is about the most that can be freed
/// (when `weights` is no more than what is resident of them). It only decides whether the
/// conversation is worth losing; the measure taken after it is let go of decides whether the
/// prompt is refused.
pub fn could_cover(overage: u64, active: u64, weights: u64) -> bool {
    overage <= active.saturating_sub(weights)
}

/// What is resident before a prefill, as every backend that maps its weights from files counts
/// it. MLX maps them lazily: nothing is in use right after a load and the first forward reads
/// them in, so until then the weight files' size stands in for them, and past that what is in
/// use is the measure. (`max(active, files)` would stay over it for good wherever the files hold
/// something a request never loads, a vision tower or a draft head, and count that against every
/// prompt as a refusal that is not one; the measure alone would leave the first request after a
/// load looking as if the machine were empty.)
pub fn resident_bytes(active: u64, weight_files: u64) -> u64 {
    if active < weight_files / 2 {
        weight_files
    } else {
        active
    }
}

/// The bytes of the `.safetensors` files directly in `dir`, following symlinks: a model folder
/// that is a Hugging Face snapshot holds links to the blobs, and the size of a link is its own
/// few bytes, not what it points at. An unreadable folder counts 0.
pub fn weight_bytes_in(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum()
}

/// How many rewind points a conversation keeps: `per_request` are recorded by each request, and
/// the newest `requests` requests' are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Retention {
    per_request: usize,
    requests: usize,
}

impl Retention {
    /// A retention of `per_request` points a request over the newest `requests` requests.
    ///
    /// At least two requests: going back to a point keeps room for the request's own points, and
    /// the point it went back to is one of the older ones.
    pub const fn new(per_request: usize, requests: usize) -> Self {
        assert!(per_request >= 1, "a request records at least one point");
        assert!(
            requests >= 2,
            "going back to a point needs the requests before it"
        );
        Self {
            per_request,
            requests,
        }
    }

    /// Points a request records.
    pub const fn per_request(&self) -> usize {
        self.per_request
    }

    /// Points a conversation keeps between requests.
    pub const fn kept(&self) -> usize {
        self.per_request * self.requests
    }

    /// Points a conversation keeps from before the request that is running: what is left of the
    /// bound once the request's own are made.
    const fn before_a_request(&self) -> usize {
        self.kept() - self.per_request
    }
}

/// Lengths a retained conversation's caches can go back to, ascending, each with what it takes
/// to (the model's own record: convolution states, views of buffers), bounded by a [`Retention`].
///
/// A point can pin buffers the caches have moved on from, so every point is memory nothing else
/// holds; the bound is what keeps a long conversation's footprint flat.
pub struct RewindPoints<P> {
    points: Vec<(usize, P)>,
    retention: Retention,
}

impl<P> RewindPoints<P> {
    pub fn new(retention: Retention) -> Self {
        Self {
            points: Vec::new(),
            retention,
        }
    }

    /// Records that the caches can go back to `len` tokens, with `point` to do it. Points are
    /// recorded in ascending length; the bound is applied by [`Self::settle`], when the request
    /// that recorded them is over.
    pub fn push(&mut self, len: usize, point: P) {
        self.points.push((len, point));
    }

    /// What a request leaves for the next one: the newest points up to the bound. The oldest are
    /// the ones a later prompt is least likely to start from, and each lets go of the buffers it
    /// held.
    pub fn settle(&mut self) {
        keep_newest(&mut self.points, self.retention.kept());
    }

    /// Lets go of every point but the newest request's; whether any was let go.
    pub fn shed_older(&mut self) -> bool {
        let held = self.points.len();
        keep_newest(&mut self.points, self.retention.per_request);
        self.points.len() < held
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The lengths of the points, ascending.
    pub fn lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.points.iter().map(|(len, _)| *len)
    }

    /// The point at exactly `len`.
    pub fn at(&self, len: usize) -> Option<&P> {
        self.points.iter().find(|(l, _)| *l == len).map(|(_, p)| p)
    }

    /// The longest point the caches can go back to for a prompt `new`: the tokens `seen` up to it
    /// are a prefix of `new`, and it is shorter than `new` (at least one token is left to feed,
    /// since the logits of the next token come from feeding).
    pub fn reusable<T: PartialEq>(&self, seen: &[T], new: &[T]) -> Option<usize> {
        reusable_point(self.lengths(), seen, new)
    }

    /// The caches went back to the point at `len`: the points past it are no longer valid, and of
    /// those before it only the newest that leave room for the request's own are kept, so the
    /// buffers the rest hold are let go of before the prefill, not after it.
    pub fn went_back_to(&mut self, len: usize) {
        let at = self
            .points
            .iter()
            .position(|(l, _)| *l == len)
            .map_or(0, |at| at + 1);
        self.points.truncate(at);
        keep_newest(&mut self.points, self.retention.before_a_request());
    }
}

/// The longest recorded point the caches can go back to for a prompt `new`: its tokens are a
/// prefix of `new` and shorter than it (at least one token is left to feed, since the logits of
/// the next token come from feeding).
pub fn reusable_point<T: PartialEq>(
    lengths: impl Iterator<Item = usize>,
    seen: &[T],
    new: &[T],
) -> Option<usize> {
    lengths
        .filter(|&len| len > 0 && len < new.len() && len <= seen.len())
        .filter(|&len| seen[..len] == new[..len])
        .max()
}

/// `points` cut to its newest `keep`.
fn keep_newest<T>(points: &mut Vec<T>, keep: usize) {
    let extra = points.len().saturating_sub(keep);
    points.drain(..extra);
}

#[cfg(test)]
mod tests {
    use super::*;

    const THREE_A_REQUEST_FOR_TWO: Retention = Retention::new(3, 2);

    /// Ten points, every 20 tokens, as three requests of three points and a fourth's first: the
    /// value of a point is its length.
    fn ten_points() -> RewindPoints<usize> {
        let mut p = RewindPoints::new(THREE_A_REQUEST_FOR_TWO);
        for len in (20..=200).step_by(20) {
            p.push(len, len);
        }
        p
    }

    fn lengths(p: &RewindPoints<usize>) -> Vec<usize> {
        p.lengths().collect()
    }

    #[test]
    fn a_request_leaves_the_newest_points_up_to_the_bound_and_no_more() {
        let mut p = ten_points();
        p.settle();
        assert_eq!(lengths(&p), vec![100, 120, 140, 160, 180, 200]);
        p.settle();
        assert_eq!(
            lengths(&p),
            vec![100, 120, 140, 160, 180, 200],
            "settled twice"
        );
    }

    #[test]
    fn going_back_keeps_room_for_the_requests_own_points_and_the_one_it_went_back_to() {
        let mut p = ten_points();
        p.settle();
        // A prompt that goes back to 160: 180 and 200 are past it, and of the rest the newest
        // three leave room for the three the request will record.
        p.went_back_to(160);
        assert_eq!(lengths(&p), vec![120, 140, 160]);
        // The request records its own, and the bound holds after it.
        for len in [170, 180, 190] {
            p.push(len, len);
        }
        p.settle();
        assert_eq!(lengths(&p), vec![120, 140, 160, 170, 180, 190]);
    }

    #[test]
    fn going_back_to_a_point_that_is_not_there_keeps_nothing() {
        let mut p = ten_points();
        p.settle();
        p.went_back_to(7);
        assert!(
            p.is_empty(),
            "no point at 7: none of the others is valid after it"
        );
    }

    #[test]
    fn shedding_older_points_leaves_the_newest_requests_and_says_whether_it_did() {
        let mut p = ten_points();
        p.settle();
        assert!(p.shed_older());
        assert_eq!(lengths(&p), vec![160, 180, 200]);
        assert!(!p.shed_older(), "nothing older was left");
    }

    #[test]
    fn a_point_is_found_by_its_length_and_only_by_it() {
        let mut p = ten_points();
        p.settle();
        assert_eq!(p.at(140), Some(&140));
        assert_eq!(p.at(40), None, "evicted by the bound");
        assert_eq!(p.at(141), None);
    }

    #[test]
    fn the_longest_shared_point_shorter_than_the_prompt_is_the_one_to_go_back_to() {
        let mut p = ten_points();
        p.settle();
        let seen: Vec<u32> = (0..200).collect();
        let longer = |n: u32| (0..n).collect::<Vec<u32>>();
        assert_eq!(p.reusable(&seen, &longer(300)), Some(200));
        assert_eq!(
            p.reusable(&seen, &longer(200)),
            Some(180),
            "a point as long as the prompt leaves nothing to feed"
        );
        let mut forked = longer(300);
        forked[150] = 9999;
        assert_eq!(
            p.reusable(&seen, &forked),
            Some(140),
            "shares the first 150 tokens"
        );
        forked[10] = 9999;
        assert_eq!(
            p.reusable(&seen, &forked),
            None,
            "a point the bound evicted is not there for a prompt that shares only what it held"
        );
    }

    #[test]
    fn a_point_is_reusable_when_its_tokens_are_a_proper_prefix_of_the_new_prompt() {
        let seen = [1, 2, 3, 4, 5, 6];
        let lens = || [2usize, 4, 6].into_iter();
        // The longest shared point below the new prompt's length.
        assert_eq!(
            reusable_point(lens(), &seen, &[1, 2, 3, 4, 9, 9, 9]),
            Some(4)
        );
        assert_eq!(
            reusable_point(lens(), &seen, &[1, 2, 3, 4, 5, 6, 7]),
            Some(6)
        );
        // A prompt that is exactly a point leaves nothing to feed: the point before it is used.
        assert_eq!(reusable_point(lens(), &seen, &[1, 2, 3, 4, 5, 6]), Some(4));
        // A point whose tokens differ is not reusable, however long.
        assert_eq!(reusable_point(lens(), &seen, &[1, 9, 3, 4, 5, 6, 7]), None);
        assert_eq!(reusable_point(lens(), &seen, &[1, 2, 9, 9, 9]), Some(2));
        // A prompt shorter than every point, or nothing recorded.
        assert_eq!(reusable_point(lens(), &seen, &[1, 2]), None);
        assert_eq!(reusable_point(std::iter::empty(), &seen, &[1, 2, 3]), None);
        // A point past what was seen is a stale record.
        assert_eq!(reusable_point([9usize].into_iter(), &seen, &[1; 20]), None);
    }

    #[test]
    fn what_is_in_use_stands_for_the_weights_once_they_are_mapped() {
        const GB: u64 = 1_000_000_000;
        // Right after a load nothing is mapped: the files' size stands in.
        assert_eq!(resident_bytes(0, 15_340_000_000), 15_340_000_000);
        // After a forward the measure (below the files: a tower is never loaded) is used.
        assert_eq!(
            resident_bytes(14_210_000_000, 15_340_000_000),
            14_210_000_000
        );
        // And past the files (snapshots, live sequences) it is the measure too.
        assert_eq!(resident_bytes(17 * GB, 15 * GB), 17 * GB);
        // A backend with no files to count (an unresolved folder) is the measure alone.
        assert_eq!(resident_bytes(5 * GB, 0), 5 * GB);
    }

    #[test]
    fn what_could_cover_is_what_is_resident_beyond_the_weights() {
        assert!(could_cover(3, 20, 16), "4 beyond the weights");
        assert!(could_cover(4, 20, 16));
        assert!(!could_cover(5, 20, 16));
        assert!(
            !could_cover(1, 10, 16),
            "less resident than the weights: nothing to free"
        );
        assert!(could_cover(0, 0, 0));
    }

    #[test]
    fn weights_are_counted_through_the_links_that_a_hub_snapshot_is_made_of() {
        let blobs = tempfile::tempdir().unwrap();
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::write(blobs.path().join("blob-a"), vec![0u8; 1000]).unwrap();
        std::fs::write(blobs.path().join("blob-b"), vec![0u8; 24]).unwrap();
        std::fs::write(snapshot.path().join("plain.safetensors"), vec![0u8; 500]).unwrap();
        std::fs::write(snapshot.path().join("config.json"), vec![0u8; 77]).unwrap();
        std::os::unix::fs::symlink(
            blobs.path().join("blob-a"),
            snapshot.path().join("linked-a.safetensors"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            blobs.path().join("blob-b"),
            snapshot.path().join("linked-b.safetensors"),
        )
        .unwrap();
        assert_eq!(
            weight_bytes_in(snapshot.path()),
            500 + 1000 + 24,
            "a link counts what it points at, and other files do not count"
        );
        assert_eq!(weight_bytes_in(&snapshot.path().join("missing")), 0);
    }
}
