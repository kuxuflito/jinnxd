//! Translation policy: newest lookahead, hottest promotion, bounded speculation and a global 50 ms
//! promotion interval while both lanes wait.
//!
//! A heat read is a table lookup made under the engine state lock, so promotions sit in a heap
//! keyed by the heat last read. A pop re-reads the top few entries, and every key is re-read once
//! per queue length of pops: about one read per pop instead of one per queued promotion. A
//! promotion that heats up waits at most until then.
use super::{lookup::Key, provider::CompilationTier};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, VecDeque},
    time::{Duration, Instant},
};
/// A translation request: the address and mode to translate. The worker captures and decodes the
/// code when it takes the job.
pub(super) struct Job {
    pub key: Key,
    /// Identifies this job's reservation of `key`.
    pub token: u64,
    pub tier: CompilationTier,
    pub depth: u8,
}
/// Re-reads of already read heat per pop. Each re-keys the top entry, which
/// then sinks if it cooled below the next one.
const HEAT_REREADS: usize = 8;
/// The key of a promotion whose heat has not been read.
const UNREAD: u64 = u64::MAX;
/// A queued promotion ordered by its last read heat, then newest first.
struct Promotion {
    /// `UNREAD` until first read, so a new promotion is read before it is
    /// compared with read ones.
    heat: u64,
    order: u64,
    job: Job,
}
impl Promotion {
    fn key(&self) -> (u64, u64) {
        (self.heat, self.order)
    }
}
impl PartialEq for Promotion {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl Eq for Promotion {}
impl PartialOrd for Promotion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Promotion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}
pub(super) struct BackgroundQueue {
    lookahead: VecDeque<Job>,
    promotions: BinaryHeap<Promotion>,
    next_order: u64,
    /// Promotion pops since every heat key was last re-read.
    since_rekey: usize,
    capacity: usize,
    last_promotion: Instant,
    hottest: bool,
}
impl BackgroundQueue {
    pub fn new(capacity: usize, hottest: bool) -> Self {
        Self {
            lookahead: VecDeque::new(),
            promotions: BinaryHeap::new(),
            next_order: 0,
            since_rekey: 0,
            capacity,
            last_promotion: Instant::now(),
            hottest,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.lookahead.is_empty() && self.promotions.is_empty()
    }
    /// Removes every job from both lanes.
    pub(super) fn drain(&mut self) -> Vec<Job> {
        let mut drained: Vec<_> = self.lookahead.drain(..).collect();
        drained.extend(
            std::mem::take(&mut self.promotions)
                .into_iter()
                .map(|promotion| promotion.job),
        );
        drained
    }
    /// The oldest lookahead job loses its reservation when capacity is hit.
    pub fn push(&mut self, job: Job) -> Option<Job> {
        if job.tier == CompilationTier::Baseline {
            let dropped = if self.lookahead.len() == self.capacity {
                self.lookahead.pop_front()
            } else {
                None
            };
            self.lookahead.push_back(job);
            dropped
        } else {
            self.next_order += 1;
            self.promotions.push(Promotion {
                heat: if self.hottest { UNREAD } else { 0 },
                order: self.next_order,
                job,
            });
            None
        }
    }
    pub(super) fn pop(&mut self, now: Instant, heat: impl Fn(&Key) -> u64) -> Option<Job> {
        let promotion_due = !self.promotions.is_empty()
            && now.duration_since(self.last_promotion) >= Duration::from_millis(50);
        if !promotion_due && let Some(job) = self.lookahead.pop_back() {
            return Some(job);
        }
        if self.hottest {
            // Heat grows while a baseline unit runs, so read keys go stale.
            self.since_rekey += 1;
            if self.since_rekey >= self.promotions.len() {
                self.since_rekey = 0;
                let mut promotions = std::mem::take(&mut self.promotions).into_vec();
                for promotion in &mut promotions {
                    promotion.heat = heat(&promotion.job.key);
                }
                self.promotions = promotions.into();
            }
            // Re-key the top until it holds its current heat. Unread
            // promotions rank above read ones and are always read, once each.
            let mut rereads = 0;
            while let Some(mut top) = self.promotions.peek_mut() {
                let unread = top.heat == UNREAD;
                if !unread && rereads == HEAT_REREADS {
                    break;
                }
                let current = heat(&top.job.key);
                if current == top.heat {
                    break;
                }
                top.heat = current;
                rereads += usize::from(!unread);
            }
        }
        if let Some(promotion) = self.promotions.pop() {
            self.last_promotion = now;
            return Some(promotion.job);
        }
        self.lookahead.pop_back()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::ExecutionMode;
    fn job(entry: u64, tier: CompilationTier) -> Job {
        Job {
            key: (entry, ExecutionMode::A64),
            token: 0,
            tier,
            depth: 0,
        }
    }
    #[test]
    fn speculation_drops_oldest_and_shares_time_with_hot_promotions() {
        let mut queue = BackgroundQueue::new(2, true);
        let now = queue.last_promotion;
        queue.push(job(1, CompilationTier::Baseline));
        queue.push(job(2, CompilationTier::Baseline));
        assert_eq!(
            queue.push(job(3, CompilationTier::Baseline)).unwrap().key.0,
            1
        );
        queue.push(job(10, CompilationTier::Optimized));
        queue.push(job(20, CompilationTier::Optimized));
        assert_eq!(queue.pop(now, |key| key.0).unwrap().key.0, 3);
        assert_eq!(
            queue
                .pop(now + Duration::from_millis(50), |key| key.0)
                .unwrap()
                .key
                .0,
            20
        );
        assert_eq!(
            queue
                .pop(now + Duration::from_millis(50), |key| key.0)
                .unwrap()
                .key
                .0,
            2
        );
        assert_eq!(
            queue
                .pop(now + Duration::from_millis(50), |key| key.0)
                .unwrap()
                .key
                .0,
            10
        );
    }
    #[test]
    fn hottest_promotion_reads_new_cooled_and_heated_promotions() {
        use std::{cell::RefCell, collections::HashMap};
        let mut queue = BackgroundQueue::new(8, true);
        let heats = RefCell::new(HashMap::from([(10, 1), (20, 3), (30, 2), (40, 1)]));
        let heat = |key: &Key| heats.borrow()[&key.0];
        let later = queue.last_promotion + Duration::from_millis(50);
        for entry in [10, 20, 30, 40] {
            queue.push(job(entry, CompilationTier::Optimized));
        }
        let pop = |queue: &mut BackgroundQueue| queue.pop(later, heat).unwrap().key.0;
        // Unread promotions are read before they are compared.
        assert_eq!(pop(&mut queue), 20);
        // A cooled top sinks once its heat is read again.
        heats.borrow_mut().insert(30, 0);
        assert_eq!(pop(&mut queue), 40);
        // A promotion that heated while queued wins after its key is re-read.
        heats.borrow_mut().insert(30, 9);
        assert_eq!(pop(&mut queue), 30);
        assert_eq!(pop(&mut queue), 10);
        assert!(queue.is_empty());
    }
    #[test]
    fn hottest_promotion_pop_reads_a_bounded_number_of_heats() {
        use std::cell::Cell;
        let count = 4096;
        let mut queue = BackgroundQueue::new(8, true);
        let later = queue.last_promotion + Duration::from_millis(50);
        for entry in 0..count {
            queue.push(job(entry, CompilationTier::Optimized));
        }
        let reads = Cell::new(0);
        let heat = |key: &Key| {
            reads.set(reads.get() + 1);
            key.0 % 97
        };
        let mut previous = u64::MAX;
        for _ in 0..count {
            let popped = queue.pop(later, heat).unwrap().key.0 % 97;
            assert!(popped <= previous, "heats must not rise between pops");
            previous = popped;
        }
        // One first read per promotion, about one re-key read per pop and a
        // few top re-reads per pop.
        assert!(
            reads.get() <= (2 + HEAT_REREADS as u64) * count,
            "{} heat reads for {count} pops",
            reads.get()
        );
    }
}
