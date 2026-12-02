//! Inference slot scheduler.
//!
//! Caps the number of concurrent LLM requests across all agents
//! (`--max-parallel-inference`). Every LLM request — normal turns and
//! compaction calls — holds a slot for its whole duration, and an agent
//! keeps its slot across tool execution for a short grace period (2 s):
//! releasing it mid-iteration would let another agent's request take the
//! server slot and evict the agent's cached prompt (llama.cpp caches per
//! slot). A tool that runs longer than the grace period releases the slot
//! until the next LLM request re-acquires it (see `agent::ensure_slot`).
//!
//! Waiters are served strictly in **(tier, depth, creation order)**:
//! only the front-most alive waiter may take a freed slot, so equal keys
//! keep stable FIFO order (no needless switching between agents, which
//! keeps the inference server's prompt cache warm).
//!
//! Notes:
//! - A waiter's key is **live**: when an agent's tier changes while it is
//!   already queued (message wake, timer, yield), the core calls
//!   [`Scheduler::update_key`], which re-sorts its entry in place. Without
//!   this, a woken agent would keep its stale (possibly YIELDED) position
//!   and wait behind everyone despite being high-priority.
//! - Dropping a waiting task prunes its queue entry lazily (on the next
//!   lock), so interrupted agents never hold slots or block others.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use tokio::sync::Notify;

/// Priority tier for scheduler ordering. Lower value = higher priority.
/// Persisted in `swarm.json` as "high"/"normal"/"yielded".
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    /// Woken by an incoming message (or bailed sub-agent report).
    High = 0,
    /// Default after startup.
    Normal = 1,
    /// Voluntarily yielded; served only after everyone else.
    Yielded = 2,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::High => "high",
            Tier::Normal => "normal",
            Tier::Yielded => "yielded",
        }
    }
}

/// One wait-queue entry.
struct Waiter {
    /// Owning agent's name (one waiting task per agent).
    name: String,
    key: (Tier, u32, u64),
    /// Proves the waiting task is still alive; the task holds the `Arc`.
    alive: Weak<()>,
}

struct Inner {
    /// 0 = unlimited.
    max: usize,
    active: usize,
    /// Sorted by key; front may take a freed slot.
    waiters: VecDeque<Waiter>,
}

/// Scheduler handle; cheaply cloneable, shared by all agents.
#[derive(Clone)]
pub struct Scheduler {
    inner: Arc<Mutex<Inner>>,
    notify: Arc<Notify>,
    /// Number of live slots (for logging/tests).
    active_count: Arc<AtomicUsize>,
}

impl Scheduler {
    /// `max = None` → unlimited (no-op); `Some(0)` is rejected by config.
    pub fn new(max: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(Mutex::new(Inner {
                max: max.unwrap_or(0),
                active: 0,
                waiters: VecDeque::new(),
            })),
            notify: Arc::new(Notify::new()),
            active_count: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Is this scheduler unlimited?
    pub fn unlimited(&self) -> bool {
        self.inner.lock().unwrap().max == 0
    }

    /// Currently held slots (for logging/tests).
    pub fn active(&self) -> usize {
        self.active_count.load(Ordering::Relaxed)
    }

    /// Waiters currently in the queue (for logging/tests).
    pub fn queued(&self) -> usize {
        self.inner.lock().unwrap().waiters.len()
    }

    /// Acquire a slot, waiting its turn in (tier, depth, creation) order.
    ///
    /// `name` identifies the waiting agent (one task per agent), so the
    /// core can re-sort this entry later via [`Scheduler::update_key`].
    /// The returned [`Slot`] must be held for the whole request; dropping
    /// it releases the slot and wakes the queue.
    pub async fn acquire(&self, name: &str, key: (Tier, u32, u64)) -> Slot {
        if self.unlimited() {
            return Slot {
                sched: None,
                held: false,
            };
        }
        let token: Arc<()> = Arc::new(());
        loop {
            // Block-scoped so the std MutexGuard is definitely dropped
            // before the await (keeping this future `Send`).
            let grant = {
                let mut inner = self.inner.lock().unwrap();
                prune_dead(&mut inner.waiters);
                if inner.active < inner.max {
                    if inner.waiters.is_empty() || matches_front(&inner.waiters[0], &token) {
                        if !inner.waiters.is_empty() {
                            inner.waiters.pop_front();
                        }
                        inner.active += 1;
                        true
                    } else {
                        // Not at the front: (re)queue and wait.
                        upsert(&mut inner.waiters, name, key, &token);
                        false
                    }
                } else {
                    upsert(&mut inner.waiters, name, key, &token);
                    false
                }
            };
            if grant {
                self.active_count.fetch_add(1, Ordering::Relaxed);
                return Slot {
                    sched: Some(self.clone()),
                    held: true,
                };
            }
            self.notify.notified().await;
        }
    }

    /// Re-sort a queued waiter after its key changed (tier update while
    /// already waiting). No-op if the agent is not queued or the key is
    /// unchanged. Wakes the queue so a newly-front waiter can take an
    /// already-free slot.
    pub fn update_key(&self, name: &str, key: (Tier, u32, u64)) {
        {
            let mut inner = self.inner.lock().unwrap();
            prune_dead(&mut inner.waiters);
            let Some(pos) = inner.waiters.iter().position(|w| w.name == name) else {
                return;
            };
            if inner.waiters[pos].key == key {
                return;
            }
            // The entry survived `prune_dead`, so its task is still alive.
            let token = inner.waiters[pos]
                .alive
                .upgrade()
                .expect("queued waiter is alive");
            inner.waiters.remove(pos);
            upsert(&mut inner.waiters, name, key, &token);
        }
        self.notify.notify_waiters();
    }
}

fn matches_front(w: &Waiter, token: &Arc<()>) -> bool {
    w.alive.upgrade().is_some_and(|t| Arc::ptr_eq(&t, token))
}

/// Insert (or move) the queue entry for `name`, sorted by key.
/// Stable: an entry with an equal key is inserted *after* existing equal
/// keys, preserving FIFO among identical keys. An existing entry with an
/// unchanged key keeps its position.
fn upsert(waiters: &mut VecDeque<Waiter>, name: &str, key: (Tier, u32, u64), token: &Arc<()>) {
    if let Some(pos) = waiters.iter().position(|w| w.name == name) {
        if waiters[pos].key == key {
            return;
        }
        waiters.remove(pos);
    }
    let pos = waiters
        .iter()
        .position(|w| w.key > key)
        .unwrap_or(waiters.len());
    waiters.insert(pos, Waiter {
        name: name.to_string(),
        key,
        alive: Arc::downgrade(token),
    });
}

/// Remove entries whose waiting task has died.
fn prune_dead(waiters: &mut VecDeque<Waiter>) {
    waiters.retain(|w| w.alive.upgrade().is_some());
}

/// A held inference slot. Drop it (or let it be dropped) to release.
pub struct Slot {
    sched: Option<Scheduler>,
    held: bool,
}

impl Slot {
    /// An inert slot that holds nothing (already released, or the scheduler
    /// is unlimited). Dropping it has no effect.
    pub fn released() -> Self {
        Self {
            sched: None,
            held: false,
        }
    }

    /// Whether a limited-scheduler slot is currently held. Always `false`
    /// for an unlimited scheduler (nothing to hold).
    pub fn is_held(&self) -> bool {
        self.sched.is_some() && self.held
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let Some(sched) = self.sched.as_ref() else {
            return;
        };
        if !self.held {
            return;
        }
        let mut inner = sched.inner.lock().unwrap();
        prune_dead(&mut inner.waiters);
        inner.active = inner.active.saturating_sub(1);
        drop(inner);
        sched.active_count.fetch_sub(1, Ordering::Relaxed);
        sched.notify.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    type Key = (Tier, u32, u64);

    /// Run `n` agents against a 1-slot scheduler; they join the queue in
    /// spawn order (staggered) but must run in key order.
    async fn run_order(keys: Vec<Key>) -> Vec<Key> {
        let sched = Scheduler::new(Some(1));
        let order = Arc::new(Mutex::new(Vec::new()));

        // Occupy the slot so everyone else queues.
        let blocker = sched.acquire("blocker", (Tier::Normal, 0, 0)).await;

        let mut handles = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            let key = *key; // owned copy: the spawned future must be 'static
            let sched = sched.clone();
            let order = order.clone();
            handles.push(tokio::spawn(async move {
                // Stagger so queue insertion order == spawn order.
                tokio::time::sleep(Duration::from_millis(10 * i as u64 + 10)).await;
                let _slot = sched.acquire(&format!("w{i}"), key).await;
                order.lock().unwrap().push(key);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }));
        }
        // Give waiters time to queue, then free the slot.
        tokio::time::sleep(Duration::from_millis(10 * keys.len() as u64 + 50)).await;
        drop(blocker);
        for h in handles {
            h.await.unwrap();
        }
        let result = order.lock().unwrap().clone();
        result
    }

    #[tokio::test]
    async fn orders_by_tier_then_depth_then_created() {
        let got = run_order(vec![
            (Tier::Yielded, 0, 0), // queued first, served last
            (Tier::Normal, 1, 1),
            (Tier::High, 2, 2),
            (Tier::Normal, 0, 3),
        ])
        .await;
        assert_eq!(
            got,
            vec![
                (Tier::High, 2, 2),
                (Tier::Normal, 0, 3),
                (Tier::Normal, 1, 1),
                (Tier::Yielded, 0, 0),
            ]
        );
    }

    #[tokio::test]
    async fn stable_fifo_for_equal_keys() {
        // Same key: run order must equal queue order (creation order).
        let got = run_order(vec![
            (Tier::Normal, 0, 1),
            (Tier::Normal, 0, 2),
            (Tier::Normal, 0, 3),
        ])
        .await;
        assert_eq!(got, vec![(Tier::Normal, 0, 1), (Tier::Normal, 0, 2), (Tier::Normal, 0, 3)]);
    }

    #[tokio::test]
    async fn parallel_slots_all_served() {
        let sched = Scheduler::new(Some(2));
        let s1 = sched.acquire("s1", (Tier::Normal, 0, 0)).await;
        let s2 = sched.acquire("s2", (Tier::Normal, 0, 1)).await;
        assert_eq!(sched.active(), 2);
        // Third must wait.
        let sched2 = sched.clone();
        let waiter = tokio::spawn(async move {
            let _s = sched2.acquire("s3", (Tier::Normal, 0, 2)).await;
            true
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(sched.active(), 2);
        drop(s1);
        assert!(waiter.await.unwrap(), "waiter should get the freed slot");
        drop(s2);
        assert_eq!(sched.active(), 0);
    }

    #[tokio::test]
    async fn dead_front_waiter_is_pruned_and_others_proceed() {
        let sched = Scheduler::new(Some(1));
        let blocker = sched.acquire("blocker", (Tier::Normal, 0, 0)).await;
        // `dead` queues first with a BETTER key than `alive`, so its entry
        // sits in front. If pruning failed, `alive` could never take the slot.
        let sched2 = sched.clone();
        let dead = tokio::spawn(async move {
            let _s = sched2.acquire("dead", (Tier::Normal, 0, 1)).await;
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(sched.queued(), 1);
        dead.abort();
        let sched3 = sched.clone();
        let alive = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let _s = sched3.acquire("alive", (Tier::Normal, 0, 2)).await;
            true
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(blocker);
        let done = tokio::time::timeout(Duration::from_secs(5), alive)
            .await
            .expect("alive waiter deadlocked behind a dead queue entry")
            .unwrap();
        assert!(done);
        // Give the runtime a moment to run `alive`'s final re-check/prune.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(sched.queued(), 0);
    }

    #[tokio::test]
    async fn unlimited_never_blocks() {
        let sched = Scheduler::new(None);
        for _ in 0..10 {
            let _s = sched.acquire("w", (Tier::Normal, 0, 0)).await;
        }
        assert_eq!(sched.active(), 0);
    }

    /// A waiter whose tier changes while queued must be re-sorted: the woken
    /// (HIGH) agent runs before the better-key agent that was queued first.
    /// Regression test for stale queue keys.
    #[tokio::test]
    async fn update_key_lets_woken_waiter_jump_the_queue() {
        let sched = Scheduler::new(Some(1));
        let order: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let blocker = sched.acquire("blocker", (Tier::Normal, 0, 0)).await;

        // `root` queues first with the best key (root, created earlier).
        let sched2 = sched.clone();
        let order2 = order.clone();
        let root = tokio::spawn(async move {
            let _s = sched2.acquire("root", (Tier::Normal, 0, 1)).await;
            order2.lock().unwrap().push("root");
        });
        // `sub` queues behind it with a worse key.
        let sched3 = sched.clone();
        let order3 = order.clone();
        let sub = tokio::spawn(async move {
            let _s = sched3.acquire("sub", (Tier::Normal, 1, 2)).await;
            order3.lock().unwrap().push("sub");
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(sched.queued(), 2);

        // The sub is woken while queued: its key becomes HIGH.
        sched.update_key("sub", (Tier::High, 1, 2));
        drop(blocker);
        let _ = tokio::time::timeout(Duration::from_secs(5), root).await;
        let _ = tokio::time::timeout(Duration::from_secs(5), sub).await;
        assert_eq!(*order.lock().unwrap(), vec!["sub", "root"]);
    }

    /// update_key on an agent that is not queued must be a harmless no-op.
    #[tokio::test]
    async fn update_key_unknown_agent_is_noop() {
        let sched = Scheduler::new(Some(1));
        sched.update_key("nobody", (Tier::High, 0, 0));
        let _s = sched.acquire("w", (Tier::Normal, 0, 0)).await;
        assert_eq!(sched.active(), 1);
        assert_eq!(sched.queued(), 0);
    }

    #[test]
    fn tier_ordering_matches_plan() {
        assert!(Tier::High < Tier::Normal);
        assert!(Tier::Normal < Tier::Yielded);
    }

    /// The agent loop's long-tool release: replacing a held slot with an
    /// inert one frees capacity for the next agent immediately.
    #[tokio::test]
    async fn released_slot_frees_capacity() {
        let sched = Scheduler::new(Some(1));
        let mut slot = sched.acquire("a", (Tier::Normal, 0, 0)).await;
        assert!(slot.is_held());
        drop(std::mem::replace(&mut slot, Slot::released()));
        assert!(!slot.is_held());
        let s2 = sched.acquire("b", (Tier::Normal, 0, 1)).await;
        assert!(s2.is_held());
        assert_eq!(sched.active(), 1);
    }

    /// An unlimited scheduler never reports a held slot; re-acquiring
    /// (`ensure_slot`) is then an instant no-op grant.
    #[tokio::test]
    async fn unlimited_slot_is_never_held() {
        let sched = Scheduler::new(None);
        let slot = sched.acquire("a", (Tier::Normal, 0, 0)).await;
        assert!(!slot.is_held());
        assert_eq!(sched.active(), 0);
    }
}
