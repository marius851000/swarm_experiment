//! Swarm core: the live agent hierarchy, priority tiers, and timers.
//!
//! [`Core`] is the single source of truth for *who exists*: the roster in
//! creation order, per-agent hierarchy metadata (parent / depth / created /
//! paused), the volatile priority tiers, and pending scheduled messages.
//! Every mutation atomically re-saves `swarm.json` (same file as the roster
//! + goal), so the hierarchy survives crashes exactly like agent state.
//!
//! Priority tiers are deliberately **not** persisted: after a restart every
//! agent is NORMAL (PLAN §16.3).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use tokio::sync::RwLock;
use tokio::task::JoinHandle;

use crate::persistence::{
    AgentMeta, RegularReminder, Store, SwarmState, Timer, STATE_VERSION,
};
use crate::scheduler::{Scheduler, Tier};
use crate::time::now_epoch;
use crate::user::USER_NAME;

/// Registry of running agent tasks (name + join handle).
type HandleRegistry = Arc<Mutex<Vec<(String, JoinHandle<()>)>>>;

/// Minimum interval for a recurring reminder. Each fire wakes the owner at
/// high priority; anything shorter would pin the agent at HIGH forever.
pub const MIN_REMINDER_INTERVAL_SECS: u64 = 10;

/// One agent's view of the hierarchy (for prompts and tool validation).
#[derive(Debug, Clone)]
pub struct RoleInfo {
    pub name: String,
    pub is_root: bool,
    /// Immediate parent; `None` for roots.
    pub parent: Option<String>,
    /// This agent's direct children, in creation order.
    pub children: Vec<String>,
    /// The other root agents (only meaningful when `is_root`).
    pub peers: Vec<String>,
}

/// One agent's scheduling status, for the `logs/status.txt` debug file.
#[derive(Debug, Clone)]
pub struct AgentStatus {
    pub name: String,
    /// Immediate parent; `None` for a root agent.
    pub parent: Option<String>,
    /// Distance from the nearest root (roots are 0).
    pub depth: u32,
    pub tier: Tier,
    /// Bailed sub-agent waiting for its parent.
    pub paused: bool,
    /// Currently holding an inference slot / executing a turn.
    pub running: bool,
}

struct Inner {
    /// Roster in creation order: CLI roots first, sub-agents appended.
    roster: Vec<String>,
    meta: HashMap<String, AgentMeta>,
    /// Persisted priority tiers, so a restart keeps yielded/high agents
    /// in their tier.
    tiers: HashMap<String, Tier>,
    /// Agents currently executing a turn (volatile, debug status only).
    running: HashSet<String>,
    timers: Vec<Timer>,
    /// Recurring reminders (`add_regular_reminder`), delivered to self.
    reminders: Vec<RegularReminder>,
}

/// Shared core. Cheaply cloneable; handed to every agent task.
#[derive(Clone)]
pub struct Core {
    inner: Arc<RwLock<Inner>>,
    store: Arc<Store>,
    goal: String,
    /// Join handles for every running agent task (static roots and dynamic
    /// sub-agents), so shutdown can wait for all of them. Volatile — not
    /// persisted, not part of the RwLock-protected state.
    handles: HandleRegistry,
    /// Wired once by `Swarm::start` so tier changes can re-sort the live
    /// wait queue (a woken agent must not keep its stale queue position).
    sched: Arc<Mutex<Option<Arc<Scheduler>>>>,
}

impl Core {
    /// Fresh core from an already-resolved state (used by tests).
    pub fn from_state(goal: String, state: SwarmState, store: Arc<Store>) -> Arc<Self> {
        let mut meta = HashMap::new();
        for name in &state.agents {
            meta.entry(name.clone()).or_insert_with(|| AgentMeta {
                parent: None,
                depth: 0,
                created: now_epoch(),
                paused: false,
            });
        }
        for (name, m) in &state.agents_meta {
            if state.agents.iter().any(|a| a == name) {
                meta.insert(name.clone(), m.clone());
            }
        }
        // Tiers persist (since they now survive restarts): keep roster
        // members only, defaulting anything missing to NORMAL.
        let mut tiers = state.tiers;
        tiers.retain(|name, _| state.agents.iter().any(|a| a == name));
        for name in &state.agents {
            tiers.entry(name.clone()).or_insert(Tier::Normal);
        }
        Arc::new(Self {
            inner: Arc::new(RwLock::new(Inner {
                roster: state.agents,
                meta,
                tiers,
                running: HashSet::new(),
                timers: state.timers,
                reminders: state.reminders,
            })),
            store,
            goal,
            handles: Arc::new(Mutex::new(Vec::new())),
            sched: Arc::new(Mutex::new(None)),
        })
    }

    /// Wire the inference scheduler (called once by `Swarm::start`, after
    /// both are built).
    pub fn set_scheduler(&self, sched: Arc<Scheduler>) {
        *self.sched.lock().unwrap() = Some(sched);
    }

    /// Push an agent's fresh scheduler key to the live wait queue. No-op
    /// when no scheduler is wired or the agent is not currently queued.
    fn republish_key(&self, name: &str, key: (Tier, u32, u64)) {
        if let Some(sched) = self.sched.lock().unwrap().as_ref() {
            sched.update_key(name, key);
        }
    }

    // ---------------------------------------------------------------- handles

    /// Register a running agent task so shutdown can wait for it.
    pub fn register_handle(&self, name: String, h: tokio::task::JoinHandle<()>) {
        self.handles.lock().unwrap().push((name, h));
    }

    /// Take all registered handles (the registry is emptied).
    pub fn drain_handles(&self) -> Vec<(String, tokio::task::JoinHandle<()>)> {
        std::mem::take(&mut *self.handles.lock().unwrap())
    }

    /// Load (or freshly create) the core from `--dir`, applying
    /// `--agents`-driven root extension/truncation to a reloaded state.
    ///
    /// Truncation drops excess roots *and their entire sub-agent
    /// subtrees* (with a warning); expansion appends new roots after all
    /// existing entries. The adjusted state is saved before returning.
    pub async fn load(
        cfg_agents: usize,
        cfg_names: &Option<Vec<String>>,
        cfg_goal: &Option<String>,
        store: Arc<Store>,
    ) -> Result<Arc<Self>, String> {
        let existing = store.load_swarm().await.map_err(|e| e.to_string())?;
        let (goal, state) = match existing {
            None => {
                let goal = cfg_goal
                    .clone()
                    .ok_or_else(|| {
                        format!(
                            "--goal is required on a fresh start (no state found in {})",
                            store.root().display()
                        )
                    })?;
                let roster = names_for(cfg_agents, cfg_names, &[]);
                let now = now_epoch();
                let mut meta = HashMap::new();
                for (i, name) in roster.iter().enumerate() {
                    meta.insert(
                        name.clone(),
                        AgentMeta {
                            parent: None,
                            depth: 0,
                            // Stagger so roots have a deterministic creation order.
                            created: now + i as u64,
                            paused: false,
                        },
                    );
                }
                tracing::info!(agents = cfg_agents, "fresh start");
                (
                    goal.clone(),
                    SwarmState {
                        version: STATE_VERSION,
                        goal,
                        agents: roster,
                        agents_meta: meta,
                        timers: Vec::new(),
                        reminders: Vec::new(),
                        tiers: HashMap::new(),
                    },
                )
            }
            Some(existing) => {
                if existing.version != STATE_VERSION {
                    return Err(format!(
                        "state in {} is version {}, this swarm understands version {STATE_VERSION} — \
                         refusing to guess",
                        store.root().display(),
                        existing.version
                    ));
                }
                let mut state = existing;
                let goal = state.goal.clone();
                adjust_roots(&mut state, cfg_agents, cfg_names);
                (goal, state)
            }
        };
        let core = Self::from_state(goal, state, store);
        core.save_inner().await.map_err(|e| e.to_string())?;
        Ok(core)
    }

    pub fn goal(&self) -> &str {
        &self.goal
    }

    // ---------------------------------------------------------------- roster

    /// Full roster in creation order (roots first, sub-agents interleaved
    /// in the order they were spawned).
    pub async fn roster(&self) -> Vec<String> {
        self.inner.read().await.roster.clone()
    }

    /// Root agents only, in creation order.
    pub async fn roots(&self) -> Vec<String> {
        let g = self.inner.read().await;
        g.roster
            .iter()
            .filter(|n| g.meta.get(*n).is_none_or(|m| m.parent.is_none()))
            .cloned()
            .collect()
    }

    pub async fn meta(&self, name: &str) -> Option<AgentMeta> {
        self.inner.read().await.meta.get(name).cloned()
    }

    pub async fn parent_of(&self, name: &str) -> Option<String> {
        self.inner
            .read()
            .await
            .meta
            .get(name)
            .and_then(|m| m.parent.clone())
    }

    /// Direct children of `name`, in creation order.
    pub async fn children_of(&self, name: &str) -> Vec<String> {
        let g = self.inner.read().await;
        g.roster
            .iter()
            .filter(|n| g.meta.get(*n).is_some_and(|m| m.parent.as_deref() == Some(name)))
            .cloned()
            .collect()
    }

    pub async fn role_info(&self, name: &str) -> Option<RoleInfo> {
        let g = self.inner.read().await;
        let meta = g.meta.get(name)?;
        let children = g
            .roster
            .iter()
            .filter(|n| g.meta.get(*n).is_some_and(|m| m.parent.as_deref() == Some(name)))
            .cloned()
            .collect();
        let peers = g
            .roster
            .iter()
            .filter(|n| {
                *n != name
                    && g.meta.get(*n).is_some_and(|m| m.parent.is_none())
            })
            .cloned()
            .collect();
        Some(RoleInfo {
            name: name.into(),
            is_root: meta.parent.is_none(),
            parent: meta.parent.clone(),
            children,
            peers,
        })
    }

    pub async fn is_known(&self, name: &str) -> bool {
        self.inner.read().await.roster.iter().any(|n| n == name)
    }

    /// Snapshot of every agent's hierarchy + scheduling status, in roster
    /// (creation) order, taken under a single read lock. Used by the
    /// `logs/status.txt` debug task.
    pub async fn status_snapshot(&self) -> Vec<AgentStatus> {
        let g = self.inner.read().await;
        g.roster
            .iter()
            .map(|name| {
                let m = g.meta.get(name);
                AgentStatus {
                    name: name.clone(),
                    parent: m.and_then(|m| m.parent.clone()),
                    depth: m.map(|m| m.depth).unwrap_or(0),
                    tier: g.tiers.get(name).copied().unwrap_or(Tier::Normal),
                    paused: m.is_some_and(|m| m.paused),
                    running: g.running.contains(name),
                }
            })
            .collect()
    }

    // ---------------------------------------------------------------- tiers

    /// Current tier (NORMAL for unknown/never-set agents).
    pub async fn tier(&self, name: &str) -> Tier {
        self.inner
            .read()
            .await
            .tiers
            .get(name)
            .copied()
            .unwrap_or(Tier::Normal)
    }

    /// Scheduler key for an agent: (tier, depth, created).
    pub async fn sched_key(&self, name: &str) -> (Tier, u32, u64) {
        let g = self.inner.read().await;
        let tier = g.tiers.get(name).copied().unwrap_or(Tier::Normal);
        let m = g.meta.get(name);
        let (depth, created) = m
            .map(|m| (m.depth, m.created))
            .unwrap_or((0, now_epoch()));
        (tier, depth, created)
    }

    /// A message arrived for `name`: clears YIELDED, sets HIGH (§16.3), and
    /// ends a `paused` state (persisted when it actually changed). The
    /// agent's wait-queue entry is re-sorted so a woken agent really jumps
    /// the queue instead of keeping its stale position.
    pub async fn on_message_received(&self, name: &str) {
        let mut g = self.inner.write().await;
        let mut new_key = None;
        let mut tier_changed = false;
        if g.roster.iter().any(|n| n == name) {
            tier_changed = g.tiers.get(name).copied().unwrap_or(Tier::Normal) != Tier::High;
            g.tiers.insert(name.to_string(), Tier::High);
            new_key = g.meta.get(name).map(|m| (Tier::High, m.depth, m.created));
        }
        let was_paused = g
            .meta
            .get_mut(name)
            .is_some_and(|m| {
                let changed = m.paused;
                m.paused = false;
                changed
            });
        drop(g);
        if let Some(key) = new_key {
            self.republish_key(name, key);
        }
        if tier_changed || was_paused {
            let _ = self.save_inner().await;
        }
    }

    /// `yield` state machine (§16.3). Returns the tier after the call.
    /// HIGH → NORMAL (clears HIGH, does not yield); NORMAL → YIELDED;
    /// YIELDED → no-op.
    pub async fn do_yield(&self, name: &str) -> Tier {
        let mut g = self.inner.write().await;
        let old = g.tiers.get(name).copied().unwrap_or(Tier::Normal);
        let next = match old {
            Tier::High => Tier::Normal,
            Tier::Normal => Tier::Yielded,
            Tier::Yielded => Tier::Yielded,
        };
        g.tiers.insert(name.to_string(), next);
        let new_key = g.meta.get(name).map(|m| (next, m.depth, m.created));
        drop(g);
        // The caller holds a slot, so this is normally a no-op — but keep
        // the queue consistent should the agent already be waiting again.
        if let Some(key) = new_key {
            self.republish_key(name, key);
        }
        if next != old {
            let _ = self.save_inner().await;
        }
        next
    }

    /// A YIELDED agent started running: reset to NORMAL (§16.3). HIGH is left
    /// alone — a message wake takes precedence over the run-start reset.
    pub async fn on_run_start(&self, name: &str) {
        let mut g = self.inner.write().await;
        let mut new_key = None;
        if g.tiers.get(name).copied() == Some(Tier::Yielded) {
            g.tiers.insert(name.to_string(), Tier::Normal);
            new_key = g.meta.get(name).map(|m| (Tier::Normal, m.depth, m.created));
        }
        drop(g);
        if let Some(key) = new_key {
            self.republish_key(name, key);
            let _ = self.save_inner().await;
        }
    }

    /// Mark whether `name` is currently executing a turn (holding an
    /// inference slot). Volatile — debug status only, never persisted.
    pub async fn set_running(&self, name: &str, running: bool) {
        let mut g = self.inner.write().await;
        if running {
            g.running.insert(name.to_string());
        } else {
            g.running.remove(name);
        }
    }

    // ---------------------------------------------------------------- paused

    pub async fn is_paused(&self, name: &str) -> bool {
        self.inner
            .read()
            .await
            .meta
            .get(name)
            .is_some_and(|m| m.paused)
    }

    /// Mark a bailed sub-agent paused (persisted; stays paused across
    /// restart until its parent messages it). A paused agent also drops to
    /// the YIELDED tier so it never competes for slots; its parent's wake
    /// message raises it straight to HIGH via `on_message_received`.
    pub async fn mark_paused(&self, name: &str) {
        let mut g = self.inner.write().await;
        if let Some(m) = g.meta.get_mut(name) {
            m.paused = true;
        }
        let mut new_key = None;
        if g.roster.iter().any(|n| n == name) {
            g.tiers.insert(name.to_string(), Tier::Yielded);
            new_key = g.meta.get(name).map(|m| (Tier::Yielded, m.depth, m.created));
        }
        drop(g);
        if let Some(key) = new_key {
            self.republish_key(name, key);
        }
        let _ = self.save_inner().await;
    }

    // --------------------------------------------------------------- sending

    /// Whether `from` may `send_message` to `to` (§16.1 hierarchy rules):
    /// parent ↔ immediate child, root ↔ root, root → `user`. Nothing else.
    pub async fn can_send(&self, from: &str, to: &str) -> bool {
        if from == to {
            return false;
        }
        if to == USER_NAME {
            let g = self.inner.read().await;
            return g
                .meta
                .get(from)
                .is_some_and(|m| m.parent.is_none());
        }
        let g = self.inner.read().await;
        let m_from = match g.meta.get(from) {
            Some(m) => m,
            None => return false,
        };
        let m_to = match g.meta.get(to) {
            Some(m) => m,
            None => return false,
        };
        if m_to.parent.as_deref() == Some(from) {
            return true; // parent → child
        }
        if m_from.parent.as_deref() == Some(to) {
            return true; // child → immediate parent
        }
        m_from.parent.is_none() && m_to.parent.is_none() // root ↔ root
    }

    // ---------------------------------------------------------------- timers

    /// Schedule a delayed message. `to == from` (self-reminder) is allowed
    /// for everyone; anything else must be a valid `send_message` target.
    /// Returns the absolute fire time (epoch seconds).
    pub async fn schedule(
        &self,
        from: &str,
        to: &str,
        text: &str,
        delay_secs: u64,
    ) -> Result<u64, String> {
        if !self.is_known(from).await {
            return Err(format!("unknown agent {from:?}"));
        }
        if to != from && !self.can_send(from, to).await {
            return Err(format!("cannot send from {from:?} to {to:?}"));
        }
        if to == USER_NAME {
            // Only roots may message the user; a timer to `user` would be
            // undeliverable for a sub-agent.
            return Err("cannot schedule a message to the user from a sub-agent".into());
        }
        let fire_at = now_epoch().saturating_add(delay_secs);
        let mut g = self.inner.write().await;
        g.timers.push(Timer {
            fire_at,
            from: from.into(),
            to: to.into(),
            text: text.into(),
        });
        let timers = g.timers.clone();
        drop(g);
        let _ = self.save_inner().await;
        // Return even if the save failed; the in-memory timer still fires
        // (worst case it is lost on crash, which matches the message bus).
        tracing::debug!(from, to, fire_at, "timer scheduled; pending={}", timers.len());
        Ok(fire_at)
    }

    /// Remove and return every timer whose fire time has passed. The
    /// caller is responsible for delivery (and `on_message_received`).
    pub async fn fire_due(&self, now: u64) -> Vec<Timer> {
        let mut g = self.inner.write().await;
        let due: Vec<Timer> = g
            .timers
            .iter()
            .filter(|t| t.fire_at <= now)
            .cloned()
            .collect();
        if !due.is_empty() {
            g.timers.retain(|t| t.fire_at > now);
            drop(g);
            let _ = self.save_inner().await;
        }
        due
    }

    pub async fn pending_timers(&self) -> Vec<Timer> {
        self.inner.read().await.timers.clone()
    }

    // -------------------------------------------------------------- reminders

    /// Add (or replace) a recurring reminder: delivers `text` from `from` to
    /// itself every `interval_secs`, first fire `interval_secs` from now.
    /// Re-adding an existing name replaces it (idempotent update). Returns
    /// the first fire time (epoch seconds).
    pub async fn add_reminder(
        &self,
        from: &str,
        name: &str,
        text: &str,
        interval_secs: u64,
    ) -> Result<u64, String> {
        if !self.is_known(from).await {
            return Err(format!("unknown agent {from:?}"));
        }
        let name = name.trim();
        if name.is_empty() {
            return Err("reminder name is empty".into());
        }
        if text.trim().is_empty() {
            return Err("reminder text is empty".into());
        }
        if interval_secs < MIN_REMINDER_INTERVAL_SECS {
            return Err(format!(
                "interval_secs must be at least {MIN_REMINDER_INTERVAL_SECS} (each fire wakes \
                 you at high priority; shorter intervals would pin you there)"
            ));
        }
        let next_fire_at = now_epoch().saturating_add(interval_secs);
        let replaced;
        {
            let mut g = self.inner.write().await;
            replaced = g
                .reminders
                .iter_mut()
                .find(|r| r.from == from && r.name == name)
                .map(|r| {
                    r.next_fire_at = next_fire_at;
                    r.interval_secs = interval_secs;
                    r.text = text.into();
                })
                .is_some();
            if !replaced {
                g.reminders.push(RegularReminder {
                    name: name.into(),
                    next_fire_at,
                    interval_secs,
                    from: from.into(),
                    text: text.into(),
                });
            }
        }
        let _ = self.save_inner().await;
        tracing::debug!(from, name, interval_secs, replaced, "reminder added");
        Ok(next_fire_at)
    }

    /// Delete the reminder `name` owned by `from`. Errors if it does not exist.
    pub async fn delete_reminder(&self, from: &str, name: &str) -> Result<(), String> {
        let mut g = self.inner.write().await;
        let before = g.reminders.len();
        g.reminders.retain(|r| !(r.from == from && r.name == name));
        let removed = before != g.reminders.len();
        drop(g);
        if !removed {
            return Err(format!(
                "no reminder named {name:?} (use list_regular_reminder to see yours)"
            ));
        }
        let _ = self.save_inner().await;
        Ok(())
    }

    /// All reminders owned by `from`.
    pub async fn list_reminders(&self, from: &str) -> Vec<RegularReminder> {
        self.inner
            .read()
            .await
            .reminders
            .iter()
            .filter(|r| r.from == from)
            .cloned()
            .collect()
    }

    /// Fire every reminder whose time has come: return them as one-shot
    /// [`Timer`]s for delivery, and advance each one's `next_fire_at` past
    /// `now` — catch-up skips missed fires after downtime (one message, not
    /// a burst). The caller delivers and calls `on_message_received`.
    pub async fn fire_due_reminders(&self, now: u64) -> Vec<Timer> {
        let mut g = self.inner.write().await;
        let mut due = Vec::new();
        for r in g.reminders.iter_mut() {
            if r.next_fire_at > now {
                continue;
            }
            due.push(Timer {
                fire_at: now,
                from: r.from.clone(),
                to: r.from.clone(),
                text: r.text.clone(),
            });
            let interval = r.interval_secs.max(1);
            let mut next = r.next_fire_at;
            while next <= now {
                next = next.saturating_add(interval);
            }
            r.next_fire_at = next;
        }
        let dirty = !due.is_empty();
        drop(g);
        if dirty {
            let _ = self.save_inner().await;
        }
        due
    }

    // ---------------------------------------------------------------- spawn

    /// Allocate the next child name for `parent` (§16.1):
    /// `parent` + "-" + (max trailing numeric segment among existing
    /// children + 1), i.e. `agent-0-1`, `agent-0-2`, `agent-0-1-1`.
    pub async fn next_child_name(&self, parent: &str) -> Option<String> {
        let g = self.inner.read().await;
        let taken: HashSet<&str> = g.roster.iter().map(|s| s.as_str()).collect();
        let mut max_n = 0u64;
        for name in g.roster.iter() {
            if g
                .meta
                .get(name.as_str())
                .is_some_and(|m| m.parent.as_deref() == Some(parent))
            {
                if let Some(last) = name.rsplit('-').next() {
                    if let Ok(n) = last.parse::<u64>() {
                        max_n = max_n.max(n);
                    }
                }
            }
        }
        let mut n = max_n + 1;
        loop {
            let cand = format!("{parent}-{n}");
            if !taken.contains(cand.as_str()) {
                return Some(cand);
            }
            n += 1;
        }
    }

    /// Register a new child of `parent` (name already allocated) and save.
    /// Returns the child's metadata.
    pub async fn register_child(
        &self,
        parent: &str,
        name: &str,
    ) -> Result<AgentMeta, String> {
        let mut g = self.inner.write().await;
        if g.roster.iter().any(|n| n == name) {
            return Err(format!("agent {name:?} already exists"));
        }
        let parent_meta = g
            .meta
            .get(parent)
            .ok_or_else(|| format!("unknown parent {parent:?}"))?;
        let meta = AgentMeta {
            parent: Some(parent.to_string()),
            depth: parent_meta.depth.saturating_add(1),
            created: now_epoch(),
            paused: false,
        };
        g.roster.push(name.to_string());
        g.meta.insert(name.to_string(), meta.clone());
        g.tiers.insert(name.to_string(), Tier::Normal);
        drop(g);
        let _ = self.save_inner().await;
        Ok(meta)
    }

    // ---------------------------------------------------------------- state

    /// Snapshot of the persisted state (tests / debug).
    pub async fn state(&self) -> SwarmState {
        let g = self.inner.read().await;
        SwarmState {
            version: STATE_VERSION,
            goal: self.goal.clone(),
            agents: g.roster.clone(),
            agents_meta: g.meta.clone(),
            timers: g.timers.clone(),
            reminders: g.reminders.clone(),
            tiers: g.tiers.clone(),
        }
    }

    /// Atomic `swarm.json` save. Failures are logged, not fatal: the
    /// in-memory core stays authoritative for this process.
    pub async fn save(&self) {
        if let Err(e) = self.save_inner().await {
            tracing::error!(error = %e, "failed to save swarm.json");
        }
    }

    async fn save_inner(&self) -> std::io::Result<()> {
        let state = self.state().await;
        self.store.save_swarm(&state).await
    }
}

/// Extend/truncate the root count of a reloaded state to `cfg_agents`.
/// Dropped roots take their entire sub-agent subtrees with them.
fn adjust_roots(state: &mut SwarmState, cfg_agents: usize, cfg_names: &Option<Vec<String>>) {
    let roots_before: Vec<String> = state
        .agents
        .iter()
        .filter(|n| state.agents_meta.get(*n).is_none_or(|m| m.parent.is_none()))
        .cloned()
        .collect();
    if cfg_agents == roots_before.len() {
        return;
    }
    if cfg_agents > roots_before.len() {
        let added = names_for(cfg_agents - roots_before.len(), cfg_names, &state.agents);
        let now = now_epoch();
        for (i, name) in added.iter().enumerate() {
            state.agents.push(name.clone());
            state.agents_meta.insert(
                name.clone(),
                AgentMeta {
                    parent: None,
                    depth: 0,
                    created: now + i as u64,
                    paused: false,
                },
            );
        }
        tracing::info!(
            old = roots_before.len(),
            new = cfg_agents,
            added = ?added,
            "extending root roster"
        );
        return;
    }
    // Truncation: drop the last (cfg_agents - target) roots + subtrees.
    let drop_count = roots_before.len() - cfg_agents;
    let dropped_roots: Vec<String> = roots_before.iter().rev().take(drop_count).cloned().collect();
    let mut drop_set: HashSet<String> = HashSet::new();
    for root in &dropped_roots {
        drop_set.insert(root.clone());
        // Breadth-first descent through children.
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(root.clone());
        while let Some(n) = queue.pop_front() {
            for other in state.agents.iter() {
                if state.agents_meta.get(other).is_some_and(|m| m.parent.as_deref() == Some(n.as_str()))
                    && drop_set.insert(other.clone())
                {
                    queue.push_back(other.clone());
                }
            }
        }
    }
    state.agents.retain(|n| !drop_set.contains(n.as_str()));
    let mut removed = 0usize;
    state
        .agents_meta
        .retain(|n, _| if drop_set.contains(n.as_str()) { removed += 1; false } else { true });
    // Timers whose sender or recipient was dropped are dropped too.
    state
        .timers
        .retain(|t| !drop_set.contains(t.from.as_str()) && !drop_set.contains(t.to.as_str()));
    // Reminders owned by dropped agents are dropped too.
    state
        .reminders
        .retain(|r| !drop_set.contains(r.from.as_str()));
    tracing::warn!(
        dropped = ?dropped_roots,
        dropped_agents = drop_set.len(),
        dropped_meta = removed,
        "truncating root roster (dropped agents' state files remain inert on disk)"
    );
}

/// Build `count` unique agent names: CLI `--names` first (skipping blanks and
/// already-taken names), then `agent-0`, `agent-1`, … skipping taken ones.
/// Never produces or accepts `"user"`.
pub fn names_for(count: usize, cli: &Option<Vec<String>>, taken: &[String]) -> Vec<String> {
    let mut taken_set: HashSet<&str> = taken.iter().map(|s| s.as_str()).collect();
    taken_set.insert(USER_NAME);
    let mut out: Vec<String> = Vec::with_capacity(count);
    if let Some(names) = cli {
        for n in names {
            if out.len() >= count {
                break;
            }
            let n = n.trim();
            if n.is_empty() || taken_set.contains(n) || out.iter().any(|x| x == n) {
                continue;
            }
            out.push(n.to_string());
        }
    }
    let mut i = 0usize;
    while out.len() < count {
        let cand = format!("agent-{i}");
        if !taken_set.contains(cand.as_str()) && !out.iter().any(|x| x == &cand) {
            out.push(cand);
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_core() -> (Arc<Core>, Arc<Store>) {
        let dir = std::env::temp_dir().join(format!(
            "swarm-core-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ));
        let store = Arc::new(Store::new(dir));
        let state = SwarmState {
            version: STATE_VERSION,
            goal: "g".into(),
            agents: vec!["agent-0".into(), "agent-1".into()],
            agents_meta: HashMap::new(),
            timers: Vec::new(),
            reminders: Vec::new(),
            tiers: HashMap::new(),
        };
        let core = Core::from_state("g".into(), state, store.clone());
        (core, store)
    }

    #[tokio::test]
    async fn can_send_rules() {
        let (core, _) = test_core();
        // roots ↔ roots
        assert!(core.can_send("agent-0", "agent-1").await);
        // self is rejected
        assert!(!core.can_send("agent-0", "agent-0").await);
        // unknown agents rejected
        assert!(!core.can_send("agent-0", "ghost").await);
        assert!(!core.can_send("ghost", "agent-0").await);
        // root → user; (sub → user tested after spawn)
        assert!(core.can_send("agent-0", USER_NAME).await);

        // Spawn a child of agent-0 and a grandchild.
        let child = core.next_child_name("agent-0").await.unwrap();
        assert_eq!(child, "agent-0-1");
        core.register_child("agent-0", &child).await.unwrap();
        let grand = core.next_child_name(&child).await.unwrap();
        assert_eq!(grand, "agent-0-1-1");
        core.register_child(&child, &grand).await.unwrap();

        // parent ↔ child only
        assert!(core.can_send("agent-0", &child).await);
        assert!(core.can_send(&child, "agent-0").await);
        // child → own parent only, never other roots
        assert!(!core.can_send(&child, "agent-1").await);
        assert!(!core.can_send(&child, USER_NAME).await);
        // grandchild: only child ↔ grand
        assert!(core.can_send(&child, &grand).await);
        assert!(core.can_send(&grand, &child).await);
        assert!(!core.can_send(&grand, "agent-0").await); // no grandparent
        assert!(!core.can_send("agent-0", &grand).await); // no grandchild
        // siblings
        let child2 = core.next_child_name("agent-0").await.unwrap();
        assert_eq!(child2, "agent-0-2");
        core.register_child("agent-0", &child2).await.unwrap();
        assert!(!core.can_send(&child, &child2).await);
    }

    #[tokio::test]
    async fn next_child_name_counters() {
        let (core, _) = test_core();
        for n in 1..=3 {
            let name = core.next_child_name("agent-0").await.unwrap();
            assert_eq!(name, format!("agent-0-{n}"));
            core.register_child("agent-0", &name).await.unwrap();
        }
        // Nested counter is per-parent.
        assert_eq!(core.next_child_name("agent-1").await.unwrap(), "agent-1-1");
        assert_eq!(core.next_child_name("agent-0-1").await.unwrap(), "agent-0-1-1");
    }

    #[tokio::test]
    async fn yield_state_machine() {
        let (core, _) = test_core();
        assert_eq!(core.tier("agent-0").await, Tier::Normal);
        // NORMAL → YIELDED
        assert_eq!(core.do_yield("agent-0").await, Tier::Yielded);
        // YIELDED → no-op
        assert_eq!(core.do_yield("agent-0").await, Tier::Yielded);
        // message received → HIGH
        core.on_message_received("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::High);
        // HIGH → NORMAL (clears high, does NOT yield)
        assert_eq!(core.do_yield("agent-0").await, Tier::Normal);
        // NORMAL → YIELDED again
        assert_eq!(core.do_yield("agent-0").await, Tier::Yielded);
        // message while YIELDED → HIGH
        core.on_message_received("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::High);
        // run start while HIGH keeps HIGH (message wake wins)
        core.on_run_start("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::High);
        // run start while YIELDED resets to NORMAL
        assert_eq!(core.do_yield("agent-0").await, Tier::Normal);
        assert_eq!(core.do_yield("agent-0").await, Tier::Yielded);
        core.on_run_start("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::Normal);
        // run start while NORMAL is a no-op
        core.on_run_start("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::Normal);
    }

    #[tokio::test]
    async fn schedule_and_fire() {
        let (core, store) = test_core();
        let fire_at = core
            .schedule("agent-0", "agent-1", "later", 3600)
            .await
            .unwrap();
        assert!(fire_at >= now_epoch());
        assert_eq!(core.pending_timers().await.len(), 1);
        // Not due yet.
        assert!(core.fire_due(now_epoch()).await.is_empty());
        // Self-reminder allowed.
        core.schedule("agent-0", "agent-0", "me later", 1)
            .await
            .unwrap();
        // Sub-agent cannot schedule to another root.
        let child = core.next_child_name("agent-0").await.unwrap();
        core.register_child("agent-0", &child).await.unwrap();
        assert!(core
            .schedule(&child, "agent-1", "nope", 5)
            .await
            .is_err());
        assert!(core
            .schedule(&child, &child, "ok", 5)
            .await
            .is_ok());
        // Due now → fires.
        let due = core.fire_due(u64::MAX).await;
        assert_eq!(due.len(), 3);
        assert!(due.iter().any(|t| t.to == "agent-1" && t.text == "later"));
        assert!(core.pending_timers().await.is_empty());
        // Persisted state has no timers left.
        let loaded: SwarmState =
            crate::persistence::read_json(&store.swarm_path()).await.unwrap().unwrap();
        assert!(loaded.timers.is_empty());
    }

    #[tokio::test]
    async fn reminder_lifecycle() {
        let (core, store) = test_core();
        // Validation.
        assert!(core.add_reminder("agent-0", "", "t", 60).await.is_err());
        assert!(core.add_reminder("agent-0", "n", " ", 60).await.is_err());
        assert!(core
            .add_reminder("agent-0", "n", "t", MIN_REMINDER_INTERVAL_SECS - 1)
            .await
            .is_err());
        assert!(core.add_reminder("ghost", "n", "t", 60).await.is_err());
        // Add two for agent-0, one for agent-1.
        let first = core
            .add_reminder("agent-0", "check", "check ci", 300)
            .await
            .unwrap();
        assert!(first >= now_epoch());
        core.add_reminder("agent-0", "stretch", "stand up", 60).await.unwrap();
        core.add_reminder("agent-1", "other", "other", 60).await.unwrap();
        let mine = core.list_reminders("agent-0").await;
        assert_eq!(mine.len(), 2);
        assert!(mine.iter().any(|r| r.name == "check" && r.interval_secs == 300));
        // Re-adding the same name replaces (update, not duplicate).
        core.add_reminder("agent-0", "check", "check ci v2", 120).await.unwrap();
        let mine = core.list_reminders("agent-0").await;
        assert_eq!(mine.len(), 2);
        let check = mine.iter().find(|r| r.name == "check").unwrap();
        assert_eq!(check.text, "check ci v2");
        assert_eq!(check.interval_secs, 120);
        // Delete.
        core.delete_reminder("agent-0", "stretch").await.unwrap();
        assert!(core.delete_reminder("agent-0", "stretch").await.is_err());
        // Cannot delete another agent's reminder by name.
        assert!(core.delete_reminder("agent-0", "other").await.is_err());
        assert_eq!(core.list_reminders("agent-1").await.len(), 1);
        // Persisted.
        let loaded: SwarmState =
            crate::persistence::read_json(&store.swarm_path()).await.unwrap().unwrap();
        assert_eq!(loaded.reminders.len(), 2);
    }

    #[tokio::test]
    async fn reminder_fires_and_reschedules() {
        let (core, _store) = test_core();
        let now = now_epoch();
        core.add_reminder("agent-0", "tick", "tick", 60).await.unwrap();
        // Not due yet.
        assert!(core.fire_due_reminders(now).await.is_empty());
        // Due: fires once as a self-addressed timer, next fire advanced.
        let due = core.fire_due_reminders(now + 61).await;
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].from, "agent-0");
        assert_eq!(due[0].to, "agent-0");
        assert_eq!(due[0].text, "tick");
        // Second fire one interval later.
        assert!(core.fire_due_reminders(now + 100).await.is_empty());
        let due = core.fire_due_reminders(now + 121).await;
        assert_eq!(due.len(), 1);
        // Catch-up: a long downtime fires once, not once per missed interval.
        let due = core.fire_due_reminders(now + 10_000).await;
        assert_eq!(due.len(), 1);
        assert!(core.fire_due_reminders(now + 10_000).await.is_empty());
        // Next fire is strictly in the future after catch-up.
        let r = &core.list_reminders("agent-0").await[0];
        assert!(r.next_fire_at > now + 10_000);
    }

    /// Downtime catch-up, end to end through the real reload path: a swarm
    /// stopped for hours must deliver, on its first tick after restart,
    /// every one-shot timer that came due while it was down (exactly once)
    /// and each due recurring reminder exactly once — never a burst of one
    /// message per missed interval, never a silent drop.
    #[tokio::test]
    async fn past_due_timers_fire_once_after_reload() {
        let dir = std::env::temp_dir().join(format!(
            "swarm-core-downtime-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ));
        let store = Arc::new(Store::new(dir.clone()));
        let now = now_epoch();
        // State as it looks after a 3-hour downtime: a self-reminder that
        // came due 1 hour into the downtime, and an hourly reminder that has
        // been due for 20 hours (20 missed fires).
        let state = SwarmState {
            version: STATE_VERSION,
            goal: "g".into(),
            agents: vec!["agent-0".into()],
            agents_meta: HashMap::new(),
            timers: vec![Timer {
                fire_at: now - 3600,
                from: "agent-0".into(),
                to: "agent-0".into(),
                text: "missed while down".into(),
            }],
            reminders: vec![RegularReminder {
                name: "hourly".into(),
                next_fire_at: now - 20 * 3600,
                interval_secs: 3600,
                from: "agent-0".into(),
                text: "hourly nudge".into(),
            }],
            tiers: HashMap::new(),
        };
        store.save_swarm(&state).await.unwrap();

        // Restart: the real load path (reads swarm.json from disk).
        let core = Core::load(1, &None, &None, store.clone()).await.unwrap();

        // First tick: the past-due one-shot fires exactly once and is gone.
        let due = core.fire_due(now).await;
        assert_eq!(due.len(), 1, "past-due timer must fire after reload");
        assert_eq!(due[0].text, "missed while down");
        assert!(core.pending_timers().await.is_empty());

        // The hourly reminder fires exactly ONCE (not 20 times), and its
        // next fire lands strictly in the future.
        let fired = core.fire_due_reminders(now).await;
        assert_eq!(fired.len(), 1, "catch-up delivers one message, not a burst");
        assert_eq!(fired[0].text, "hourly nudge");
        let r = &core.list_reminders("agent-0").await[0];
        assert!(r.next_fire_at > now, "next fire must be in the future");

        // An immediate second tick delivers nothing (no duplicates).
        assert!(core.fire_due(now).await.is_empty());
        assert!(core.fire_due_reminders(now).await.is_empty());

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn paused_flag_persists() {
        let (core, store) = test_core();
        let child = core.next_child_name("agent-0").await.unwrap();
        core.register_child("agent-0", &child).await.unwrap();
        core.mark_paused(&child).await;
        assert!(core.is_paused(&child).await);
        // Paused agents are also YIELDED until their parent wakes them.
        assert_eq!(core.tier(&child).await, Tier::Yielded);
        let loaded: SwarmState =
            crate::persistence::read_json(&store.swarm_path()).await.unwrap().unwrap();
        assert!(loaded
            .agents_meta
            .get(&child)
            .is_some_and(|m| m.paused));
        // A core reloaded from that state keeps the flag. Tiers persist:
        // the paused child keeps its YIELDED tier across a reload; agent-0
        // was NORMAL at save time and stays NORMAL.
        let goal = loaded.goal.clone();
        let reloaded = Core::from_state(goal, loaded, store.clone());
        assert!(reloaded.is_paused(&child).await);
        assert_eq!(reloaded.tier(&child).await, Tier::Yielded);
        assert_eq!(reloaded.tier("agent-0").await, Tier::Normal);
        core.on_message_received("agent-0").await;
        assert_eq!(core.tier("agent-0").await, Tier::High);
        // Waking a paused agent jumps it straight to HIGH.
        reloaded.on_message_received(&child).await;
        assert_eq!(reloaded.tier(&child).await, Tier::High);
        assert!(!reloaded.is_paused(&child).await);
    }

    #[tokio::test]
    async fn tiers_persist_across_reload() {
        let (core, store) = test_core();
        // NORMAL → YIELDED, persisted by do_yield.
        assert_eq!(core.do_yield("agent-0").await, Tier::Yielded);
        // HIGH for agent-1, persisted by on_message_received.
        core.on_message_received("agent-1").await;
        let loaded: SwarmState =
            crate::persistence::read_json(&store.swarm_path()).await.unwrap().unwrap();
        assert_eq!(loaded.tiers.get("agent-0"), Some(&Tier::Yielded));
        assert_eq!(loaded.tiers.get("agent-1"), Some(&Tier::High));
        let reloaded = Core::from_state(loaded.goal.clone(), loaded, store.clone());
        assert_eq!(reloaded.tier("agent-0").await, Tier::Yielded);
        assert_eq!(reloaded.tier("agent-1").await, Tier::High);
        // A run start clears YIELDED → NORMAL and persists it.
        reloaded.on_run_start("agent-0").await;
        let loaded2: SwarmState =
            crate::persistence::read_json(&store.swarm_path()).await.unwrap().unwrap();
        assert_eq!(loaded2.tiers.get("agent-0"), Some(&Tier::Normal));
    }

    #[test]
    fn names_for_defaults_and_skips_taken() {
        assert_eq!(names_for(3, &None, &[]), vec!["agent-0", "agent-1", "agent-2"]);
        assert_eq!(
            names_for(2, &Some(vec!["a".into(), "b".into()]), &[]),
            vec!["a", "b"]
        );
        assert_eq!(
            names_for(2, &None, &["agent-0".into()]),
            vec!["agent-1", "agent-2"]
        );
        assert_eq!(
            names_for(3, &Some(vec!["agent-1".into(), "x".into(), "x".into()]), &["agent-0".into()]),
            vec!["agent-1", "x", "agent-2"]
        );
        assert_eq!(names_for(3, &Some(vec!["only".into()]), &[]), vec!["only", "agent-0", "agent-1"]);
        assert_eq!(names_for(1, &Some(vec!["user".into()]), &[]), vec!["agent-0"]);
    }

    #[tokio::test]
    async fn adjust_roots_truncation_drops_subtrees() {
        let dir = std::env::temp_dir().join(format!(
            "swarm-core-adj-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ));
        let mut state = SwarmState {
            version: STATE_VERSION,
            goal: "g".into(),
            agents: vec![
                "agent-0".into(),
                "agent-1".into(),
                "agent-2".into(),
                "agent-2-1".into(), // child of dropped root
                "agent-2-1-1".into(), // grandchild
            ],
            agents_meta: {
                let mut m = HashMap::new();
                for n in ["agent-0", "agent-1", "agent-2"] {
                    m.insert(
                        n.into(),
                        AgentMeta {
                            parent: None,
                            depth: 0,
                            created: 1,
                            paused: false,
                        },
                    );
                }
                m.insert(
                    "agent-2-1".into(),
                    AgentMeta {
                        parent: Some("agent-2".into()),
                        depth: 1,
                        created: 2,
                        paused: false,
                    },
                );
                m.insert(
                    "agent-2-1-1".into(),
                    AgentMeta {
                        parent: Some("agent-2-1".into()),
                        depth: 2,
                        created: 3,
                        paused: false,
                    },
                );
                m
            },
            timers: vec![Timer {
                fire_at: 999_999,
                from: "agent-2".into(),
                to: "agent-0".into(),
                text: "dies with the root".into(),
            }],
            reminders: vec![
                RegularReminder {
                    name: "survivor".into(),
                    next_fire_at: 999_999,
                    interval_secs: 60,
                    from: "agent-0".into(),
                    text: "keep going".into(),
                },
                RegularReminder {
                    name: "dies".into(),
                    next_fire_at: 999_999,
                    interval_secs: 60,
                    from: "agent-2".into(),
                    text: "dies with the root".into(),
                },
            ],
            tiers: HashMap::new(),
        };
        adjust_roots(&mut state, 2, &None);
        assert_eq!(state.agents, vec!["agent-0".to_string(), "agent-1".to_string()]);
        assert_eq!(state.agents_meta.len(), 2);
        assert!(state.timers.is_empty());
        assert_eq!(state.reminders.len(), 1);
        assert_eq!(state.reminders[0].name, "survivor");

        // Expansion appends roots with meta.
        adjust_roots(&mut state, 3, &None);
        assert_eq!(
            state.agents,
            vec!["agent-0".to_string(), "agent-1".to_string(), "agent-2".to_string()]
        );
        assert!(state.agents_meta.contains_key("agent-2"));
        let _ = tokio::fs::remove_dir_all(dir).await;
    }
}
