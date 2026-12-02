# Plan: Rust Agent Swarm

A single Rust executable that runs N LLM agents in parallel on any OpenAI-compatible
endpoint. Each agent has exactly three tools, works forever (no stop condition),
auto-compacts its context, talks to other agents, and the whole swarm can be killed
and restarted with full state continuity.

---

## 1. Goals & non-goals

**Goals**
- One binary, `swarm`, spawns and supervises N agent tasks concurrently (tokio).
- Each agent: 3 tools only (`run_command`, `send_message`, `broadcast`), persistent
  agent loop, automatic compaction, crash-surviving state.
- Message passing between agents; state is always persisted in the (required)
  `--dir` folder and reloaded on restart.
- Every agent works toward a shared goal (`--goal`) that survives compaction
  and restarts.
- All configuration via CLI args (no env vars).

**Non-goals (for v1)**
- No streaming responses (plain request/response; easy to add later).
- No GUI/TUI; plain `tracing` logs to stderr.
- No per-agent different models (one endpoint/model for the swarm; config may
  allow per-agent overrides later).
- No web UI, no auth on the LLM endpoint beyond an API key.

## 2. High-level architecture

```
                        ┌────────────────────────────────────────────┐
                        │               swarm (single process)        │
                        │                                            │
  OpenAI-compat API ◄──┤  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
        (reqwest)      │  │ Agent 0  │  │ Agent 1  │  │ Agent N  │   │
                       │  │  task    │  │  task    │  │  task    │   │
                       │  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
                       │       │             │             │         │
                       │  ┌────┴─────────────┴─────────────┴─────┐  │
                       │  │          Message bus (mpsc)           │  │
                       │  │     + persistent inboxes (jsonl)      │  │
                       │  └──────────────────────────────────────┘  │
                       │                                            │
                       │  ┌──────────────────────────────────────┐  │
                       │  │  Persistence: atomic save/load (fs)  │  │
                       │  └──────────────────────────────────────┘  │
                       └────────────────────────────────────────────┘
```

- One `tokio` multi-thread runtime. Each agent is an independent async task; its
  loop is dominated by LLM awaits, so N agents run truly in parallel.
- A `Swarm` coordinator owns the agent registry, the message bus, the root dir,
  and the shutdown signal. Agents receive handles (Arcs) into it.
- Tool execution: `run_command` spawns a `bwrap`-wrapped child process via
  `tokio::process`, with a timeout and output cap.

### Root directory layout

`--dir <path>` is **required**; it holds working dirs *and* state:

```
<dir>/
  agents/<name>/             # personal home — writable, per-agent, sandbox home
  shared/                    # shared scratch area — writable, all agents
  logs/<name>.md             # per-agent append-only activity log (§8)
  user/                      # the human's channel (§7.1): file relay
    input.txt                # one line per message, cleared after relay
    output.md                # append-only record of user ↔ agent messages
  state/
    swarm.json               # roster: agent names, goal, schema version
    agents/<name>.json       # full conversation (incl. tool calls and
                             # reasoning_content), usage, id
    inboxes/<name>.jsonl     # undelivered messages (crash-safe queue)
```

## 3. Agent loop

Each agent task runs this forever:

```
loop {
  1. Drain my inbox. If anything arrived, append ONE user message to history
     containing all pending messages (see §5).
  2. Build request: [system_prompt, ...history] + tools schema.
  3. POST /chat/completions.
  4. On response:
     a. context-length error  → context-exceeded protocol (§6.3)
     b. tool_calls            → execute each tool (§4), append tool results,
                                save state, continue loop (back to 1)
     c. final assistant text  → stop condition:
        - root: compact (§6.2), then PAUSE — a timer-delivered check-in
          self-message arrives ~3 min later (§3.4)
        - sub-agent: bail report to parent + pause until woken (§16.1)
  5. Record usage (prompt_tokens) from the response for compaction decisions.
}
```

The loop never idles while there is work: every iteration ends in either a
tool round or (for roots) a compact + pause with a scheduled check-in. "No
stop condition" is guaranteed structurally: an idle root is always re-checked
after `IDLE_PAUSE_SECS` (180 s), and any incoming message wakes it instantly.
The LLM call itself paces the loop (no extra rate limiting needed in v1).

### 3.2 Fast shutdown (SIGINT)

Shutdown is *interruptive*, not polite. The signal sets a flag and wakes every
agent; in-flight LLM requests and tool executions are dropped immediately
(bwrap child processes die with their parent via `kill_on_drop` on the process
group), the agent breaks out of the loop and performs one final state save.
Worst case, the in-flight LLM response (a few thousand tokens) is lost —
accepted tradeoff. A 10 s supervisor backstop kills any task that does not
finish in time, so Ctrl-C always returns to a prompt within ~10 s.

### 3.3 Restart notice

On reload (`Swarm::start` with existing state), every agent whose persisted
state exists and that is **not paused** gets a `<swarm-restarted>` user
message appended to its history: the swarm was interrupted, and any task that
was running was likely killed mid-execution (half-done commands, half-written
files, possibly undelivered messages) — re-orient, recover, continue.

This is a plain history append done before the agent task is spawned — no bus
delivery — so it deliberately does **not** trigger the message-wake behavior:
the agent keeps its persisted tier (no HIGH, no yielded-clear). Paused agents
are skipped: they are deliberately parked, and their parent's wake message
provides the context when they resume.

### 3.4 Idle pause (root agents)

When a **root** agent ends a turn with plain text and no tool call, an
immediate re-prompt would just burn an inference slot on an agent that just
said it has nothing to do. Instead:

1. compact if the history is large enough (§6.2),
2. schedule a self-addressed timer message (`<idle-check>`) at
   `+IDLE_PAUSE_SECS` (180 s) — persisted like any timer, so it survives a
   restart and fires on the first tick after reload,
3. `mark_paused` the agent (persisted; tier drops to YIELDED so it never
   competes for slots) and wait.

The timer is made durable **before** the pause is, so a crash can never leave
a paused agent without a wake-up. When the check-in fires it travels the
normal message path: the agent wakes at HIGH priority and is asked whether
the reason it paused still holds — continue if not, stop again (→ new
3-minute cycle) if still blocked. Any real message (parent, peer, user,
reminder) wakes a paused agent instantly and makes the pending check-in
harmless. If scheduling the check-in ever fails, the agent falls back to the
old immediate re-prompt rather than risk pausing with no wake-up.

Sub-agents are unaffected: their plain-text turn remains the bail report
(§16.1).

### 3.1 Goal

`--goal` is stored in `state/swarm.json` and rendered into the **system
prompt** ("Your shared goal: …"). The system prompt is rebuilt from state on
every request, so the goal survives compaction and restarts by construction —
it is never part of the summarizable history. `--goal` is required on a fresh
start; on reload the **stored goal wins**.

## 4. Tools (exactly three)

### 4.1 `run_command`

```json
{"name": "run_command",
 "parameters": {"command": "shell command line", "timeout_secs": 120 (optional, max 600)}}
```

- Executed through the sandbox (§5): `/bin/sh -c <command>` with cwd = agent home.
- Captures stdout+stderr combined, **truncated to 6 KiB** (`--max-output-kb`,
  default 6) — the first line of defense against multi-MB tool outputs.
- The system prompt states this cap explicitly and instructs the agent to page
  and extract rather than dump: `head`/`tail`, `sed -n 'A,Bp'`, `grep`/`awk`
  filters, check `wc -l` before reading, re-run with narrower output if needed.
- Result string: exit code, truncated output, and a note when truncation or
  timeout happened.
- Never interactive (stdin = /dev/null, hard timeout kills the process group).

### 4.2 `send_message`

```json
{"name": "send_message", "parameters": {"to": "agent-name", "text": "message"}}
```

- `to` is an agent name **or** `"user"` — the human running the swarm
  (fire-and-forget: the agent cannot read their replies; they appear in
  `user/output.md`, §7.1).
- Unknown `to` → error result listing valid agent names (agents learn the roster
  from the system prompt; the error also points at `"user"`).
- Appends to the target's inbox (memory channel + persistent jsonl, §5).
- Result: "delivered to X" (or "queued, X may reply later" semantics — delivery
  is async; the target picks it up on its next loop iteration).

### 4.3 `broadcast`

```json
{"name": "broadcast", "parameters": {"text": "message"}}
```

- Same as `send_message` to all agents except the sender.

## 5. Sandbox (Linux, bubblewrap)

`bwrap` is present on this machine (NixOS). Per command:

```
bwrap \
  --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup --unshare-net \
  [--unshare-user --uid <uid> --gid <gid> \]  # added only if the first probe fails (non-root)
  --ro-bind / / \            # whole root read-only (robust on NixOS, no
                             # per-dir symlink juggling)
  --tmpfs /tmp \
  --dev /dev \
  --proc /proc \
  --tmpfs /home \            # writable carrier: bwrap must be able to create
                             # the mount points below (ro root rejects mkdir)
  --bind <root>/agents/<name> /home/agent \   # personal, RW
  --bind <root>/shared        /home/shared \  # shared, RW
  --die-with-parent \
  --chdir /home/agent \
  -- <shell> -c <command>
```

- `--unshare-net` by default → tool commands have **no network** (the agents'
  only network path is the LLM API, from the parent process). Config flag
  `--sandbox-net` to allow it (Q2).
- The startup probe first tries without an explicit user namespace; if that
  fails and we are non-root it retries with `--unshare-user --uid --gid`
  (ids as separate argv elements). The probe runs the same argv shape as real
  commands (scratch bind + shell `true` builtin) so it catches mount-point
  and shell problems, not just namespace ones.
- `/home/shared` (not `/shared`): mount points must be creatable, and only a
  tmpfs-mounted existing dir (here `/home`) is writable under the ro root.
  Side benefit: the host's other home dirs are hidden.
- `--die-with-parent` + our own timeout as belt-and-suspenders.
- If `bwrap` is missing or fails to start: the run aborts at startup with a clear
  error, unless `--unsafe-no-sandbox` (dev only: plain `sh -c` with cwd =
  agent home, loud warning in logs and in every tool result).

## 6. Context management

### 6.1 Token accounting

- Use `usage.prompt_tokens` from each response as the ground-truth context size
  (free, exact). Fallback estimator for offline decisions: `chars/4`.
- Config: `context_window` (default 100000 — sized for qwen3.8-27B on
  llama.cpp) and `compact_threshold` (default 0.75 of the window).
- `context_window` is **per agent** (one agent's conversation budget), not a
  sum across agents. With llama.cpp, `--ctx-size` is the per-slot size (total
  KV = `--ctx-size * --parallel`), so pass the per-slot value, e.g.
  `--ctx-size 50000 --parallel 4` → `--context-window 50000`.

### 6.2 Auto-compaction

Triggered when `prompt_tokens > threshold`, or unconditionally when the agent
stops (§3.4c, per spec). Procedure:

1. New LLM call (fresh, minimal request): system = "summarize this agent
   conversation for context continuity" + the old history + instructions to
   produce a structured summary (goal, done, in-progress, key facts/decisions,
   open questions, pending messages, next steps).
2. New history = `[system_prompt, user("Summary of conversation so far: …"),
   …last K messages]`, K = 10, cut on a tool-call boundary (never split an
   assistant `tool_calls` message from its `tool` results). The system prompt
   (goal included) is re-used verbatim — never summarized away.
3. If the summary call itself hits a context-length error → pruning (§6.3)
   applied to the *summary input*, then retry.

### 6.3 Context-exceeded protocol (hard error path)

When the API rejects a request for exceeding context length:

1. **Try compaction** (§6.2) and retry.
2. If compaction fails the same way (history too big to even summarize) →
   **iterative pruning**, retrying after each step until the request fits:
   - Strip `reasoning`/thinking content from assistant messages (kept in our
     state, dropped only from the outgoing request).
   - Replace the **largest** `tool` result with a placeholder
     (`[trimmed: ~N chars removed — re-run the command if you need this data]`),
     largest first — the typical culprit is the latest command that dumped
     megabytes. Re-estimate (chars/4), retry.
   - Repeat pruning steps until success. Message *structure* is never broken:
     `assistant tool_calls` ↔ `tool` result pairs are always kept in sync
     (only content is replaced), and the system prompt + most recent messages
     are never pruned.
3. Pruning is also applied opportunistically after any compaction, so the
   request is small again.

Note: §4.1's 6 KiB output cap means new tool results can't be multi-MB;
pruning mainly rescues restored/legacy state and provider-echoed content.

### 6.4 Truncated / malformed tool calls (self-healing)

A generation cut off by the **output** token limit (`finish_reason: "length"`)
leaves a tool call whose argument string is not valid JSON. If that
assistant message is stored, servers like llama.cpp then reject **every**
subsequent request that carries the history with HTTP 500 ("Failed to parse
tool call arguments as JSON") — the agent deadlocks in a retry loop that
retries forever, because 500 looks transient.

Three layers keep this from happening or make it recover:

1. **On response** (`handle_response`): every tool call's arguments are
   validated before anything is stored. Invalid arguments are replaced with
   `{}` in the stored assistant message (history stays API-valid), the call
   is **not executed**, and the tool result says why — "cut off by the token
   limit … command was NOT executed. Break the work into smaller steps" when
   `finish_reason == "length"`, "invalid JSON … resend with valid JSON"
   otherwise. The raw (truncated) arguments are written to the per-agent
   markdown log so nothing is lost on the record.
2. **On server 500** (already-poisoned history, e.g. state saved by an older
   build): llama.cpp's exact error body is classified as
   `LlmError::MalformedToolArgs` (a dedicated marker string, not generic
   transient). The agent sanitizes all invalid arguments in its stored state
   once (warn + save + log), then retries; a second occurrence is treated as
   a normal error and the run loop backs off. No infinite retry.
3. **On load** (`Swarm::start`): after loading persisted state, any
   remaining invalid arguments are sanitized before the agents start — a
   poisoned state directory self-heals on restart.

Related: the 400 llama.cpp returns for context overflow carries an
**integer** `code`, which async-openai surfaces as a JSON-deserialize error
with the raw body. The classifier inspects the body: context keywords →
`ContextExceeded` (so the §6.3 protocol fires), the malformed-tool-args
marker → `MalformedToolArgs`, anything else stays transient.

Covered by `truncated_tool_call_recovers` (mock server replays llama.cpp's
exact 500 body) and the `classify_api_*` unit tests.

## 7. Message passing

- **In-memory**: one `tokio::sync::mpsc` channel per agent, owned by the bus.
- **Durable**: `state/inboxes/<name>.jsonl`. `send_message`/`broadcast`
  append a JSON line to the target's file (append with O_APPEND is atomic for
  these small writes) *and* push on the channel. When an agent injects a batch
  into its history, it atomically rewrites its inbox file without the
  delivered lines, so a crash between send and delivery loses nothing.
- **Injection choice: user message** (my pick over a fake tool call). On each
  loop iteration, all pending messages are batched into one user turn:

  ```
  <swarm-message from="agent-1" kind="personal">…</swarm-message>
  <swarm-message from="agent-2" kind="broadcast">…</swarm-message>
  ```

  Why: valid on every OpenAI-compatible endpoint; no need to fabricate a
  matching `assistant tool_calls` + `tool` pair (provider-rejection risk, extra
  state to persist, ordering hazards); trivially batchable; the tags are
  explained in the system prompt. A fake injected tool call is possible later
  as a config option, but user messages are strictly more portable for v1.
- The system prompt tells each agent: its name, the roster, its home dir
  (`/home/agent`), `/home/shared`, that messages arrive as `<swarm-message>` user
  turns, and that it should keep working.

### 7.1 User channel (human ↔ swarm)

The human user is not an agent: no tools, no workspace, the **reserved name**
`user` (never generated, rejected via `--names`; a hand-edited state containing
an agent named `user` makes the swarm refuse to start). A file relay
(`src/user.rs`) polls every 500 ms:

- `user/input.txt` — the user writes one line per message
  (`echo "hello" > <dir>/user/input.txt`). Each non-empty line is **broadcast to
  all agents** (relayed into their inboxes like a `broadcast` tool call) and
  recorded in `output.md`; the file is then cleared (a write landing between
  read and clear is lost — the user can re-send).
- `user/output.md` — append-only record with `## <utc> · user` and
  `## <utc> · <agent>` sections: every user line and every agent→user reply.
  O_APPEND, no fsync (log semantics).
- Agents reply to the human with `send_message` to `user`; those messages land
  in the durable `state/inboxes/user.jsonl` (zero bus changes) and the relay
  appends them to `output.md`. Agents cannot read `output.md` — replies to the
  human are fire-and-forget from the agent's point of view.
- Agent `broadcast` does **not** reach the user (only a direct
  `send_message` to `user` does), so the user's box is not flooded with
  agent chatter.

## 8. Persistence & crash survival

`--dir` is required, so persistence is always on.

- **Atomic write protocol** (all state files): write to `<file>.tmp.<pid>` in
  the *same directory* → `fsync` → `rename()` over target. `rename` within one
  filesystem is atomic on POSIX, so a crash mid-save leaves either the old or
  the new file, never a torn one.
- **Save points**: after every LLM response, after every tool execution, after
  every message send, and once on shutdown (interruptive, §3.2).
- **Shutdown**: SIGINT/SIGTERM → abort in-flight LLM requests and tool
  executions immediately, one final state save per agent, exit 0. A 10 s
  backstop guarantees exit; at most the in-flight response is lost.
- **Per-agent activity log**: `<dir>/logs/<name>.md` — append-only markdown of
  what each agent does: run start/stop, incoming messages (personal/broadcast,
  quoted), LLM responses (content + collapsed reasoning), tool calls with
  arguments, tool results (truncated), compactions. Written with O_APPEND,
  no fsync (tail loss on crash is acceptable); lives outside the sandbox home
  so agents cannot tamper with it; *not* part of the atomic state protocol and
  never reloaded.
- **Reload**: on start, if `<dir>/state` exists: load roster + goal + each
  agent's conversation + undelivered inbox lines; resume every agent. The
  stored goal wins over `--goal`. If `--agents N`
  is larger than the roster, new agents are added (fresh conversation, same
  rules). If smaller, extra agents are dropped (state kept on disk, inert).
- Schema version field in `swarm.json`; unknown future version → refuse with a
  clear error rather than guessing.

## 9. LLM client

- **Crate: `async-openai`** (64bit/async-openai — the de-facto standard Rust
  OpenAI client; supports OpenAI-compatible providers via `OpenAIConfig`
  `with_api_base`/`with_api_key`). Chat completions are called through its
  **bring-your-own-type (BYOT)** entry point with raw `serde_json` bodies:
  the swarm needs surgical control over the message array (inject/strip
  `reasoning_content`, replace tool-result content with pruning placeholders)
  that the strongly-typed message enums don't expose. HTTP transport, config,
  and error surfacing (`OpenAIError` with status + parsed body) come from the
  crate.
- Non-streaming `{base_url}/chat/completions`. Message shapes:
  `system`/`user`/`assistant`/`tool`, `tool_calls`, `tools` schema, `usage`.
- `reasoning_content` (confirmed present from the qwen3.8-27B server) is
  captured on every assistant message and **always echoed back** on
  subsequent requests — llama.cpp is stateless and needs it for tool-call
  continuity. It is stripped only by the pruning step of the context-exceeded
  protocol (§6.3), which is exactly where its removal buys the most tokens.
  Unknown extra fields pass through harmlessly.
- Retries: exponential backoff on 429/5xx and transient network errors
  (respecting `Retry-After` when present). Context-length errors are not
  retried — they route to §6.3.
- **No env vars.** All configuration is CLI (§10). The client is always
  constructed with explicit base URL + API key so `async-openai`'s `OPENAI_*`
  env fallbacks can never leak in.
- `--base-url` and `--api-key` are **required, no defaults** (the user runs a
  reverse proxy in front of llama.cpp). `--model` defaults to `qwen3.8-27B`;
  `--context-window` defaults to 100000.

## 10. CLI

```
swarm --agents <N>              # required
      --dir <path>              # required: working dirs + state
      --base-url <u>            # required (no default)
      --api-key <k>             # required (no default)
      --goal <text>             # required on fresh start; stored goal wins on
                                # reload (validated after the state check)
      [--names <a,b,c>]         # optional (default agent-0 … agent-N-1)
      [--model <m>]             # default qwen3.8-27B
      [--context-window <tok>]  # default 100000
      [--compact-threshold <f>] # default 0.75
      [--max-output-kb <n>]     # tool output cap, default 6
      [--sandbox-net]           # allow network inside sandbox (default: blocked)
      [--unsafe-no-sandbox]     # dev only

Parsed with `clap` (derive). No environment variables are read.
```

## 11. Project layout

```
swarm/
  Cargo.toml
  PLAN.md
  src/
    main.rs          # CLI parsing, runtime, signal handling, wiring
    config.rs        # Config struct, defaults, CLI/env merge
    swarm.rs         # Swarm coordinator: roster, bus, shutdown
    agent/
      mod.rs         # agent loop
      state.rs       # AgentState: history, usage, id; (de)serialize
      prompt.rs      # system prompt construction
      compaction.rs  # summarize + prune logic, token estimation
      tools.rs       # tool execution: sandbox cmd, send, broadcast
    llm/
      client.rs      # async-openai wrapper: BYOT chat calls, retries,
                     # context-error classification
      types.rs       # tool schemas + message JSON helpers (raw serde_json)
    sandbox.rs       # bwrap argv builder + fallback
    messages.rs      # bus: channels + durable inboxes
    persistence.rs   # atomic save/load, state dir layout
  tests/
    mock_server.rs   # integration test with a canned OpenAI endpoint
```

## 12. Dependencies

`tokio` (rt-multi-thread, macros, process, sync, signal, time),
`async-openai` (OpenAI-compatible client, used in BYOT mode), `serde`/
`serde_json`, `clap` (derive) for CLI parsing, `anyhow`, `thiserror`,
`tracing` + `tracing-subscriber`. No tiktoken — the chars/4 heuristic is
sufficient because the real signals are API `usage` + actual error responses.

## 13. Testing & validation

- **Lint**: `cargo clippy --all-targets` must pass clean; run it in the dev
  loop after every meaningful change.
- **Unit tests**: atomic save/load round-trip (incl. torn-write simulation);
  pruning logic (largest-tool-result replacement, pair integrity, never-drop
  system/recent); message batching format; compaction cut on tool boundaries;
  token estimation; bwrap argv construction.
- **Integration test**: small in-process mock OpenAI server (axum) returning
  canned responses (tool call → stop → context-error → recover). Two agents.
  Assert: message exchange both directions, compaction triggered, state file
  valid JSON, restart reloads identical history.
- **Shutdown test**: `shutdown_is_fast_while_requests_in_flight` — mock server
  with a 120 s response delay; `shutdown()` while requests are in flight;
  assert shutdown completes in under 10 s and state + activity logs are
  persisted.
- **Manual validation**: run 3 agents against a real endpoint; `kill -9` mid-run;
  restart with the same `--root`; verify conversations/inboxes resume.

## 14. Resolved questions

- **Goal**: `--goal` → stored in state, rendered into the system prompt, so
  it survives compaction and restarts (§3.1).
- **Directory**: `--dir` is required; persistence is always on.
- **Endpoint**: `--base-url` + `--api-key` required, no defaults (reverse
  proxy in front of llama.cpp).
- **reasoning_content**: returned by the server; must be passed back across
  tool calls (stateless llama.cpp) — §9.

## 15. Execution protocol

- **Open questions during execution** go into `QUESTION.md` (project root):
  each entry gets a number, context, and the options being weighed. After
  writing one, keep working on anything that does **not** depend on the
  answer, until no further progress is possible.
- When fully blocked: either (a) extrapolate a good answer, implement it, and
  mark the entry with the assumption stated explicitly — or (b) if
  extrapolation is too risky, stop and wait.
- The user may answer entries in `QUESTION.md` while the build is running:
  re-read the file whenever a decision point is reached or before resuming a
  blocked thread; if an entry is answered, adjust plan/code accordingly and
  mark it answered.

## 16. Sub-agents, scheduler, priority, timers (agreed 2026-11-26)

### 16.1 Sub-agents

- New tool `create_subagent(prompt, dedicated_workspace: bool)` (default
  `true`). Usable by any agent, including sub-agents. Returns the child's
  name immediately; the child starts in parallel at once.
- **Naming**: per-parent counter derived from the live hierarchy (max
  trailing numeric segment among a parent's existing children + 1):
  `agent-0-1`, `agent-0-1-1`. No persisted counter; re-derived from the
  registry on reload.
- **Workspaces**: `dedicated_workspace = true` → child gets its own personal
  sandbox home `<dir>/agents/<child>/`; `false` → child's sandbox personal
  mount is the parent's home. `shared/` is always the global shared dir.
- **Hierarchy rules**:
  - only the immediate parent can send a message to a sub-agent;
  - a sub-agent's `send_message` may target only its immediate parent or its
    own children (never `user`, never other roots, never grandchildren);
  - a sub-agent has **no `broadcast` tool**; root `broadcast`s and
    `user/input.txt` reach **root agents only**.
- **Bail**: a sub-agent turn ending in plain text (no tool call) is a *bail*:
  the text is auto-sent to the parent (arriving at HIGH priority), the
  sub-agent pauses until its parent sends it a message, which wakes it (HIGH
  priority) and resumes its loop. The system prompt tells the sub-agent this
  is how it reports "done for now". The parent may relaunch a sub-agent at
  any time; the bailed text is its report. Bail state is not persisted as a
  special marker — the `paused` flag in `swarm.json` is persisted and stays
  paused across restart; the bail text is delivered like any message (inbox
  durable).
- A sub-agent inherits its parent's `context_window` (the user-set value,
  not a derived one). It has its own state file, inbox, and
  `logs/<name>.md`.

### 16.2 Scheduler (`--max-parallel-inference`)

- Optional flag, no default (unlimited). Value `0` is rejected. Can be `1`.
- Every LLM request — normal turns **and** compaction calls — acquires a
  slot before starting. No preemption: a slot is held for the whole request.
- **Slot scope (amended 2026-11-29):** an agent holds its slot across the
  entire iteration — LLM turn, tool execution, and compaction — and releases
  it only when it goes back to waiting (inbox drain, paused wait, backoff
  sleep). Rationale: llama.cpp caches prompts per server slot; releasing the
  slot mid-iteration lets another agent's request take that slot and evict
  the agent's cached prompt, forcing a full re-prefill on the next turn.
  Compaction never runs slot-free (it reuses the caller's slot).
- Wait-queue ordering: **(tier, depth, creation order)** — stable within the
  same tier+depth (no needless switching, keeps the inference server's prompt
  cache warm). Depth: roots = 0, child = parent's depth + 1. Creation order
  is the registry insertion order (stable across restart because the
  registry is rebuilt from the persisted roster+meta in a deterministic
  order).
- **Amendment (2026-11-29): keys are live, not frozen.** Within each tier
  the sort favors root-ier agents (lower depth first). A waiter's key used
  to be fixed when it joined the queue, so an agent that was already
  waiting kept its stale position after a message/timer wake (a YIELDED
  agent waited behind every NORMAL agent despite being HIGH). Tier changes
  (`on_message_received`, `do_yield`, `on_run_start`) now re-sort the
  agent's queue entry in place (`Scheduler::update_key`), so a woken agent
  actually jumps the queue — and within the woken (HIGH) set, root-ier
  agents still go first.

### 16.3 Priority tiers (`yield` tool)

- Tiers: `HIGH (0) > NORMAL (1) > YIELDED (2)`.
- `yield` takes no arguments. State machine:
  - message received → clears YIELDED, sets **HIGH**;
  - `yield` while HIGH → NORMAL (clears HIGH, does **not** set YIELDED);
  - `yield` while NORMAL → YIELDED;
  - `yield` while YIELDED → no-op.
- Tiers are **not** persisted (every agent starts NORMAL after a restart).
- When a YIELDED agent starts running (acquires an inference slot for a turn
  or compaction), its tier resets to NORMAL. Exception: if it was woken by a
  message it is already HIGH and stays HIGH (the message rule wins).
- The system prompt contains a standing reminder: high priority is a
  temporary loan — call `yield` as soon as the immediate need is solved
  (message answered, requested task done); when idle with nothing pending,
  yield so busier agents get slots; a message will wake you at high priority
  again.

### 16.4 Scheduled messages (`schedule_message`)

- `schedule_message(to, text, delay_secs)`. `to` may be **self**
  (self-reminders) or any valid `send_message` target for the caller.
- On fire, the message is delivered exactly like a normal message (clears
  YIELDED, sets HIGH at the recipient). Pending timers are persisted with
  their absolute fire time in `swarm.json`; on reload, timers that came due
  during downtime fire immediately.

### 16.5 Resulting tool sets

- root: `run_command`, `send_message`, `broadcast`, `create_subagent`,
  `yield`, `schedule_message`, `add_regular_reminder`,
  `delete_regular_reminder`, `list_regular_reminder` (nine tools).
- sub-agent: the same **minus `broadcast`** (eight tools).

### 16.6 Persistence changes (no version bump)

- `swarm.json` gains `agents_meta: {name: {parent, depth, created, paused}}`,
  `timers: [{fire_at, from, to, text}]`, `reminders: [{name, next_fire_at,
  interval_secs, from, text}]` and `tiers`, all `#[serde(default)]`. Old
  state files load as all-roots, no timers — existing `.testswarm*` dirs keep
  working.

### 16.8 Recurring reminders (added 2026-11-29)

- `add_regular_reminder(name, text, interval_secs)`: delivers `text` to
  **self** every `interval_secs` (minimum 10 s — each fire wakes the owner
  at HIGH priority), forever until deleted. Re-adding an existing name
  **replaces** it (idempotent update). First fire one interval after
  creation.
- `delete_regular_reminder(name)`: delete by name; errors on unknown name
  (names are per-sender, so agents cannot touch each other's reminders).
- `list_regular_reminder()`: name, interval, next fire, text.
- Persisted in `swarm.json` with **absolute** `next_fire_at` (epoch
  seconds), so reminders survive restarts; past-due reminders fire on the
  first tick after reload.
- Catch-up: after downtime a reminder fires **once**, then `next_fire_at`
  advances by `interval` until strictly in the future (one message, not a
  burst of missed fires).
- Delivery reuses the timer path in `timer_tick` (`fire_due_reminders`
  returns one-shot `Timer`s): same bus delivery + `on_message_received`
  wake semantics as `schedule_message`.
- Truncating the root roster (`--agents` shrink) drops reminders owned by
  dropped agents, alongside their timers and subtrees.

### 16.7 Implementation order

1. `config.rs`: `--max-parallel-inference Option<usize>`.
2. `persistence.rs`: serde-default `agents_meta` + `timers`.
3. `src/scheduler.rs`: slots + wait queue (tier/depth/created ordering).
4. `src/core.rs`: hierarchy registry, `can_send`, name allocation, paused
   flags, timer tick task, save-on-mutation.
5. `agent/tools.rs` + `llm/types.rs`: new tools, role-aware schema.
6. `agent/mod.rs`: slot acquisition (turn + compaction), HIGH on inbox
   delivery, sub-agent bail + wake loop.
7. `agent/prompt.rs`: role-aware sections + priority etiquette; fix the
   garbled duplicate `Command output cap:` fragment (L57-58).
8. `swarm.rs` + `user.rs`: dynamic sub-agent spawn, timer task, reload of
   meta/timers, user relay restricted to roots.
9. Tests: scheduler ordering/stability, name allocation, `can_send`, yield
   state machine, timers, plus an integration test (spawn → bail → parent
   receives → parent wakes it).
