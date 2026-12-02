//! Command sandboxing with bubblewrap (bwrap), Linux.
//!
//! Each command runs as:
//!
//! ```text
//! bwrap [namespace flags] --ro-bind / / --tmpfs /tmp --dev /dev --proc /proc
//!   --tmpfs /home
//!   --bind <dir>/agents/<name> /home/agent
//!   --bind <dir>/shared /home/shared
//!   --die-with-parent --chdir /home/agent -- <shell> -c <command>
//!
//! The whole root is read-only; only `/home/agent` and `/home/shared` are
//! writable. The `--tmpfs /home` carrier is required: the mount points
//! don't exist on the host root, and bwrap must be able to create them.
//! (It also hides the host's other home directories.) Network is unshared
//! (blocked) unless `--sandbox-net`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio::io::AsyncReadExt;

/// Resolved sandbox settings (shared across agents).
#[derive(Debug, Clone)]
pub struct SandboxTemplate {
    pub enabled: bool,
    pub bwrap: PathBuf,
    /// Resolved POSIX shell (absolute path; /bin may be missing entries on
    /// e.g. NixOS, where there is no /bin/true).
    pub shell: PathBuf,
    /// Explicit user namespace (`--unshare-user --uid --gid`), needed for
    /// non-root on kernels where unprivileged user-ns isn't implicit.
    pub user_ns: bool,
    pub allow_net: bool,
}

/// Per-agent sandbox (template + this agent's host paths).
#[derive(Debug, Clone)]
pub struct Sandbox {
    pub tpl: SandboxTemplate,
    /// Host path `<dir>/agents/<name>`; mounted at `/home/agent`.
    pub agent_home: PathBuf,
    /// Host path `<dir>/shared`; mounted at `/home/shared`.
    pub shared: PathBuf,
}

impl Sandbox {
    /// Full argv for running `command`.
    pub fn build_argv(&self, command: &str) -> (PathBuf, Vec<String>) {
        if !self.tpl.enabled {
            return (self.tpl.shell.clone(), vec!["-c".into(), command.into()]);
        }
        let mut args = namespace_args(self.tpl.allow_net, self.tpl.user_ns);
        args.extend([
            "--ro-bind".into(),
            "/".into(),
            "/".into(),
            "--tmpfs".into(),
            "/tmp".into(),
            "--dev".into(),
            "/dev".into(),
            "--proc".into(),
            "/proc".into(),
            // Writable carrier so bwrap can create the mount points below
            // (the read-only root otherwise rejects the mkdir).
            "--tmpfs".into(),
            "/home".into(),
        ]);
        args.extend([
            "--bind".into(),
            self.agent_home.to_string_lossy().into_owned(),
            "/home/agent".into(),
        ]);
        args.extend([
            "--bind".into(),
            self.shared.to_string_lossy().into_owned(),
            "/home/shared".into(),
        ]);
        args.extend([
            "--die-with-parent".into(),
            "--chdir".into(),
            "/home/agent".into(),
            "--".into(),
            self.tpl.shell.to_string_lossy().into_owned(),
            "-c".into(),
            command.into(),
        ]);
        (self.tpl.bwrap.clone(), args)
    }
}

/// Namespace flags, in the order bwrap expects (unshares before binds).
fn namespace_args(allow_net: bool, user_ns: bool) -> Vec<String> {
    let mut a = Vec::new();
    if user_ns {
        a.push("--unshare-user".into());
        // bwrap takes the id as a separate argv element (not "--uid 1000").
        a.push("--uid".into());
        a.push(unsafe { libc::getuid().to_string() });
        a.push("--gid".into());
        a.push(unsafe { libc::getgid().to_string() });
    }
    a.extend(["--unshare-pid".into(), "--unshare-ipc".into(), "--unshare-uts".into()]);
    if !allow_net {
        a.push("--unshare-net".into());
    }
    a.push("--unshare-cgroup".into());
    a
}

/// Locate a POSIX shell. NixOS may have no /bin/true (and /bin can be
/// sparse), so resolve an absolute path from well-known locations; the
/// probe and real commands both run through this shell.
pub fn find_shell() -> PathBuf {
    const CANDIDATES: &[&str] = &[
        "/bin/sh",
        "/run/current-system/sw/bin/sh",
        "/usr/bin/bash",
        "/run/current-system/sw/bin/bash",
    ];
    for c in CANDIDATES {
        let p = PathBuf::from(c);
        if p.is_file() {
            return p;
        }
    }
    // Last resort: rely on PATH lookup at spawn time.
    PathBuf::from("sh")
}

/// Locate the bwrap binary (NixOS keeps it in /run/current-system/sw/bin).
pub fn find_bwrap() -> PathBuf {
    const CANDIDATES: &[&str] = &[
        "/run/current-system/sw/bin/bwrap",
        "/usr/bin/bwrap",
        "/usr/local/bin/bwrap",
        "/bin/bwrap",
    ];
    for c in CANDIDATES {
        let p = PathBuf::from(c);
        if p.is_file() {
            return p;
        }
    }
    // Last resort: rely on PATH lookup at spawn time.
    PathBuf::from("bwrap")
}

fn probe_argv(
    bwrap: &Path,
    shell: &Path,
    bind_src: &Path,
    allow_net: bool,
    user_ns: bool,
) -> (PathBuf, Vec<String>) {
    let mut args = namespace_args(allow_net, user_ns);
    args.extend([
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--tmpfs".into(),
        "/tmp".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/home".into(),
    ]);
    // Bind a scratch dir to exercise mount-point creation under the
    // read-only root (the exact failure mode of a missing /home tmpfs).
    args.extend([
        "--bind".into(),
        bind_src.to_string_lossy().into_owned(),
        "/home/agent".into(),
    ]);
    // Probe with the real shell + `true` builtin so the probe exercises
    // exactly what the agents will run (/bin/true does not exist everywhere).
    args.extend([
        "--".into(),
        shell.to_string_lossy().into_owned(),
        "-c".into(),
        "true".into(),
    ]);
    (bwrap.to_path_buf(), args)
}

/// Run the sandbox plan against the shell's `true` builtin to verify it
/// works (same argv shape as real commands, with a scratch bind source).
///
/// First tries without an explicit user namespace; if that fails and we are
/// non-root, retries with `--unshare-user --uid --gid`.
pub async fn probe(enabled: bool, allow_net: bool) -> Result<SandboxTemplate, String> {
    if !enabled {
        tracing::warn!(
            "SANDBOX DISABLED (--unsafe-no-sandbox): commands run as the current user with FULL filesystem access"
        );
        return Ok(SandboxTemplate {
            enabled: false,
            bwrap: PathBuf::new(),
            shell: find_shell(),
            user_ns: false,
            allow_net,
        });
    }
    let bwrap = find_bwrap();
    let shell = find_shell();
    let bind_src = std::env::temp_dir().join(format!("swarm-sandbox-probe-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&bind_src) {
        return Err(format!("cannot create probe scratch dir {}: {e}", bind_src.display()));
    }
    let mut last_error = String::new();
    for attempt in 0..2u32 {
        let user_ns = attempt == 1;
        if user_ns && unsafe { libc::getuid() } == 0 {
            break; // root doesn't need an explicit user ns; don't retry
        }
        let (prog, args) = probe_argv(&bwrap, &shell, &bind_src, allow_net, user_ns);
        match run_probe(&prog, &args).await {
            Ok(()) => {
                let _ = std::fs::remove_dir_all(&bind_src);
                tracing::info!(bwrap = %bwrap.display(), user_ns, "sandbox probe OK");
                return Ok(SandboxTemplate {
                    enabled: true,
                    bwrap,
                    shell,
                    user_ns,
                    allow_net,
                });
            }
            Err(e) => {
                tracing::warn!(attempt, user_ns, error = %e, "sandbox probe failed");
                last_error = e;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&bind_src);
    Err(format!(
        "bwrap sandbox probe failed (bwrap at {}): {last_error}. \
         Check bubblewrap and user-namespace permissions (sysctl kernel.unprivileged_userns_clone, \
         security modules), or pass --unsafe-no-sandbox to run without a sandbox (dev only).",
        bwrap.display()
    ))
}

async fn run_probe(prog: &Path, args: &[String]) -> Result<(), String> {
    let outcome = tokio::time::timeout(Duration::from_secs(10), async {
        let mut cmd = tokio::process::Command::new(prog);
        cmd.args(args);
        cmd.stdin(std::process::Stdio::null());
        cmd.output().await
    })
    .await;
    match outcome {
        Ok(Ok(o)) => {
            if o.status.success() {
                Ok(())
            } else {
                Err(format!(
                    "exit {:?}: {}",
                    o.status.code(),
                    String::from_utf8_lossy(&o.stderr).trim()
                ))
            }
        }
        Ok(Err(e)) => Err(format!("failed to spawn bwrap: {e}")),
        Err(_) => Err("probe timed out after 10s".into()),
    }
}

/// Result of running a command in the sandbox.
#[derive(Debug, Clone)]
pub struct CmdResult {
    pub exit_code: Option<i32>,
    pub output: String,
    pub truncated: bool,
    pub timed_out: bool,
    pub spawn_error: Option<String>,
}

impl CmdResult {
    /// Render as the string returned to the LLM as the tool result.
    pub fn to_tool_result(&self, timeout_secs: u64) -> String {
        if let Some(e) = &self.spawn_error {
            return format!("error: command failed to start: {e}");
        }
        let mut s = String::new();
        if self.timed_out {
            s.push_str(&format!("[timed out after {timeout_secs}s — process killed]\n"));
        }
        if let Some(code) = self.exit_code {
            s.push_str(&format!("exit code: {code}\n"));
        }
        if self.output.is_empty() && !self.timed_out {
            s.push_str("(no output)");
        } else {
            s.push_str(&self.output);
        }
        if self.truncated {
            s.push_str(
                "\n[output truncated: only the first part was kept — re-run with narrower output \
                 (head/tail/sed -n 'A,Bp'/grep/awk)]",
            );
        }
        s
    }
}

/// Cap-limited output buffer: keeps the first `cap` bytes, discards the rest
/// (while still draining the pipes so the child can never block).
struct OutputBuf {
    buf: Vec<u8>,
    cap: usize,
    truncated: bool,
}

impl OutputBuf {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::new(),
            cap,
            truncated: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.buf.len() >= self.cap {
            self.truncated = true;
            return;
        }
        let room = self.cap - self.buf.len();
        if chunk.len() > room {
            self.buf.extend_from_slice(&chunk[..room]);
            self.truncated = true;
        } else {
            self.buf.extend_from_slice(chunk);
        }
    }
}

/// Run `command` through the sandbox with a hard timeout and output cap.
pub async fn run_in_sandbox(
    sandbox: &Sandbox,
    command: &str,
    timeout: Duration,
    max_output: usize,
) -> CmdResult {
    let (program, args) = sandbox.build_argv(command);
    let mut cmd = tokio::process::Command::new(&program);
    cmd.args(&args);
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    // Own process group so a timeout can kill the whole tree.
    cmd.process_group(0);
    // Minimal explicit environment: never inherit the swarm's env (it holds
    // the API key).
    cmd.env_clear();
    cmd.env("TMPDIR", "/tmp");
    if sandbox.tpl.enabled {
        cmd.env("HOME", "/home/agent");
    } else {
        cmd.env("HOME", sandbox.agent_home.to_string_lossy().as_ref());
        cmd.current_dir(&sandbox.agent_home);
    }
    let path = std::env::var("PATH")
        .unwrap_or_else(|_| "/run/current-system/sw/bin:/usr/local/bin:/usr/bin:/bin".into());
    cmd.env("PATH", path);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return CmdResult {
                exit_code: None,
                output: String::new(),
                truncated: false,
                timed_out: false,
                spawn_error: Some(format!("{e} (argv[0] = {})", program.display())),
            };
        }
    };

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let mut ob = OutputBuf::new(max_output);
    let mut bo = [0u8; 8192];
    let mut be = [0u8; 8192];
    let mut out_done = false;
    let mut err_done = false;

    let (status, timed_out) = match tokio::time::timeout(timeout, async {
        while !out_done || !err_done {
            tokio::select! {
                res = async {
                    if out_done {
                        std::future::pending::<std::io::Result<usize>>().await
                    } else {
                        stdout.as_mut().expect("stdout taken").read(&mut bo).await
                    }
                } => {
                    match res {
                        Ok(0) => out_done = true,
                        Ok(n) => ob.push(&bo[..n]),
                        Err(e) => {
                            tracing::warn!("stdout read error: {e}");
                            out_done = true;
                        }
                    }
                }
                res = async {
                    if err_done {
                        std::future::pending::<std::io::Result<usize>>().await
                    } else {
                        stderr.as_mut().expect("stderr taken").read(&mut be).await
                    }
                } => {
                    match res {
                        Ok(0) => err_done = true,
                        Ok(n) => ob.push(&be[..n]),
                        Err(e) => {
                            tracing::warn!("stderr read error: {e}");
                            err_done = true;
                        }
                    }
                }
            }
        }
        child.wait().await
    })
    .await
    {
        Ok(status) => (status, false),
        Err(_) => {
            // Timeout: kill the whole process group, then reap.
            if let Some(pid) = child.id() {
                let _ = unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
            }
            (child.wait().await, true)
        }
    };

    let output = String::from_utf8_lossy(&ob.buf).into_owned();
    CmdResult {
        exit_code: status.ok().and_then(|s| s.code()),
        output,
        truncated: ob.truncated,
        timed_out,
        spawn_error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_sandbox(enabled: bool, allow_net: bool, user_ns: bool) -> Sandbox {
        Sandbox {
            tpl: SandboxTemplate {
                enabled,
                bwrap: PathBuf::from("/usr/bin/bwrap"),
                shell: PathBuf::from("/bin/sh"),
                user_ns,
                allow_net,
            },
            agent_home: PathBuf::from("/root/agents/agent-0"),
            shared: PathBuf::from("/root/shared"),
        }
    }

    #[test]
    fn argv_sandboxed_shape() {
        let s = fake_sandbox(true, false, false);
        let (prog, args) = s.build_argv("echo hi");
        assert_eq!(prog, PathBuf::from("/usr/bin/bwrap"));
        let joined = args.join(" ");
        assert!(joined.contains("--ro-bind / /"), "{joined}");
        assert!(joined.contains("--tmpfs /tmp"), "{joined}");
        assert!(joined.contains("--dev /dev"), "{joined}");
        assert!(joined.contains("--proc /proc"), "{joined}");
        assert!(joined.contains("--tmpfs /home"), "{joined}");
        assert!(joined.contains("--bind /root/agents/agent-0 /home/agent"), "{joined}");
        assert!(joined.contains("--bind /root/shared /home/shared"), "{joined}");
        assert!(joined.contains("--unshare-pid"), "{joined}");
        assert!(joined.contains("--unshare-net"), "{joined}");
        assert!(!joined.contains("--unshare-user"), "{joined}");
        assert!(joined.contains("--die-with-parent"), "{joined}");
        assert!(joined.contains("--chdir /home/agent"), "{joined}");
        // command is last, after `--`
        assert_eq!(
            &args[args.len() - 4..],
            &[
                "--".to_string(),
                "/bin/sh".to_string(),
                "-c".to_string(),
                "echo hi".to_string()
            ]
        );
    }

    #[test]
    fn argv_net_and_userns_variants() {
        let net_on = fake_sandbox(true, true, false);
        let joined = net_on.build_argv("x").1.join(" ");
        assert!(!joined.contains("--unshare-net"), "{joined}");

        let userns = fake_sandbox(true, false, true);
        let joined = userns.build_argv("x").1.join(" ");
        assert!(joined.contains("--unshare-user"), "{joined}");
        assert!(joined.contains("--uid"), "{joined}");
        assert!(joined.contains("--gid"), "{joined}");
    }

    #[test]
    fn argv_unsandboxed_is_plain_sh() {
        let s = fake_sandbox(false, false, false);
        let (prog, args) = s.build_argv("echo hi");
        assert_eq!(prog, PathBuf::from("/bin/sh"));
        assert_eq!(args, vec!["-c".to_string(), "echo hi".to_string()]);
    }

    #[test]
    fn output_buf_caps_and_flags() {
        let mut ob = OutputBuf::new(5);
        ob.push(b"123456789");
        assert_eq!(&ob.buf[..], b"12345");
        assert!(ob.truncated);
        ob.push(b"more");
        assert_eq!(&ob.buf[..], b"12345"); // unchanged, still flagged
        let mut ok = OutputBuf::new(10);
        ok.push(b"abc");
        assert!(!ok.truncated);
        assert_eq!(&ok.buf[..], b"abc");
    }

    /// Smoke test: if bwrap is available, the probe must not hang or panic.
    /// Accepts Ok (sandbox usable) or Err (environment lacks permissions) —
    /// both are valid outcomes depending on kernel/user-ns policy.
    #[tokio::test]
    #[ignore = "requires a working bwrap; run with --ignored"]
    async fn bwrap_probe_smoke() {
        let bwrap = find_bwrap();
        if !bwrap.is_file() {
            eprintln!("skipping: bwrap not found");
            return;
        }
        let result = tokio::time::timeout(
            Duration::from_secs(30),
            probe(true, false),
        )
        .await;
        match result {
            Ok(Ok(tpl)) => assert!(tpl.enabled),
            Ok(Err(e)) => {
                eprintln!("probe failed (environment policy): {e}");
            }
            Err(_) => panic!("probe hung"),
        }
    }

    /// Real command through the sandbox: write into /home/agent, read from
    /// /home/shared, confirm the host-side file was created.
    #[tokio::test]
    #[ignore = "requires a working bwrap; run with --ignored"]
    async fn bwrap_run_smoke() {
        let tpl = probe(true, false).await.expect("probe");
        let root = std::env::temp_dir().join(format!("swarm-sbx-smoke-{}", std::process::id()));
        let home = root.join("home");
        let shared = root.join("shared");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&shared).unwrap();
        std::fs::write(shared.join("g.txt"), "from-shared").unwrap();
        let sb = Sandbox {
            tpl,
            agent_home: home.clone(),
            shared,
        };
        let r = run_in_sandbox(
            &sb,
            "echo hi > /home/agent/f.txt && cat /home/shared/g.txt",
            Duration::from_secs(10),
            6144,
        )
        .await;
        assert_eq!(r.spawn_error, None, "{:?}", r.output);
        assert_eq!(r.exit_code, Some(0), "{:?}", r.output);
        assert!(r.output.contains("from-shared"), "{:?}", r.output);
        assert!(std::fs::read(home.join("f.txt")).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }
}
