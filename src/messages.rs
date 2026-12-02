//! Inter-agent message passing.
//!
//! The durable jsonl inbox is the single queue (a bus-wide `Mutex` serializes
//! send-append and drain-read+truncate). A crash between send and delivery
//! loses nothing; a crash mid-drain can redeliver a message, which is
//! acceptable.

use serde::{Deserialize, Serialize};

use crate::persistence::Store;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageKind {
    Personal,
    Broadcast,
}

impl MessageKind {
    pub fn as_str(self) -> &'static str {
        match self {
            MessageKind::Personal => "personal",
            MessageKind::Broadcast => "broadcast",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InboxMessage {
    pub from: String,
    pub kind: MessageKind,
    pub text: String,
}

/// Durable message bus: one jsonl inbox file per agent.
#[derive(Clone)]
pub struct MessageBus {
    store: Store,
    lock: std::sync::Arc<tokio::sync::Mutex<()>>,
}

impl MessageBus {
    pub fn new(store: Store) -> Self {
        Self {
            store,
            lock: std::sync::Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// Append a message to `to`'s inbox (durable, O_APPEND).
    pub async fn send(
        &self,
        from: &str,
        to: &str,
        kind: MessageKind,
        text: &str,
    ) -> std::io::Result<()> {
        let msg = InboxMessage {
            from: from.into(),
            kind,
            text: text.into(),
        };
        let line = serde_json::to_string(&msg)?;
        let _guard = self.lock.lock().await;
        let path = self.store.inbox_path(to);
        tokio::fs::create_dir_all(path.parent().unwrap()).await?;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await?;
        use tokio::io::AsyncWriteExt;
        file.write_all(line.as_bytes()).await?;
        file.write_all(b"\n").await?;
        file.flush().await?;
        file.sync_all().await?;
        Ok(())
    }

    /// Drain all pending messages for `agent`, in arrival order. The inbox
    /// file is atomically rewritten without the delivered lines.
    pub async fn drain(&self, agent: &str) -> std::io::Result<Vec<InboxMessage>> {
        let _guard = self.lock.lock().await;
        let path = self.store.inbox_path(agent);
        let data = match tokio::fs::read(&path).await {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut out = Vec::new();
        for line in data.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            match serde_json::from_slice::<InboxMessage>(line) {
                Ok(m) => out.push(m),
                Err(e) => tracing::warn!(
                    agent,
                    error = %e,
                    "dropping undecodable inbox line (crash mid-append?)"
                ),
            }
        }
        if !out.is_empty() {
            crate::persistence::atomic_write(&path, b"").await?;
        }
        Ok(out)
    }
}

/// Render a batch of inbox messages as the single user turn injected into
/// the agent's history.
pub fn render_batch(msgs: &[InboxMessage]) -> String {
    msgs.iter()
        .map(|m| {
            format!(
                "<swarm-message from=\"{}\" kind=\"{}\">{}</swarm-message>",
                m.from,
                m.kind.as_str(),
                m.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::Store;

    #[tokio::test]
    async fn send_and_drain_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "swarm-bus-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ));
        let store = Store::new(dir.clone());
        let bus = MessageBus::new(store);
        bus.send("agent-1", "agent-0", MessageKind::Personal, "hello!")
            .await
            .unwrap();
        bus.send("agent-2", "agent-0", MessageKind::Broadcast, "hey all")
            .await
            .unwrap();

        let msgs = bus.drain("agent-0").await.unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].from, "agent-1");
        assert_eq!(msgs[0].kind, MessageKind::Personal);
        assert_eq!(msgs[0].text, "hello!");
        assert_eq!(msgs[1].kind, MessageKind::Broadcast);

        // Drain again: empty.
        let again = bus.drain("agent-0").await.unwrap();
        assert!(again.is_empty());

        // Unknown agent: empty, no error.
        let none = bus.drain("nobody").await.unwrap();
        assert!(none.is_empty());

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn drain_survives_torn_line() {
        let dir = std::env::temp_dir().join(format!(
            "swarm-bus-torn-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t").replace(' ', "_")
        ));
        let store = Store::new(dir.clone());
        let path = store.inbox_path("agent-0");
        let bus = MessageBus::new(store);
        tokio::fs::create_dir_all(path.parent().unwrap()).await.unwrap();
        tokio::fs::write(
            &path,
            b"{\"from\":\"a\",\"kind\":\"personal\",\"text\":\"good\"}\n{\"broken",
        )
        .await
        .unwrap();
        let msgs = bus.drain("agent-0").await.unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].text, "good");
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn render_batch_format() {
        let msgs = vec![
            InboxMessage {
                from: "agent-1".into(),
                kind: MessageKind::Personal,
                text: "hi".into(),
            },
            InboxMessage {
                from: "agent-2".into(),
                kind: MessageKind::Broadcast,
                text: "yo".into(),
            },
        ];
        let rendered = render_batch(&msgs);
        assert_eq!(
            rendered,
            "<swarm-message from=\"agent-1\" kind=\"personal\">hi</swarm-message>\n<swarm-message from=\"agent-2\" kind=\"broadcast\">yo</swarm-message>"
        );
    }
}
