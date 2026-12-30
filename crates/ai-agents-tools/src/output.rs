//! Attempt-local producer taps. Raw bytes never travel in ToolResult or tool metadata.
use crate::ToolExecutionContext;
use parking_lot::Mutex;
use std::{future::Future, sync::Arc};

/// Only participating producers can complete a capture. A partial stream is never searchable.
#[derive(Default)]
pub enum Capture {
    #[default]
    Unsupported,
    Incomplete,
    Limit,
    InvalidText,
    Text(String),
    Process {
        stdout: String,
        stderr: String,
    },
}

struct Slot {
    call: String,
    tool: String,
    budget: Option<usize>,
    result: Capture,
}

tokio::task_local! {
    static SLOT: Option<Arc<Mutex<Slot>>>;
    static WITNESS: Option<Arc<Mutex<Witness>>>;
}

/// Scope one actual dispatch, masking a caller's capture even for a nonparticipating nested call.
#[doc(hidden)]
pub async fn capture_attempt<F: Future>(
    ctx: &ToolExecutionContext,
    limit: Option<usize>,
    work: F,
) -> (F::Output, Capture) {
    let slot = limit.map(|bytes| {
        Arc::new(Mutex::new(Slot {
            call: ctx.call_id.clone(),
            tool: ctx.canonical_id.clone(),
            budget: Some(bytes),
            result: Capture::Unsupported,
        }))
    });
    let result = WITNESS.scope(None, SLOT.scope(slot.clone(), work)).await;
    let output = slot
        .map(|s| std::mem::take(&mut s.lock().result))
        .unwrap_or_default();
    (result, output)
}

/// Whether this exact dispatch has an installed producer grant, independent of remaining bytes.
pub fn participating(ctx: &ToolExecutionContext) -> bool {
    SLOT.try_with(|slot| {
        slot.as_ref().is_some_and(|slot| {
            let slot = slot.lock();
            slot.call == ctx.call_id && slot.tool == ctx.canonical_id
        })
    })
    .unwrap_or(false)
}

fn claim(ctx: &ToolExecutionContext) -> Option<(Arc<Mutex<Slot>>, usize)> {
    let slot = SLOT.try_with(Clone::clone).ok()??;
    let mut s = slot.lock();
    if s.call != ctx.call_id || s.tool != ctx.canonical_id {
        return None;
    }
    let budget = s.budget.take()?;
    s.result = Capture::Incomplete;
    drop(s);
    Some((slot, budget))
}

/// Offer the complete generated text before reducing it for display. No active grant means no copy.
pub fn capture_text(ctx: &ToolExecutionContext, text: &str) {
    if let Some((slot, budget)) = claim(ctx) {
        slot.lock().result = if text.len() <= budget {
            Capture::Text(text.to_owned())
        } else {
            Capture::Limit
        };
    }
}

/// Offer complete streams from an explicitly participating custom runner before producing a preview.
/// This grants neither process evidence nor a test verdict, even when the text resembles a successful check.
pub fn capture_command(ctx: &ToolExecutionContext, stdout: &str, stderr: &str) {
    if let Some((slot, budget)) = claim(ctx) {
        slot.lock().result = if stdout.len().saturating_add(stderr.len()) <= budget {
            Capture::Process {
                stdout: stdout.to_owned(),
                stderr: stderr.to_owned(),
            }
        } else {
            Capture::Limit
        };
    }
}

/// A direct child's exit is not a named test verdict. Only a trusted registration gives a line meaning.
#[derive(Debug, Clone, Copy)]
pub struct ProcessEvidence {
    pub exit: i32,
    pub stdout_line: Option<bool>,
}
struct Witness {
    call: String,
    expected: Option<String>,
    claimed: bool,
    evidence: Option<ProcessEvidence>,
}

/// Observe a single host-selected process without retaining its stdout or changing the command receipt.
pub async fn observe_process<F: Future>(
    ctx: &ToolExecutionContext,
    line: Option<&str>,
    work: F,
) -> (F::Output, Option<ProcessEvidence>) {
    let witness = Arc::new(Mutex::new(Witness {
        call: ctx.call_id.clone(),
        expected: line.map(str::to_owned),
        claimed: false,
        evidence: None,
    }));
    let result = WITNESS.scope(Some(witness.clone()), work).await;
    let evidence = witness.lock().evidence;
    (result, evidence)
}

// The matcher never buffers an unbounded line and handles CRLF split across pipe reads.
struct Line {
    target: String,
    position: usize,
    matched: bool,
    cr: bool,
}
impl Line {
    fn push(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                self.matched |= self.position == self.target.len();
                self.position = 0;
                self.cr = false;
            } else if self.cr || b == b'\r' && self.position == usize::MAX {
                self.position = usize::MAX;
            } else if b == b'\r' {
                self.cr = true;
            } else if self.target.as_bytes().get(self.position) == Some(&b) {
                self.position += 1;
            } else {
                self.position = usize::MAX;
            }
        }
    }
}

pub(crate) struct Pipes {
    store: Option<(Arc<Mutex<Slot>>, usize)>,
    streams: [Vec<u8>; 2],
    witness: Option<Arc<Mutex<Witness>>>,
    line: Option<Line>,
}

impl Pipes {
    pub(crate) fn new(ctx: &ToolExecutionContext) -> Self {
        let witness = WITNESS.try_with(Clone::clone).ok().flatten().filter(|w| {
            let mut w = w.lock();
            if w.call != ctx.call_id || w.claimed {
                return false;
            }
            w.claimed = true;
            true
        });
        let line = witness
            .as_ref()
            .and_then(|w| w.lock().expected.take())
            .map(|target| Line {
                target,
                position: 0,
                matched: false,
                cr: false,
            });
        Self {
            store: claim(ctx),
            streams: Default::default(),
            witness,
            line,
        }
    }

    pub(crate) fn push(&mut self, stream: usize, bytes: &[u8]) {
        if stream == 0
            && let Some(line) = &mut self.line
        {
            line.push(bytes);
        }
        if let Some((slot, remaining)) = &mut self.store {
            if bytes.len() > *remaining {
                slot.lock().result = Capture::Limit;
                self.store = None;
                self.streams = Default::default();
            } else {
                *remaining -= bytes.len();
                self.streams[stream].extend_from_slice(bytes);
            }
        }
    }

    pub(crate) fn finish(self, exit: Option<i32>, stdout_ok: bool, stderr_ok: bool) {
        if let (Some(w), Some(exit)) = (self.witness, exit) {
            w.lock().evidence = Some(ProcessEvidence {
                exit,
                stdout_line: self
                    .line
                    .filter(|_| stdout_ok)
                    .map(|l| l.matched || (!l.cr && l.position == l.target.len())),
            });
        }
        if stdout_ok
            && stderr_ok
            && let Some((slot, _)) = self.store
        {
            let [out, err] = self.streams;
            slot.lock().result = match (String::from_utf8(out), String::from_utf8(err)) {
                (Ok(stdout), Ok(stderr)) => Capture::Process { stdout, stderr },
                _ => Capture::InvalidText,
            };
        }
    }
}
