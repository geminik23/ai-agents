//! Chip positions belong to the editor, never to a recognizer of user-supplied labels.
use crate::attachments::{Action, Draft, Ready};
use ai_agents::RuntimeAgent;
use anyhow::{Result, ensure};
use crossterm::event::{KeyCode, KeyEvent};
use futures::{FutureExt, future::BoxFuture};
use tui_textarea::{CursorMove, TextArea};

pub(super) struct Composer {
    pub draft: Draft,
    chips: Vec<(usize, u64)>,
    pub command: Option<String>,
    job: Option<BoxFuture<'static, Result<Ready>>>,
    pub queued: Option<String>,
    pub pasted: bool,
}

// Tab is an explicit request to enumerate local candidates, not permission to open files.
pub(super) fn file_candidates(prefix: &str) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(".") else {
        return vec![];
    };
    let mut names: Vec<_> = entries
        .take(512)
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| {
            name.starts_with(prefix)
                && !name.starts_with('.')
                && !name.chars().any(char::is_control)
                && name.rsplit_once('.').is_some_and(|(_, ext)| {
                    matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
                })
        })
        .take(12)
        .collect();
    names.sort();
    names
}

fn label(id: u64) -> String {
    format!("[Image {id}]")
}
fn offset(input: &TextArea<'_>) -> usize {
    let cursor = input.cursor();
    let (row, col) = (cursor.0, cursor.1);
    input.lines()[..row]
        .iter()
        .map(|s| s.len() + 1)
        .sum::<usize>()
        + input.lines()[row]
            .chars()
            .take(col)
            .map(char::len_utf8)
            .sum::<usize>()
}
fn reset(input: &mut TextArea<'static>, s: &str, at: usize) {
    let prefix = &s[..at];
    let row = prefix.bytes().filter(|b| *b == b'\n').count();
    let col = prefix.rsplit('\n').next().unwrap_or("").chars().count();
    *input = TextArea::new(s.split('\n').map(str::to_owned).collect());
    input.set_cursor_line_style(ratatui::style::Style::default());
    input.set_placeholder_text("Type a message...");
    input.move_cursor(CursorMove::Jump(row as u16, col as u16));
}

impl Composer {
    pub fn new(enabled: bool) -> Self {
        Self {
            draft: Draft::new(enabled),
            chips: vec![],
            command: None,
            job: None,
            queued: None,
            pasted: false,
        }
    }
    pub fn busy(&self) -> bool {
        self.job.is_some() || self.queued.is_some()
    }
    pub fn clear(&mut self, input: &mut TextArea<'static>) {
        self.draft.accepted();
        self.chips.clear();
        self.pasted = false;
        self.command = None;
        self.job = None;
        self.queued = None;
        reset(input, "", 0);
    }
    pub fn cancel(&mut self) {
        self.command = None;
        self.job = None;
        self.draft.cancel();
    }
    pub fn status(&self) -> String {
        if self.job.is_some() {
            return "Preparing attachment; Esc cancels".into();
        }
        if let Some(cmd) = &self.command {
            let display = cmd.split_once('?').map_or(cmd.as_str(), |(base, _)| base);
            return format!("Image command (Esc cancels): {display}");
        }
        self.draft.list()
    }
    pub fn poll(&mut self, agent: &RuntimeAgent) -> Option<Result<Action>> {
        let result = self.job.as_mut()?.as_mut().now_or_never()?;
        self.job = None;
        Some(result.and_then(|ready| self.draft.finish(agent, ready)))
    }
    pub fn apply(&mut self, action: Action, input: &mut TextArea<'static>) -> Option<String> {
        match action {
            Action::Notice(s) => {
                if self.draft.waiting() {
                    self.command = Some(String::new());
                }
                return Some(s);
            }
            Action::Acquire(job) => self.job = Some(job.run().boxed()),
            Action::Insert(id) => {
                let at = offset(input);
                let chip = label(id);
                let mut text = input.lines().join("\n");
                text.insert_str(at, &chip);
                for (pos, _) in &mut self.chips {
                    if *pos >= at {
                        *pos += chip.len();
                    }
                }
                self.chips.push((at, id));
                self.chips.sort_unstable();
                reset(input, &text, at + chip.len());
            }
            Action::Remove(id) => {
                let mut text = input.lines().join("\n");
                for (at, n) in self.chips.clone().into_iter().rev() {
                    if id.is_none() || id == Some(n) {
                        let end = at + label(n).len();
                        text.replace_range(at..end, "");
                        self.chips.retain(|(_, v)| *v != n);
                        for (pos, _) in &mut self.chips {
                            if *pos > at {
                                *pos -= end - at;
                            }
                        }
                    }
                }
                reset(input, &text, text.len());
            }
            Action::Send(_) => unreachable!(),
        }
        None
    }
    pub fn submit(&mut self, agent: &RuntimeAgent, display: &str) -> Result<Action> {
        if self.chips.is_empty() {
            return self.draft.submit(agent, display.trim(), None);
        }
        let mut text = String::new();
        let mut positions = vec![];
        let mut start = 0;
        for &(pos, id) in &self.chips {
            let chip = label(id);
            ensure!(
                pos >= start && display.get(pos..).is_some_and(|s| s.starts_with(&chip)),
                "attachment changed; edit draft"
            );
            text.push_str(&display[start..pos]);
            positions.push((text.len(), id));
            start = pos + chip.len();
        }
        text.push_str(&display[start..]);
        if agent.persistent_images()
            && text.split_whitespace().next().is_some_and(|cmd| {
                cmd.eq_ignore_ascii_case("/save-confirm") || cmd.eq_ignore_ascii_case("/save")
            })
        {
            anyhow::bail!("Storage commands cannot submit an attachment draft");
        }
        self.draft.submit(agent, &text, Some(&positions))
    }
    pub fn paste(&mut self, input: &mut TextArea<'static>, text: &str) {
        let at = offset(input);
        let mut old = input.lines().join("\n");
        if old.len() + text.len() > 65536 {
            return;
        }
        for (pos, _) in &mut self.chips {
            if *pos >= at {
                *pos += text.len();
            }
        }
        old.insert_str(at, text);
        reset(input, &old, at + text.len());
        self.pasted = true;
    }
    // While chips exist, accept only edits with one known range. Do not let textarea undo resurrect deleted originals.
    pub fn edit(&mut self, input: &mut TextArea<'static>, key: KeyEvent) {
        if self.chips.is_empty() {
            input.input(key);
            return;
        }
        let at = offset(input);
        let before = input.lines().join("\n");
        for (pos, id) in self.chips.clone() {
            let end = pos + label(id).len();
            if (at == pos && key.code == KeyCode::Delete)
                || (at == end && key.code == KeyCode::Backspace)
            {
                self.draft.remove(Some(id));
                self.apply(Action::Remove(Some(id)), input);
                reset(input, &input.lines().join("\n"), pos);
                return;
            }
        }
        input.input(key);
        let after = input.lines().join("\n");
        let cursor = offset(input);
        if before == after {
            for &(p, id) in &self.chips {
                let end = p + label(id).len();
                if (p + 1..end).contains(&cursor) {
                    reset(input, &after, if cursor > at { end } else { p });
                    break;
                }
            }
            return;
        }
        let start = at.min(cursor);
        let removed = before.len().saturating_sub(after.len());
        let inserted = after.len().saturating_sub(before.len());
        if before.get(..start) != after.get(..start)
            || before.get(start + removed..) != after.get(start + inserted..)
            || after.len() > 65536
            || self
                .chips
                .iter()
                .any(|&(p, id)| p < start + removed && p + label(id).len() > start)
        {
            reset(input, &before, at);
            return;
        }
        for (p, _) in &mut self.chips {
            if *p >= start {
                *p = *p - removed + inserted;
            }
        }
    }
}
