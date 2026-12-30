//! Literal text pages over immutable UTF-8 streams. Scan cost is independent of the serialized response limit.
use super::*;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Seek, SeekFrom};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    #[serde(rename = "ref")]
    pub(super) id: String,
    pub(super) stream: String,
    start_line: Option<usize>,
    limit: Option<usize>,
    query: Option<String>,
    case_sensitive: Option<bool>,
    context: Option<usize>,
    cursor: Option<String>,
}

#[derive(Clone, Copy)]
pub(super) struct Position {
    signature: [u8; 32],
    byte: u64,
    line: usize,
    // Context overlap on a resumed search must not count the same match twice.
    skip_through: usize,
    shown_through: usize,
}

// Keep the query private and stop a cursor being reused with a different selection.
impl Query {
    // Validate all combinations before opening the stream, including arguments which changed during review.
    pub(super) fn validate(&self, search: bool, policy: Retrieval) -> bool {
        let max = if search {
            policy.max_results
        } else {
            policy.max_lines
        };
        self.limit.is_none_or(|n| (1..=max).contains(&n))
            && self.start_line != Some(0)
            && self.context.unwrap_or(0) <= 16
            && self.cursor.as_ref().is_none_or(|s| s.len() == 36)
            && if search {
                self.start_line.is_none()
                    && self.query.as_ref().is_some_and(|q| {
                        !q.is_empty() && q.len() <= 1024 && !q.contains(['\n', '\r'])
                    })
            } else {
                self.query.is_none() && self.context.is_none() && self.case_sensitive.is_none()
            }
    }

    // The saved position belongs to the immutable entry, which remains charged across every blocking read.
    pub(super) fn page(
        &self,
        entry: &Entry,
        stream: &Body,
        policy: Retrieval,
        cap: usize,
    ) -> Option<String> {
        let signature: [u8; 32] = Sha256::digest(
            json!([
                self.id,
                self.stream,
                self.query,
                self.start_line,
                self.context,
                self.case_sensitive
            ])
            .to_string(),
        )
        .into();
        let pos = match &self.cursor {
            Some(k) => *entry
                .cursors
                .lock()
                .get(k)
                .filter(|p| p.signature == signature)?,
            None => Position {
                signature,
                byte: 0,
                line: 1,
                skip_through: 0,
                shown_through: 0,
            },
        };
        let search = self.query.is_some();
        let limit = self.limit.unwrap_or_else(|| {
            if search {
                20.min(policy.max_results)
            } else {
                100.min(policy.max_lines)
            }
        });
        let context = self.context.unwrap_or(0);
        let normalize = |s: &str| {
            if self.case_sensitive == Some(false) {
                s.to_lowercase()
            } else {
                s.to_owned()
            }
        };
        let query = self.query.as_deref().map(normalize);
        let mut reader = stream.reader()?;
        reader.seek(SeekFrom::Start(pos.byte)).ok()?;
        let mut input = BufReader::new(reader.take(1024 * 1024));
        let mut lines = Vec::new();
        let mut next = pos;
        let mut offsets = Vec::new();
        let mut end = false;
        let start = Instant::now();
        while lines.len() < 8192 && start.elapsed() < Duration::from_millis(250) {
            if next.byte == stream.len() {
                end = true;
                break;
            }
            let mut raw = Vec::new();
            let n = input.read_until(b'\n', &mut raw).ok()?;
            #[cfg(all(test, target_os = "linux"))]
            if lines.is_empty()
                && n > 0
                && let Some(gate) = entry.after_first_read.lock().take()
            {
                gate.hold();
            }
            if n == 0 || (!raw.ends_with(b"\n") && next.byte + n as u64 != stream.len()) {
                break;
            }
            offsets.push(next);
            next.byte += n as u64;
            next.line += 1;
            if raw.last() == Some(&b'\n') {
                raw.pop();
                if raw.last() == Some(&b'\r') {
                    raw.pop();
                }
            }
            lines.push(String::from_utf8(raw).ok()?);
        }
        end |= next.byte == stream.len();
        if lines.is_empty() && !end {
            return Some(json!({"limited":"line_or_scan_limit"}).to_string());
        }
        if end
            && !search
            && self
                .start_line
                .is_some_and(|n| n >= next.line && (next.line != 1 || n != 1))
        {
            return Some(json!({"limited":"range_out_of_bounds"}).to_string());
        }
        let token = uuid::Uuid::new_v4().to_string();
        let mut emitted = Vec::new();
        let mut last = (pos.shown_through + 1).saturating_sub(pos.line);
        let mut matches = Vec::new();
        let mut count = 0;
        let mut resume = None;
        let mut remaining = cap.checked_sub(116)?;
        let mut through = pos.skip_through;
        for (i, line) in lines.iter().enumerate() {
            if start.elapsed() >= Duration::from_millis(250) {
                resume = Some(offsets[i.saturating_sub(context)]);
                break;
            }
            let number = pos.line + i;
            if number <= pos.skip_through || number < self.start_line.unwrap_or(1) {
                continue;
            }
            if !end && i + context >= lines.len() {
                resume = Some(offsets[i.saturating_sub(context)]);
                break;
            }
            if query.as_ref().is_some_and(|q| !normalize(line).contains(q)) {
                through = number;
                continue;
            }
            let from = i.saturating_sub(context).max(last);
            let to = (i + context + 1).min(lines.len());
            let rows = (from..to)
                .map(|j| json!({"line":pos.line+j,"text":lines[j]}))
                .collect::<Vec<_>>();
            let size = rows
                .iter()
                .map(|v| v.to_string().chars().count() + 1)
                .sum::<usize>()
                + number.to_string().len()
                + 1;
            if count == limit || size > remaining || emitted.len() + rows.len() > policy.max_lines {
                if count == 0 {
                    return Some(json!({"limited":"line_or_context_too_large"}).to_string());
                }
                resume = Some(offsets[i.saturating_sub(context)]);
                break;
            }
            remaining -= size;
            emitted.extend(rows);
            last = to;
            if search {
                matches.push(number);
            }
            count += 1;
            through = number;
        }
        if !end && resume.is_none() {
            resume = Some(next);
        }
        if resume.is_some_and(|p| p.byte == pos.byte && through == pos.skip_through) {
            return Some(json!({"limited":"scan_limit"}).to_string());
        }
        let mut page = json!({"lines":emitted,"count":count,"complete":resume.is_none()});
        if search {
            page["matches"] = json!(matches);
        }
        if let Some(mut p) = resume {
            p.shown_through = pos.shown_through.max(pos.line + last - 1);
            p.skip_through = through;
            let mut cursors = entry.cursors.lock();
            if cursors.len() >= 256 {
                return Some(json!({"limited":"cursor_limit"}).to_string());
            }
            cursors.insert(token.clone(), p);
            page["cursor"] = json!(token);
        }
        let encoded = page.to_string();
        (encoded.chars().count() <= cap).then_some(encoded)
    }
}
