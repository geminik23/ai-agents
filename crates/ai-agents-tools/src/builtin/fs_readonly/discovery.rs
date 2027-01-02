//! Shared discovery bounds. A page is a fresh authorized scan, never a capability to reopen old files.
use super::*;
use serde_json::json;
use std::collections::{BTreeSet, VecDeque};
use std::io::Read;
use std::time::{Duration, Instant};

const MAX_ENTRIES: usize = 100_000;
const MAX_PATH_BYTES: usize = 16 * 1024 * 1024;
const MAX_SCAN_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MILLIS: u64 = 30_000;
const MAX_LINE_CHARS: usize = 1_000;

type Filter<'a> = dyn Fn(&Path) -> bool + Sync + 'a;

pub(super) struct Scan<'a> {
    visited: usize,
    path_bytes: usize,
    ctx: &'a ToolExecutionContext,
    start: Instant,
    limit: Duration,
    pub(super) unreadable: usize,
    skipped_binary: usize,
    skipped_large: usize,
    bytes_left: u64,
    exhausted: bool,
}

impl<'a> Scan<'a> {
    pub(super) fn new(ctx: &'a ToolExecutionContext) -> Self {
        Self {
            ctx,
            start: Instant::now(),
            limit: Duration::from_millis(
                ctx.limits.timeout_ms.unwrap_or(MAX_MILLIS).min(MAX_MILLIS),
            ),
            unreadable: 0,
            visited: 0,
            path_bytes: 0,
            skipped_binary: 0,
            skipped_large: 0,
            bytes_left: MAX_SCAN_BYTES,
            exhausted: false,
        }
    }

    fn check(&self) -> Result<(), &'static str> {
        if self.ctx.cancellation.is_cancelled() {
            return Err("Discovery cancelled");
        }
        if self.start.elapsed() >= self.limit {
            return Err("Discovery time limit reached. Narrow the search");
        }
        Ok(())
    }

    pub(super) fn complete(&self) -> bool {
        self.unreadable == 0
            && self.skipped_binary == 0
            && self.skipped_large == 0
            && !self.exhausted
    }

    pub(super) async fn visit_entry(&mut self) -> Result<(), &'static str> {
        self.visited += 1;
        if self.visited > MAX_ENTRIES {
            return Err("Discovery entry limit reached. Narrow the search");
        }
        if self.visited.is_multiple_of(128) {
            tokio::task::yield_now().await;
            self.check()?;
        }
        Ok(())
    }

    pub(super) fn visit_path(&mut self, path: &Path) -> Result<(), &'static str> {
        self.path_bytes = self.path_bytes.saturating_add(path.as_os_str().len());
        if self.path_bytes > MAX_PATH_BYTES {
            return Err("Discovery path limit reached. Narrow the search");
        }
        Ok(())
    }

    // Do not paginate an arbitrary traversal prefix. Bound the inventory before sorting it.
    async fn walk(
        &mut self,
        root: &Path,
        allow: &Filter<'_>,
        mut visit: impl FnMut(PathBuf, String, fs::Metadata),
    ) -> Result<(), &'static str> {
        self.check()?;
        let mut dirs = vec![root.to_owned()];
        while let Some(dir) = dirs.pop() {
            self.check()?;
            if !allow(&dir) {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                self.unreadable += 1;
                continue;
            };
            for entry in entries {
                self.visit_entry().await?;
                let Ok(entry) = entry else {
                    self.unreadable += 1;
                    continue;
                };
                let path = entry.path();
                if !allow(&path) || entry.file_name() == ".git" {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    self.unreadable += 1;
                    continue;
                };
                if !meta.is_dir() && !meta.is_file() {
                    continue;
                }
                let Some(relative) = path.strip_prefix(root).ok().and_then(Path::to_str) else {
                    self.unreadable += 1;
                    continue;
                };
                if meta.is_dir() && is_default_ignored_dir(&entry.file_name().to_string_lossy()) {
                    continue;
                }
                self.visit_path(&path)?;
                if meta.is_dir() {
                    dirs.push(path.clone());
                }
                let name = relative.replace(std::path::MAIN_SEPARATOR_STR, "/");
                visit(path, name, meta);
            }
        }
        self.check()
    }

    // Measure the serialized envelope, including escaped text and repeated filenames.
    // Refuse a nonempty page that cannot fit even one row, so an offset always makes progress.
    pub(super) fn page(
        &self,
        requested: Option<usize>,
        available: usize,
        render: impl Fn(usize) -> Value,
    ) -> ToolResult {
        if let Err(reason) = self.check() {
            return ToolResult::error(reason);
        }
        let cap = [
            requested,
            self.ctx.limits.max_output_chars,
            self.ctx.limits.max_result_chars,
        ]
        .into_iter()
        .flatten()
        .fold(DEFAULT_MAX_OUTPUT_CHARS, usize::min);
        let mut low = usize::from(available != 0);
        let mut high = available;
        let mut best = None;
        while low <= high {
            let n = low + (high - low) / 2;
            let value = render(n);
            let encoded = value.to_string();
            if encoded.chars().count() <= cap {
                let truncated = value["truncated"] == true;
                best = Some(ToolResult::ok_with_metadata(
                    encoded,
                    HashMap::from([
                        ("truncated".into(), json!(truncated)),
                        ("max_output_chars".into(), json!(cap)),
                    ]),
                ));
                low = n + 1;
            } else if n > 0 {
                high = n - 1;
            } else {
                break;
            }
        }
        best.unwrap_or_else(|| {
            ToolResult::error("Discovery output limit cannot fit one complete page")
        })
    }
}

pub(super) async fn glob(
    input: GlobInput,
    ctx: &ToolExecutionContext,
    root: &Path,
    allow: &Filter<'_>,
    matcher: GlobMatcher,
) -> ToolResult {
    let mut scan = Scan::new(ctx);
    let mut entries = Vec::new();
    if let Err(reason) = scan
        .walk(root, allow, |_, path, metadata| {
            if (!metadata.is_dir() || input.include_dirs) && matcher.regex.is_match(&path) {
                entries.push(SortablePath {
                    path,
                    modified: metadata.modified().ok(),
                    size: metadata.len(),
                    kind: if metadata.is_dir() { "dir" } else { "file" }.into(),
                });
            }
        })
        .await
    {
        return ToolResult::error(reason);
    }
    sort_paths(&mut entries, input.sort.as_deref().unwrap_or("path"));
    let total = entries.len();
    let offset = input.offset.unwrap_or(0);
    let max = input
        .max_results
        .unwrap_or(100)
        .min(DEFAULT_MAX_RESULTS)
        .min(ctx.limits.max_results.unwrap_or(DEFAULT_MAX_RESULTS));
    let paths: Vec<_> = entries
        .iter()
        .skip(offset)
        .take(max)
        .map(|p| p.path.as_str())
        .collect();
    let duration = scan.start.elapsed().as_millis() as u64;
    scan.page(input.max_output_chars, paths.len(), |n| {
        let next = offset.saturating_add(n);
        json!({
            "paths": &paths[..n],
            "count": n,
            "offset": offset,
            "next_offset": (next < total).then_some(next),
            "total_count": scan.complete().then_some(total),
            "duration_ms": duration,
            "truncated": next < total || !scan.complete(),
            "scan_complete": scan.complete(),
            "unreadable": scan.unreadable
        })
    })
}

// Store only the requested window. Counts advance over the complete population, independent of the display budget.
struct Window {
    offset: usize,
    max: usize,
    seen: usize,
    rows: Vec<GrepMatch>,
}
impl Window {
    fn push(&mut self, row: impl FnOnce() -> GrepMatch) {
        if self.seen >= self.offset && self.rows.len() < self.max {
            self.rows.push(row());
        }
        self.seen += 1;
    }

    fn line(&mut self, path: &str, line: usize, text: &str, clipped: bool) {
        self.push(|| {
            let (text, cut) = excerpt(text);
            GrepMatch {
                path: path.into(),
                line: Some(line),
                text: Some(text),
                text_truncated: cut || clipped,
                count: None,
            }
        });
    }
}

// Only retained context and returned rows need a preview. The pattern sees the entire line.
fn excerpt(text: &str) -> (String, bool) {
    let mut chars = text.chars();
    let preview = chars.by_ref().take(MAX_LINE_CHARS).collect();
    (preview, chars.next().is_some())
}

enum Skipped {
    Binary,
    Unreadable,
    Stop(&'static str),
}

// A file contributes only after its final byte is checked. The caller rolls back a partial window on failure.
async fn read_matches(
    scan: &Scan<'_>,
    file: &fs::File,
    initial: &fs::Metadata,
    path: &str,
    input: &GrepInput,
    pattern: &Regex,
    window: &mut Window,
) -> Result<(), Skipped> {
    let len = initial.len();
    let mut reader = BufReader::new(file.take(len));
    let mut buffer = Vec::new();
    let mut before: VecDeque<(usize, (String, bool))> = VecDeque::new();
    let mut after = 0;
    let context = input.context.unwrap_or(0).min(20);
    let mut line = 0usize;
    let mut hits = 0;
    let mut read = 0;
    loop {
        buffer.clear();
        let n = reader
            .read_until(b'\n', &mut buffer)
            .map_err(|_| Skipped::Unreadable)?;
        if n == 0 {
            break;
        }
        read += n as u64;
        line += 1;
        if line.is_multiple_of(512) || n >= 65_536 {
            tokio::task::yield_now().await;
            scan.check().map_err(Skipped::Stop)?;
        }
        if buffer.contains(&0) {
            return Err(Skipped::Binary);
        }
        let text = std::str::from_utf8(&buffer).map_err(|_| Skipped::Binary)?;
        let text = match text.strip_suffix('\n') {
            Some(line) => line.strip_suffix('\r').unwrap_or(line),
            None => text,
        };
        let matched = pattern.is_match(text);
        hits += usize::from(matched);
        if !matches!(input.output_mode, GrepOutputMode::Content) {
            continue;
        }
        if matched {
            while let Some((number, (value, clipped))) = before.pop_front() {
                window.line(path, number, &value, clipped);
            }
            window.line(path, line, text, false);
            after = context;
        } else if after > 0 {
            window.line(path, line, text, false);
            after -= 1;
        } else if context > 0 {
            if before.len() == context {
                before.pop_front();
            }
            before.push_back((line, excerpt(text)));
        }
    }
    let end = file.metadata().map_err(|_| Skipped::Unreadable)?;
    if read != len || end.len() != len || initial.modified().ok() != end.modified().ok() {
        return Err(Skipped::Unreadable);
    }
    if hits > 0 && !matches!(input.output_mode, GrepOutputMode::Content) {
        window.push(|| GrepMatch {
            path: path.to_owned(),
            line: None,
            text: None,
            text_truncated: false,
            count: matches!(input.output_mode, GrepOutputMode::Count).then_some(hits),
        });
    }
    Ok(())
}

pub(super) async fn grep(
    input: GrepInput,
    ctx: &ToolExecutionContext,
    root: &Path,
    allow: &Filter<'_>,
    include: Option<GlobMatcher>,
    regex: Regex,
) -> ToolResult {
    let mut scan = Scan::new(ctx);
    let mut files = Vec::new();
    if root.is_file() {
        let Some(name) = root.file_name().and_then(|s| s.to_str()) else {
            return ToolResult::error("Discovery requires a UTF-8 filename");
        };
        files.push((root.to_owned(), name.to_string()));
    } else if let Err(reason) = scan
        .walk(root, allow, |path, relative, metadata| {
            if metadata.is_file() && include.as_ref().is_none_or(|m| m.regex.is_match(&relative)) {
                files.push((path, relative));
            }
        })
        .await
    {
        return ToolResult::error(reason);
    }
    files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let host = ctx
        .limits
        .max_file_size_bytes
        .unwrap_or(DEFAULT_MAX_FILE_BYTES);
    let max_file = input.max_file_size_bytes.unwrap_or(host).min(host);
    let mut window = Window {
        offset: input.offset.unwrap_or(0),
        max: input
            .max_results
            .unwrap_or(250)
            .min(DEFAULT_MAX_RESULTS * 2)
            .min(ctx.limits.max_results.unwrap_or(DEFAULT_MAX_RESULTS * 2)),
        seen: 0,
        rows: Vec::new(),
    };
    for (index, (file, name)) in files.into_iter().enumerate() {
        if index.is_multiple_of(128) {
            tokio::task::yield_now().await;
        }
        if let Err(reason) = scan.check() {
            return ToolResult::error(reason);
        }
        if !allow(&file) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&file) else {
            scan.unreadable += 1;
            continue;
        };
        if !meta.is_file() {
            scan.unreadable += 1;
            continue;
        }
        if meta.len() > max_file {
            scan.skipped_large += 1;
            continue;
        }
        if meta.len() > scan.bytes_left {
            scan.exhausted = true;
            break;
        }
        let Ok(opened) = fs::File::open(&file) else {
            scan.unreadable += 1;
            continue;
        };
        if !opened
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == meta.len())
        {
            scan.unreadable += 1;
            continue;
        }
        // Charge input bytes even if invalid encoding is detected late in the file.
        scan.bytes_left -= meta.len();
        let earlier = (window.seen, window.rows.len());
        if let Err(reason) =
            read_matches(&scan, &opened, &meta, &name, &input, &regex, &mut window).await
        {
            window.seen = earlier.0;
            window.rows.truncate(earlier.1);
            match reason {
                Skipped::Binary => scan.skipped_binary += 1,
                Skipped::Unreadable => scan.unreadable += 1,
                Skipped::Stop(reason) => return ToolResult::error(reason),
            }
        }
    }
    let offset = window.offset;
    scan.page(input.max_output_chars, window.rows.len(), |n| {
        let rows = &window.rows[..n];
        let next = offset.saturating_add(n);
        let files: BTreeSet<_> = rows.iter().map(|row| row.path.as_str()).collect();
        let truncated = !scan.complete()
            || next < window.seen
            || offset > 0
            || rows.iter().any(|r| r.text_truncated);
        json!({
            "mode": output_mode_name(&input.output_mode),
            "matches": rows,
            "files": files,
            "count": n,
            "total_count": scan.complete().then_some(window.seen),
            "offset": offset,
            "next_offset": (next < window.seen).then_some(next),
            "truncated": truncated,
            "scan_complete": scan.complete(),
            "scan_limit_reached": scan.exhausted,
            "unreadable": scan.unreadable,
            "skipped_binary": scan.skipped_binary,
            "skipped_large": scan.skipped_large
        })
    })
}
