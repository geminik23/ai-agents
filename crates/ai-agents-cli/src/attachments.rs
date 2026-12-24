//! Interactive acquisition, editing and disclosure are distinct from the ordinary callback protocol.
use ai_agents::{Agent, ImagePolicy, RuntimeAgent, TurnInput, ValidatedImage, tools::WebFetchTool};
use anyhow::{Context, Result, bail, ensure};
use std::{
    io::{IsTerminal, Read},
    path::Path,
};
use uuid::Uuid;

pub(crate) const HELP: &str = "/attach PATH · /replace ID PATH · /paste-image · /attach-url HTTPS_URL · /attachments · /detach ID|all · /compose TEXT @image:1 · /send · /images · /reuse ID · /forget-images · /cancel-image";

pub(crate) struct Submission {
    pub text: String,
    pub input: Option<Box<TurnInput>>,
    pub literal: bool,
}

impl From<String> for Submission {
    fn from(text: String) -> Self {
        Self {
            text,
            input: None,
            literal: false,
        }
    }
}

impl Submission {
    pub fn check(&self, agent: &RuntimeAgent) -> Result<()> {
        if let Some(input) = &self.input {
            agent.check_image_submission(input)?;
        }
        Ok(())
    }
    pub async fn chat(&self, agent: &RuntimeAgent) -> ai_agents::Result<ai_agents::AgentResponse> {
        match &self.input {
            Some(i) => agent.chat_input(i).await,
            None => agent.chat(&self.text).await,
        }
    }
    pub async fn stream<'a>(
        &'a self,
        agent: &'a RuntimeAgent,
    ) -> ai_agents::Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = ai_agents::AgentStreamEvent> + Send + 'a>>,
    > {
        match &self.input {
            Some(i) => agent.chat_input_stream_events(i).await,
            None => agent.chat_stream_events(&self.text).await,
        }
    }
}

struct Item {
    id: u64,
    image: ValidatedImage,
    label: String,
}

pub(crate) enum Action {
    Notice(String),
    Acquire(Box<Acquisition>),
    Insert(u64),
    Remove(Option<u64>),
    Send(Submission),
}

enum Source {
    File(String),
    Clipboard,
    Url(String, String),
    Retained(
        futures::future::BoxFuture<'static, ai_agents::Result<ValidatedImage>>,
        u64,
    ),
}
pub(crate) struct Acquisition {
    source: Source,
    policy: ImagePolicy,
    replace: Option<u64>,
    epoch: Uuid,
    limit: usize,
    worker: std::sync::Arc<tokio::sync::Semaphore>,
}
pub(crate) struct Ready {
    image: ValidatedImage,
    replace: Option<u64>,
    epoch: Uuid,
    label: String,
}

fn challenge() -> String {
    Uuid::new_v4().simple().to_string()[..8].into()
}

pub(crate) struct Draft {
    enabled: bool,
    epoch: Option<Uuid>,
    items: Vec<Item>,
    next: u64,
    approved: bool,
    pending: Option<(String, Submission)>,
    download: Option<(String, Box<Acquisition>)>,
    failed: bool,
    worker: std::sync::Arc<tokio::sync::Semaphore>,
}

impl Draft {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled: enabled && std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
            epoch: None,
            items: vec![],
            next: 1,
            approved: false,
            pending: None,
            download: None,
            failed: false,
            worker: std::sync::Arc::new(tokio::sync::Semaphore::new(1)),
        }
    }
    #[cfg(test)]
    pub(crate) fn inject_test_image(&mut self, agent: &RuntimeAgent) -> Action {
        self.enabled = true;
        self.sync(agent);
        let mut data = std::io::Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(2, 3)
            .write_to(&mut data, image::ImageFormat::Png)
            .unwrap();
        self.finish(
            agent,
            Ready {
                image: ValidatedImage::new(data.into_inner(), ImagePolicy::default()).unwrap(),
                replace: None,
                epoch: agent.image_epoch().unwrap(),
                label: "test".into(),
            },
        )
        .unwrap()
    }
    pub fn active(&self, agent: &RuntimeAgent) -> bool {
        self.enabled && agent.image_destination().is_some()
    }
    pub fn waiting(&self) -> bool {
        self.pending.is_some() || self.download.is_some()
    }
    pub fn has_items(&self) -> bool {
        !self.items.is_empty()
    }
    pub fn accepted(&mut self) {
        self.items.clear();
        self.pending = None;
        self.download = None;
        self.failed = false;
    }
    pub fn sync(&mut self, agent: &RuntimeAgent) -> bool {
        let current = agent.image_epoch();
        if self.epoch == current {
            return false;
        }
        let changed = self.epoch.is_some();
        self.accepted();
        self.epoch = current;
        self.approved = false;
        changed
    }
    pub fn list(&self) -> String {
        self.items
            .iter()
            .map(|i| {
                let (w, h) = i.image.dimensions();
                format!("#{} {} {w}x{h} ({} B)", i.id, i.label, i.image.byte_len())
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }
    pub fn remove(&mut self, id: Option<u64>) {
        self.items.retain(|i| id.is_some_and(|n| i.id != n));
        self.pending = None;
        self.download = None;
        self.failed = false;
    }
    pub fn cancel(&mut self) {
        self.pending = None;
        self.download = None;
        self.failed = false;
    }
    pub fn failed(&mut self) {
        self.failed = true;
    }
    pub fn contains(&self, id: u64) -> bool {
        self.items.iter().any(|i| i.id == id)
    }
    pub fn finish(&mut self, agent: &RuntimeAgent, ready: Ready) -> Result<Action> {
        ensure!(
            Some(ready.epoch) == agent.image_epoch() && self.epoch == agent.image_epoch(),
            "session changed; attachment discarded"
        );
        let (_, policy) = agent
            .image_destination()
            .context("image destination unavailable")?;
        let total: usize = self
            .items
            .iter()
            .filter(|i| Some(i.id) != ready.replace)
            .map(|i| i.image.byte_len())
            .sum();
        ensure!(
            total + ready.image.byte_len() <= policy.max_total_bytes,
            "draft byte limit exceeded"
        );
        self.failed = false;
        if let Some(id) = ready.replace {
            let item = self
                .items
                .iter_mut()
                .find(|i| i.id == id)
                .context("attachment removed")?;
            item.image = ready.image;
            item.label = ready.label;
            return Ok(Action::Notice(self.list()));
        }
        ensure!(self.items.len() < policy.max_images, "too many images");
        let id = self.next;
        self.next += 1;
        self.items.push(Item {
            id,
            image: ready.image,
            label: ready.label,
        });
        Ok(Action::Insert(id))
    }
    pub fn reserved(line: &str) -> bool {
        matches!(
            line.split_whitespace().next(),
            Some(
                "/attach"
                    | "/replace"
                    | "/paste-image"
                    | "/attach-url"
                    | "/attachments"
                    | "/detach"
                    | "/compose"
                    | "/send"
                    | "/images"
                    | "/reuse"
                    | "/forget-images"
                    | "/allow-image"
                    | "/fetch-image"
                    | "/cancel-image"
            )
        )
    }
    pub fn command(&mut self, agent: &RuntimeAgent, line: &str) -> Result<Action> {
        if line.trim() == "/cancel-image" {
            self.cancel();
            return Ok(Action::Notice(
                "Cancelled; edit the draft or /detach all".into(),
            ));
        }
        ensure!(
            self.enabled,
            "image commands require an interactive terminal and enabled builtins"
        );
        self.sync(agent);
        let (cmd, arg) = line
            .trim()
            .split_once(char::is_whitespace)
            .unwrap_or((line.trim(), ""));
        let arg = arg.trim();

        if cmd == "/detach" {
            let id = if arg == "all" {
                None
            } else {
                let id = arg.parse()?;
                ensure!(self.contains(id), "unknown draft attachment");
                Some(id)
            };
            self.remove(id);
            return Ok(Action::Remove(id));
        }
        if cmd == "/forget-images" {
            agent.clear_session_images();
            self.sync(agent);
            return Ok(Action::Remove(None));
        }
        if cmd == "/attachments" {
            return Ok(Action::Notice(format!("{}\n{HELP}", self.list())));
        }
        if cmd == "/images" {
            let mut list = agent
                .session_images()
                .into_iter()
                .map(|i| {
                    format!(
                        "#{} image turn {} position {} {:?}{}",
                        i.id,
                        i.turn,
                        i.position,
                        i.dimensions,
                        if agent.image_expired(i) {
                            " expired; attach again"
                        } else {
                            ""
                        }
                    )
                })
                .collect::<Vec<_>>();
            for (i, (tool, call, _)) in agent.image_url_candidates().iter().enumerate() {
                list.push(format!(
                    "/attach-url tool:{} from {} call {}",
                    i + 1,
                    tool.escape_debug(),
                    call.escape_debug()
                ));
            }
            return Ok(Action::Notice(if list.is_empty() {
                "No retained images; attach again".into()
            } else {
                list.join("\n")
            }));
        }
        let (target, policy) = agent
            .image_destination()
            .context("images unavailable: check attachments.images, host and current model")?;
        let epoch = agent.image_epoch().context("images disabled")?;
        if cmd == "/allow-image" {
            let (mode, code) = arg
                .split_once(' ')
                .context("expected once|session and displayed code")?;
            ensure!(
                matches!(mode, "once" | "session")
                    && self.pending.as_ref().is_some_and(|(n, _)| n == code),
                "stale image decision"
            );
            self.pending.as_ref().unwrap().1.check(agent)?;
            self.approved = mode == "session";
            return Ok(Action::Send(self.pending.take().unwrap().1));
        }
        if cmd == "/fetch-image" {
            ensure!(
                self.download.as_ref().is_some_and(|(n, _)| n == arg),
                "stale download decision"
            );
            return Ok(Action::Acquire(self.download.take().unwrap().1));
        }
        ensure!(
            !self.waiting(),
            "confirm the pending request or /cancel-image"
        );
        match cmd {
            "/reuse" => {
                let id = arg.parse::<u64>()?;
                let info = agent
                    .session_images()
                    .into_iter()
                    .find(|i| i.id == id)
                    .context("image unavailable; attach again")?;
                if agent.persistent_images() {
                    ensure!(
                        self.items.len() < policy.max_images
                            && self.items.iter().map(|i| i.image.byte_len()).sum::<usize>()
                                + info.bytes
                                <= policy.max_total_bytes,
                        "draft limit exceeded"
                    );
                    return Ok(Action::Acquire(Box::new(Acquisition {
                        source: Source::Retained(Box::pin(agent.select_image_async(info)), id),
                        policy,
                        epoch,
                        replace: None,
                        limit: policy.max_bytes,
                        worker: self.worker.clone(),
                    })));
                }
                return self.finish(
                    agent,
                    Ready {
                        image: agent.select_image(info)?,
                        label: format!("retained #{id}"),
                        replace: None,
                        epoch,
                    },
                );
            }
            "/compose" => {
                let (text, positions) = compose(arg)?;
                return self.submit(agent, &text, Some(&positions));
            }
            "/send" => {
                ensure!(arg.is_empty(), "use /send without arguments");
                return self.submit(agent, "", None);
            }
            _ => {}
        }
        let (replace, path) = if cmd == "/replace" {
            let (id, path) = arg.split_once(' ').context("expected ID PATH")?;
            let id = id.parse()?;
            ensure!(self.contains(id), "invalid replacement");
            (Some(id), path.trim())
        } else {
            (None, arg)
        };
        ensure!(
            replace.is_some() || self.items.len() < policy.max_images,
            "too many images"
        );
        let used: usize = self
            .items
            .iter()
            .filter(|i| Some(i.id) != replace)
            .map(|i| i.image.byte_len())
            .sum();
        let limit = policy
            .max_bytes
            .min(policy.max_total_bytes.saturating_sub(used));
        ensure!(limit > 0, "draft byte limit reached");
        let acquire = |source| {
            Box::new(Acquisition {
                worker: self.worker.clone(),
                source,
                epoch,
                policy,
                replace,
                limit,
            })
        };
        match cmd {
            "/attach-url" => {
                let (raw, origin) = if let Some(index) = arg.strip_prefix("tool:") {
                    let index = index
                        .parse::<usize>()?
                        .checked_sub(1)
                        .context("unknown candidate")?;
                    let entries = agent.image_url_candidates();
                    let (tool, call, url) = entries.get(index).context("unknown candidate")?;
                    (
                        url.clone(),
                        format!("{} call {}", tool.escape_debug(), call.escape_debug()),
                    )
                } else {
                    (arg.to_string(), "user".into())
                };
                let url = url::Url::parse(&raw).context("invalid image address")?;
                ensure!(
                    url.scheme() == "https"
                        && url.port_or_known_default() == Some(443)
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.fragment().is_none()
                        && raw.len() <= 4096,
                    "expected a public HTTPS URL without credentials"
                );
                let host = url.host_str().context("missing host")?.to_owned();
                let code = challenge();
                self.download = Some((code.clone(), acquire(Source::Url(raw, host.clone()))));
                Ok(Action::Notice(format!(
                    "Fetch from https://{host} ({origin}, same host redirects only)? /fetch-image {code} or /cancel-image"
                )))
            }
            "/paste-image" => Ok(Action::Acquire(acquire(Source::Clipboard))),
            "/attach" | "/replace" => {
                let path = path
                    .strip_prefix('"')
                    .and_then(|p| p.strip_suffix('"'))
                    .unwrap_or(path);
                ensure!(
                    !path.is_empty(),
                    "expected a relative path under the CLI working directory"
                );
                Ok(Action::Acquire(acquire(Source::File(path.to_owned()))))
            }
            _ => bail!("unknown image command for {target}"),
        }
    }

    // Offsets refer to UTF-8 boundaries in the text projection, not rendered chip labels.
    pub fn submit(
        &mut self,
        agent: &RuntimeAgent,
        text: &str,
        positions: Option<&[(usize, u64)]>,
    ) -> Result<Action> {
        ensure!(
            !self.waiting(),
            "use the displayed decision or /cancel-image"
        );
        ensure!(
            !self.failed,
            "attachment failed: retry, remove it or /cancel-image"
        );
        if self.items.is_empty() && positions.is_none() && !text.trim().is_empty() {
            return Ok(Action::Send(text.to_owned().into()));
        }
        ensure!(
            self.has_items() && text.len() <= 65536,
            "empty or oversized image draft"
        );
        let (target, policy) = agent
            .image_destination()
            .context("image destination changed")?;
        let default;
        let positions = match positions {
            Some(v) => v,
            None => {
                default = self.items.iter().map(|i| (0, i.id)).collect::<Vec<_>>();
                &default
            }
        };
        ensure!(
            positions.len() <= policy.max_images
                && self
                    .items
                    .iter()
                    .all(|i| positions.iter().any(|(_, id)| *id == i.id)),
            "place every attachment or remove unused ones"
        );
        let mut start = 0;
        let mut input = TurnInput::new();
        let mut bytes = 0;
        for &(offset, id) in positions {
            let item = self
                .items
                .iter()
                .find(|i| i.id == id)
                .context("unknown attachment")?;
            bytes += item.image.byte_len();
            input = input
                .text(
                    text.get(start..offset)
                        .context("invalid attachment position")?,
                )
                .validated_image(item.image.clone())?;
            start = offset;
        }
        let input = agent.prepare_image_submission(
            input.text(&text[start..]),
            self.epoch.context("session changed")?,
        )?;
        let submission = Submission {
            text: text.to_owned(),
            input: Some(Box::new(input)),
            literal: true,
        };
        if self.approved {
            return Ok(Action::Send(submission));
        }
        let code = challenge();
        self.pending = Some((code.clone(), submission));
        Ok(Action::Notice(format!(
            "Send {} original(s), {bytes} B incl. metadata to {target}? Retention: {:?}. Retries/tool follow-ups may resend and incur charges. /allow-image once {code} or /allow-image session {code} or /cancel-image",
            positions.len(),
            policy.retention
        )))
    }
}

fn compose(source: &str) -> Result<(String, Vec<(usize, u64)>)> {
    let mut text = String::new();
    let mut positions = vec![];
    let mut rest = source;
    while let Some((before, tail)) = rest.split_once("@image:") {
        text.push_str(before);
        let n = tail.bytes().take_while(u8::is_ascii_digit).count();
        ensure!(
            n > 0 && positions.len() < ImagePolicy::default().max_images,
            "invalid image reference"
        );
        positions.push((text.len(), tail[..n].parse()?));
        rest = &tail[n..];
    }
    text.push_str(rest);
    Ok((text, positions))
}

pub(crate) fn suggestion(agent: &RuntimeAgent, answer: &str) -> Option<String> {
    if agent.image_epoch().is_none() || answer.len() > 1024 {
        return None;
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Proposal {
        request_image_reference: Vec<u64>,
    }
    let ids = serde_json::from_str::<Proposal>(answer)
        .ok()?
        .request_image_reference;
    let live = agent.available_images();
    Some(match ids.as_slice() {
        [id] if live.iter().any(|i| i.id == *id) => format!(
            "Use previous image #{id}? /reuse {id} adds it to the next draft only; ignore to decline."
        ),
        _ if live.is_empty() => "Original unavailable; attach again.".into(),
        _ => "Choose an available original with /images and /reuse ID.".into(),
    })
}

impl Acquisition {
    pub async fn run(self) -> Result<Ready> {
        let Self {
            source,
            limit,
            epoch,
            policy,
            replace,
            worker,
        } = self;
        // Dropping a blocking task's join handle does not stop decoding. Hold the permit in the worker.
        let mut permit = worker.acquire_owned().await?;
        let (bytes, mime, label) = match source {
            Source::File(path) => {
                let (result, guard) =
                    tokio::task::spawn_blocking(move || (read_local(&path, limit), permit)).await?;
                permit = guard;
                result?
            }
            Source::Retained(read, id) => {
                return Ok(Ready {
                    image: read.await?,
                    replace,
                    epoch,
                    label: format!("retained #{id}"),
                });
            }
            Source::Clipboard => (clipboard(limit).await?, "image/png", "clipboard".into()),
            Source::Url(raw, host) => {
                let (mime, body) = WebFetchTool::new()
                    .acquire_image(&raw, &host, limit)
                    .await
                    .map_err(anyhow::Error::msg)?;
                (body, mime, host)
            }
        };
        let image = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            ValidatedImage::new(bytes, policy)
        })
        .await??;
        ensure!(
            image.mime_type() == mime,
            "declared image type does not match bytes"
        );
        Ok(Ready {
            image,
            replace,
            epoch,
            label,
        })
    }
}

// Walk from an open directory, never check a pathname and subsequently reopen it by name.
#[cfg(unix)]
fn open_file(path: &Path) -> Result<std::fs::File> {
    use rustix::fs::{Mode, OFlags, openat};
    let mut file = std::fs::File::open(".")?;
    let mut parts = path.components().peekable();
    while let Some(component) = parts.next() {
        let std::path::Component::Normal(name) = component else {
            bail!("use a relative path without parent traversal")
        };
        let mut flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        if parts.peek().is_some() {
            flags |= OFlags::DIRECTORY;
        }
        file = openat(&file, name, flags, Mode::empty())?.into();
    }
    Ok(file)
}

#[cfg(windows)]
fn open_file(path: &Path) -> Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    ensure!(
        path.components().count() == 1
            && matches!(
                path.components().next(),
                Some(std::path::Component::Normal(_))
            )
            && !path.to_string_lossy().contains(':'),
        "choose a file directly in the working directory"
    );
    Ok(std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x00200000)
        .open(path)?)
}

#[cfg(not(any(unix, windows)))]
fn open_file(_: &Path) -> Result<std::fs::File> {
    bail!("bounded file access unavailable")
}

fn read_local(raw: &str, limit: usize) -> Result<(Vec<u8>, &'static str, String)> {
    let path = Path::new(raw).strip_prefix(".").unwrap_or(Path::new(raw));
    let mime = match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        _ => bail!("choose a PNG or JPEG file"),
    };
    let file = open_file(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= limit as u64,
        "expected a bounded regular file"
    );
    let mut bytes = vec![];
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= limit, "image exceeds limit");
    Ok((
        bytes,
        mime,
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .escape_debug()
            .take(80)
            .collect(),
    ))
}

// Request encoded PNG only: generic decoded-pixel APIs can allocate before their caller checks size.
#[cfg(target_os = "linux")]
async fn clipboard(limit: usize) -> Result<Vec<u8>> {
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;
    let (program, args): (&str, &[&str]) = if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        (
            "/usr/bin/wl-paste",
            &["--no-newline", "--type", "image/png"],
        )
    } else {
        (
            "/usr/bin/xclip",
            &["-selection", "clipboard", "-t", "image/png", "-o"],
        )
    };
    let mut command = tokio::process::Command::new(program);
    command.env_clear();
    for key in [
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "XAUTHORITY",
        "HOME",
    ] {
        if let Some(v) = std::env::var_os(key) {
            command.env(key, v);
        }
    }
    let mut child = command
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("PNG clipboard unavailable; use /attach")?;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let mut bytes = vec![];
        child
            .stdout
            .take()
            .context("clipboard unavailable")?
            .take(limit as u64 + 1)
            .read_to_end(&mut bytes)
            .await?;
        ensure!(
            bytes.len() <= limit && child.wait().await?.success(),
            "PNG clipboard failed or too large"
        );
        Ok(bytes)
    })
    .await
    .context("clipboard timeout")?
}
#[cfg(not(target_os = "linux"))]
async fn clipboard(_: usize) -> Result<Vec<u8>> {
    bail!("PNG clipboard unavailable; use /attach")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn pending_image_cannot_follow_session_replacement() {
        let agent = ai_agents::AgentBuilder::new()
            .system_prompt("test")
            .llm(std::sync::Arc::new(
                ai_agents::UnifiedLLMProvider::from_spec_config(
                    ai_agents::ProviderType::OpenAI,
                    "fixture",
                    Some("fixture".into()),
                    Some("http://127.0.0.1:1/v1".into()),
                    ai_agents::llm::LLMConfig::default(),
                )
                .unwrap(),
            ))
            .allow_image_input("default", ImagePolicy::default())
            .build()
            .unwrap();
        let mut draft = Draft::new(false);
        assert!(draft.command(&agent, "/attach secret.png").is_err());
        draft.enabled = true;
        draft.sync(&agent);
        let Action::Notice(prompt) = draft
            .command(
                &agent,
                "/attach-url https://example.org/picture.png?private=hide",
            )
            .unwrap()
        else {
            panic!()
        };
        assert!(!prompt.contains("private"));
        assert!(draft.command(&agent, "/fetch-image stale").is_err());
        draft.cancel();
        let epoch = agent.image_epoch().unwrap();
        let mut data = std::io::Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(2, 3)
            .write_to(&mut data, image::ImageFormat::Png)
            .unwrap();
        let ready = Ready {
            image: ValidatedImage::new(data.into_inner(), ImagePolicy::default()).unwrap(),
            replace: None,
            epoch,
            label: "old".into(),
        };
        agent.reset().await.unwrap();
        draft.sync(&agent);
        assert!(draft.finish(&agent, ready).is_err());
        assert!(!draft.has_items());
    }
    #[test]
    fn compose_uses_utf8_offsets_and_never_resolves_paths() {
        let (text, positions) = compose("전@image:2후@image:1@image:1").unwrap();
        assert_eq!(text, "전후");
        assert_eq!(positions, [(3, 2), (6, 1), (6, 1)]);
        assert!(compose("@image:oops").is_err());
        assert!(read_local("../outside.png", 10).is_err());
        assert!(read_local("/outside.png", 10).is_err());
        assert!(read_local("arbitrary.txt", 10).is_err());
    }
}
