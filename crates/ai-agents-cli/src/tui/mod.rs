//! Bounded terminal presentation and shared foreground hosting have independent lifetimes.

pub mod app;
mod commands;
mod composer;
pub mod event;
mod host;
pub mod log_layer;
pub mod palette;
pub mod theme;
pub mod widgets;

use self::{
    app::{App, UpdateResult},
    event::AppMessage,
    log_layer::TuiLogLayer,
    palette::resolve_theme,
};
use crate::{
    repl::CliReplConfig,
    session::{Endpoint, FrontendSession, Input, Output},
};
use ai_agents::RuntimeAgent;
use ai_agents::autonomy::{DeliveryAttempt, DeliveryNotice, DeliverySession};
use anyhow::{Context, Result};
use crossterm::{
    event::{Event, EventStream},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use futures::StreamExt;
use ratatui::{Terminal, backend::CrosstermBackend};
use std::{io, sync::Arc, time::Duration};
use tokio::sync::mpsc;
use tracing_subscriber::layer::SubscriberExt;

/// Restores terminal state even when partial setup or drawing fails; this is not task cleanup acknowledgement.
struct TerminalGuard {
    bracketed: bool,
}
impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        if self.bracketed {
            let _ = execute!(io::stdout(), crossterm::event::DisableBracketedPaste);
        }
        let _ = execute!(io::stdout(), LeaveAlternateScreen, crossterm::cursor::Show);
    }
}

/// Hosts an already configured runtime; ordinary approval handlers remain the embedding caller's responsibility.
/// The CLI uses checked preparation and a bounded bridge before entering this function's presentation loop.
pub async fn run_tui(
    agent: RuntimeAgent,
    config: CliReplConfig,
    theme_name: Option<String>,
) -> Result<()> {
    let (session, input, output) = FrontendSession::embedded();
    agent.set_question_handler(Some(session.bridge()));
    run_prepared(agent, config, theme_name, session, input, output).await
}

/// Polls the original shared foreground driver through shutdown rather than dropping work when a screen closes.
pub(crate) async fn run_prepared(
    agent: RuntimeAgent,
    config: CliReplConfig,
    theme_name: Option<String>,
    session: FrontendSession,
    input: mpsc::Sender<Input>,
    output: mpsc::Receiver<Output>,
) -> Result<()> {
    run_prepared_shared(
        Arc::new(agent),
        config,
        theme_name,
        session,
        input,
        output,
        None,
    )
    .await
}

/// Host the original live conversation with idle notifications, not a restored task or a second input reader.
/// As with run_tui, the embedding host supplies approval handling and retains responsibility for its workers.
pub async fn run_tui_with_delivery(
    agent: Arc<RuntimeAgent>,
    config: CliReplConfig,
    theme_name: Option<String>,
    delivery: DeliverySession,
) -> Result<()> {
    anyhow::ensure!(delivery.belongs_to(&agent), "different delivery host");
    let (mut session, input, output) = FrontendSession::embedded();
    agent.set_question_handler(Some(session.bridge()));
    let delivery = Arc::new(delivery);
    session.delivery = Some(delivery.clone());
    render_session(
        agent,
        config,
        theme_name,
        (session, input, output),
        None,
        Some(&delivery),
    )
    .await
}

type Transport = (FrontendSession, mpsc::Sender<Input>, mpsc::Receiver<Output>);

// Both initial and reconstructed runtimes enter the same renderer and terminal-restoration lifetime.
pub(crate) async fn run_prepared_shared(
    agent: Arc<RuntimeAgent>,
    config: CliReplConfig,
    theme_name: Option<String>,
    session: FrontendSession,
    input: mpsc::Sender<Input>,
    output: mpsc::Receiver<Output>,
    restored: Option<crate::session::RestoredTask>,
) -> Result<()> {
    let delivery = session.delivery.clone();
    render_session(
        agent,
        config,
        theme_name,
        (session, input, output),
        restored,
        delivery.as_deref(),
    )
    .await
}

// Keep the overlay out of chat history, task selection and modal state. Redraw only while authorized.
struct Overlay {
    attempt: DeliveryAttempt,
    text: String,
    until: std::time::Instant,
    displayed: bool,
}

impl Overlay {
    fn draw(&self, frame: &mut ratatui::Frame) -> bool {
        let area = frame.area();
        let width = usize::from(area.width);
        if width < 4 || area.height < 6 {
            return false;
        }
        let mut lines = vec![String::new()];
        let mut used = 0;
        for ch in self.text.chars() {
            let size = ratatui::text::Span::raw(ch.to_string()).width();
            if used + size > width {
                lines.push(String::new());
                used = 0;
            }
            lines.last_mut().unwrap().push(ch);
            used += size;
        }
        let fits = lines.len() <= usize::from(area.height - 5);
        if !fits {
            lines = vec!["Resize to view result".into()];
        }
        let block = ratatui::layout::Rect::new(area.x, area.y + 1, area.width, lines.len() as u16);
        frame.render_widget(ratatui::widgets::Clear, block);
        frame.render_widget(ratatui::widgets::Paragraph::new(lines.join("\n")), block);
        fits
    }
}

// One bounded projection per admitted result. A clipped report stays eligible on resize without
// preventing a shorter one from being displayed first.
fn draw_notices(frame: &mut ratatui::Frame, overlays: &mut [Overlay]) -> bool {
    if let Some(index) = overlays.iter().position(|o| o.draw(frame)) {
        overlays.swap(0, index);
        true
    } else {
        false
    }
}

async fn render_session(
    agent: Arc<RuntimeAgent>,
    config: CliReplConfig,
    theme_name: Option<String>,
    (mut session, input, mut output): Transport,
    restored: Option<crate::session::RestoredTask>,
    delivery: Option<&DeliverySession>,
) -> Result<()> {
    let (tx, mut rx) = mpsc::channel::<AppMessage>(32);
    let log_level = std::env::var("RUST_LOG")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(tracing::Level::WARN);
    let subscriber = tracing_subscriber::registry().with(TuiLogLayer::new(tx.clone(), log_level));
    let _ = tracing::subscriber::set_global_default(subscriber);
    enable_raw_mode().context("failed to enable raw mode")?;
    let bracketed = agent.image_epoch().is_some();
    #[cfg(target_os = "linux")]
    let bracketed = bracketed || session.permissions.is_some();
    let terminal_guard = TerminalGuard { bracketed };
    execute!(io::stdout(), EnterAlternateScreen).context("failed to enter alternate screen")?;
    if terminal_guard.bracketed {
        execute!(io::stdout(), crossterm::event::EnableBracketedPaste)?;
    }
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    terminal.clear()?;
    let name = theme_name.unwrap_or_else(|| "dark".into());
    let theme = resolve_theme(&name).unwrap_or_else(|| resolve_theme("dark").unwrap());
    let mut app = App::new(agent.clone(), config.clone(), tx, theme, name);
    #[cfg(target_os = "linux")]
    {
        app.permissions.clone_from(&session.permissions);
        app.repository_host = session.repository_host;
    }
    app.dashboard = crate::dashboard::Dashboard::new(&agent, Some(&session));
    session.dashboard = Some(app.dashboard.clone());
    app.attach_host(input.clone());
    let (endpoint, endpoint_rx) = tokio::sync::watch::channel(Endpoint::Open);
    session.set_endpoint(endpoint_rx);
    let mut driver = Box::pin(async move {
        match restored {
            Some(restored) => host::run_with_startup(session, agent, config, Some(restored)).await,
            None => host::run(session, agent, config).await,
        }
    });
    let mut reader = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    let mut stopping = false;
    let mut output_open = true;
    let mut input_open = true;
    let mut draw_error = None;
    let mut incoming: Option<DeliveryNotice> = None;
    let mut usage_refresh: Option<tokio::task::JoinHandle<()>> = None;
    let mut sample = tokio::time::interval(Duration::from_millis(500));
    sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut overlays = Vec::<Overlay>::new();
    loop {
        if !stopping {
            app.refresh_memory().await;
        }
        let idle = !stopping && input_open && app.accepts_notice();
        let mut painted = false;
        // Acquire output before authorization, not between constructing and flushing a private frame.
        let stdout = delivery.filter(|_| idle).map(|_| io::stdout().lock());
        if draw_error.is_none()
            && let Err(error) = terminal.draw(|frame| {
                app.render(frame);
                if let Some(session) = delivery {
                    // A busy foreground is a deferral, not a stale result. Revalidate before the next draw.
                    if !idle {
                        return;
                    }
                    overlays.retain(|o| {
                        (!o.displayed || o.until > std::time::Instant::now())
                            && session.visible(o.attempt)
                    });
                    if let Some(notice) = incoming.take()
                        && let Ok((attempt, text)) = session.present(notice)
                    {
                        overlays.push(Overlay {
                            attempt,
                            text,
                            until: std::time::Instant::now(),
                            displayed: false,
                        });
                    }
                    painted = draw_notices(frame, &mut overlays);
                }
            })
        {
            draw_error = Some(error);
            stopping = true;
            // A broken renderer is confirmed endpoint loss; close delivery without pretending its work is settled.
            output.close();
            let _ = endpoint.send(Endpoint::Shutdown);
        }
        drop(stdout);
        if painted
            && draw_error.is_none()
            && let (Some(session), Some(o)) = (delivery, overlays.first_mut())
            && !o.displayed
        {
            o.displayed = session.displayed(o.attempt).is_ok();
            o.until = std::time::Instant::now() + Duration::from_secs(6);
            if !o.displayed {
                overlays.remove(0);
            }
        }
        tokio::select! {
            Ok(notice) = async {delivery.unwrap().wait().await}, if delivery.is_some() && idle && !overlays.iter().any(|o| o.displayed) && incoming.is_none() => {incoming=Some(notice);}
            _=sample.tick(), if !stopping && app.dashboard_visible() && usage_refresh.as_ref().is_none_or(|job|job.is_finished()) => {
                let board = app.dashboard.clone();
                usage_refresh = Some(tokio::task::spawn_blocking(move || board.refresh_usage()));
            }
            result=&mut driver => {
                // The original driver has returned an actual result or protected error; drain its bounded suffix first.
                while let Ok(event)=output.try_recv() {app.host_output(event);}
                if let Some(error)=draw_error {return Err(error.into());}
                result?;
                return Ok(());
            }
            event=output.recv(), if output_open => {
                match event {Some(event)=>app.host_output(event),None=>output_open=false}
            }
            event=reader.next(), if input_open => {
                match event {
                    Some(Ok(Event::Key(key))) if key.kind != crossterm::event::KeyEventKind::Release && !(key.kind == crossterm::event::KeyEventKind::Repeat && key.modifiers.contains(crossterm::event::KeyModifiers::CONTROL) && key.code == crossterm::event::KeyCode::Char('c')) => {
                        if app.update(AppMessage::Key(key)).await==UpdateResult::Quit {
                            if stopping { anyhow::bail!("forced exit: task cleanup is unconfirmed; inspect ownership before recovery"); }
                            stopping=true;
                            let _=endpoint.send(Endpoint::Shutdown);
                        }
                    }
                    Some(Ok(Event::Paste(text))) => app.paste(text),
                    Some(Ok(Event::Resize(w,h))) => {app.update(AppMessage::Resize(w,h)).await;}
                    Some(Err(_)) | None => { input_open=false;let _=endpoint.send(Endpoint::Closed); }
                    _=>{}
                }
            }
            Some(output)=app.commands.next(), if !app.commands.is_empty() => {app.finish_command(output);}
            Some(message)=rx.recv() => {app.update(message).await;}
            _=tick.tick() => {app.update(AppMessage::Tick).await;}
        }
    }
}
