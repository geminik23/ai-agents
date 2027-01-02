//! Local observations only. Selection never identifies a controller, prompt or delivery recipient.
use crate::session::FrontendSession;
use ai_agents::{RuntimeAgent, TaskHostDetails, TaskRunDisplay};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};

use ai_agents::observability::{ObservabilityCursor, ProviderUsage};
type Scope = (uuid::Uuid, u64, Option<String>);

#[derive(Clone, Copy, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Warnings {
    tokens: Option<u64>,
    micro_usd: Option<u64>,
}

impl Warnings {
    pub(crate) fn read(spec: &ai_agents::spec::AgentSpec) -> anyhow::Result<Self> {
        let Some(value) = spec
            .metadata
            .as_ref()
            .and_then(|m| m.get("cli"))
            .and_then(|m| m.get("usage_warning"))
        else {
            return Ok(Self::default());
        };
        let setting: Self = serde_json::from_value(value.clone()).map_err(|_| {
            anyhow::anyhow!("metadata.cli.usage_warning expects unsigned tokens or micro_usd")
        })?;
        anyhow::ensure!(
            spec.observability.enabled && (setting.tokens.is_some() || setting.micro_usd.is_some()),
            "metadata.cli.usage_warning requires observability.enabled and a threshold"
        );
        Ok(setting)
    }
}

#[derive(Default)]
struct Usage {
    window: String,
    workers: Vec<String>,
    lines: Vec<String>,
    by_id: BTreeMap<String, Vec<String>>,
}

fn usage_lines(title: &str, usage: ProviderUsage) -> Vec<String> {
    let p = &usage.provider;
    let n = |v: Option<u64>| v.map_or_else(|| "?".into(), |v| v.to_string());
    let usd = |v: Option<f64>| v.map_or_else(|| "?".into(), |v| format!("{v:.8}"));
    let mut lines = vec![format!(
        "{title} observed window{}: provider calls {} | HTTP attempts {} known, {} calls unknown | simulated {}",
        if usage.observations_incomplete {
            " (incomplete)"
        } else {
            ""
        },
        p.calls,
        p.known_http_attempts,
        p.unknown_attempt_calls,
        usage.simulation.calls
    )];
    if p.calls > 0 {
        lines.push(format!(
            "Reported input/output {}/{} | estimated {}/{} | missing calls {} | mixed {}",
            n(p.reported_input_tokens),
            n(p.reported_output_tokens),
            n(p.estimated_input_tokens),
            n(p.estimated_output_tokens),
            p.missing,
            p.mixed
        ));
        lines.push(format!(
            "Subsets: cached {} ({} calls), creation {} ({}), reasoning {} ({})",
            n(p.cached_input.tokens),
            p.cached_input.calls,
            n(p.cache_creation_input.tokens),
            p.cache_creation_input.calls,
            n(p.reasoning_output.tokens),
            p.reasoning_output.calls
        ));
        lines.push(format!(
            "USD estimate {} | known component subtotal {} (overlap) | unpriced {}/{}{}",
            usd(p.estimated_usd),
            usd(p.subtotal_usd),
            p.unpriced,
            p.calls,
            if p.partial || usage.observations_incomplete {
                " | partial; not a bill"
            } else {
                ""
            }
        ));
    }
    lines
}
type Row = (TaskRunDisplay, Option<(u64, TaskHostDetails)>);
#[derive(Default)]
struct History {
    scope: Option<Scope>,
    window: String,
    runs: BTreeMap<String, Row>,
    retained: Option<(usize, u32)>,
    timeline: std::collections::VecDeque<(String, u64, ai_agents::TaskRunStatus)>,
}

pub(crate) struct Dashboard {
    agent: Weak<RuntimeAgent>,
    history: Mutex<History>,
    since: Option<ObservabilityCursor>,
    usage: Mutex<Usage>,
    warnings: Warnings,
    delivery: Option<Weak<ai_agents::autonomy::DeliverySession>>,
    #[cfg(target_os = "linux")]
    permissions: Option<Weak<crate::repository::permissions::Controller>>,
    #[cfg(target_os = "linux")]
    desk: Option<Weak<crate::repository::investigations::Desk>>,
}

// Queued output may outlive the terminal or a reset. Do not queue private text or keep a host alive.
pub(crate) struct Request {
    source: Weak<Dashboard>,
    scope: Scope,
    selection: Option<String>,
}
impl Request {
    pub(crate) fn refresh(&self) {
        if let Some(board) = self.source.upgrade() {
            board.refresh_usage();
        }
    }
    pub(crate) fn text(self) -> Option<String> {
        let source = self.source.upgrade()?;
        if source.scope()? != self.scope {
            return None;
        }
        let lines = source.lines(self.selection.as_deref());
        (source.scope()? == self.scope).then(|| format!("{}\n", lines.join("\n")))
    }
}

pub(crate) fn command(line: &str) -> Option<Option<&str>> {
    if line == "/task dashboard" {
        return Some(None);
    }
    line.strip_prefix("/task dashboard ")
        .map(|s| Some(s.trim()))
}

impl Dashboard {
    pub(crate) fn new(agent: &Arc<RuntimeAgent>, io: Option<&FrontendSession>) -> Arc<Self> {
        Arc::new(Self {
            agent: Arc::downgrade(agent),
            history: Mutex::default(),
            since: agent.observability().map(|manager| manager.event_cursor()),
            usage: Mutex::default(),
            warnings: io.map(|io| io.usage_warning).unwrap_or_default(),
            delivery: io.and_then(|i| i.delivery.as_ref()).map(Arc::downgrade),
            #[cfg(target_os = "linux")]
            permissions: io.and_then(|i| i.permissions.as_ref()).map(Arc::downgrade),
            #[cfg(target_os = "linux")]
            desk: io
                .and_then(|i| i.investigations.as_ref())
                .map(Arc::downgrade),
        })
    }
    fn scope(&self) -> Option<Scope> {
        let agent = self.agent.upgrade()?;
        let info = agent.inspection_session().ok()?;
        Some((info.id, info.generation, agent.actor_id()))
    }
    pub(crate) fn request(self: &Arc<Self>, line: &str) -> Option<Request> {
        Some(Request {
            source: Arc::downgrade(self),
            selection: command(line)?.map(str::to_owned),
            scope: self.scope()?,
        })
    }
    fn history(&self) -> std::sync::MutexGuard<'_, History> {
        let scope = self.scope();
        let mut history = self.history.lock().unwrap();
        if history.scope != scope {
            history.runs.clear();
            history.retained = None;
            history.timeline.clear();
            history.window = uuid::Uuid::new_v4().to_string();
            history.scope = scope;
        }
        history
    }
    pub(crate) fn record(
        &self,
        display: TaskRunDisplay,
        details: Option<(u64, TaskHostDetails)>,
    ) -> bool {
        let mut history = self.history();
        if !history
            .scope
            .as_ref()
            .is_some_and(|s| s.2 == display.summary.actor_id)
        {
            return false;
        }
        let runs = &mut history.runs;
        let id = display.summary.key.run_id.clone();
        if let Some((prior, _)) = runs.get(&id) {
            if prior.summary.revision > display.summary.revision {
                return false;
            }
        } else if runs.len() >= 1024 {
            let Some(old) = runs
                .iter()
                .find(|(_, (r, _))| r.summary.status.is_terminal())
                .map(|(k, _)| k.clone())
            else {
                return false;
            };
            runs.remove(&old);
        }
        let first = runs.is_empty();
        let observation = (id.clone(), display.summary.revision, display.summary.status);
        runs.insert(id, (display, details));
        if history.timeline.back() != Some(&observation) {
            history.timeline.push_back(observation);
            if history.timeline.len() > 128 {
                history.timeline.pop_front();
            }
        }
        first
    }
    pub(crate) fn retained(&self, reading: Option<(usize, u32)>) {
        self.history().retained = reading;
    }
    pub(crate) fn run(&self, id: &str) -> Option<TaskRunDisplay> {
        self.history().runs.get(id).map(|r| r.0.clone())
    }
    pub(crate) fn list(&self) -> Vec<String> {
        self.history()
            .runs
            .values()
            .map(|(v, _)| {
                format!(
                    "{} revision {}: {:?}",
                    v.summary.key.run_id, v.summary.revision, v.summary.status
                )
            })
            .collect()
    }
    fn workers(&self) -> BTreeMap<String, ai_agents::autonomy::WorkObservation> {
        let Some(session) = self.delivery.as_ref().and_then(Weak::upgrade) else {
            return BTreeMap::new();
        };
        session
            .observations()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|row| self.work_label(row.work.id).map(|id| (id, row)))
            .collect()
    }
    fn work_label(&self, id: ai_agents::autonomy::WorkId) -> Option<String> {
        #[cfg(target_os = "linux")]
        if let Some(desk) = &self.desk {
            return Some(format!("#{}", desk.upgrade()?.number(id)?));
        }
        Some(format!("work:{}", id.observation_id()))
    }

    pub(crate) fn window(&self) -> Option<String> {
        self.since.map(|_| self.history().window.clone())
    }

    // Aggregate outside the draw/driver path. Retain only numeric summaries. Never advance
    // the runner's cursor or equate a shared collector with a conversation or a selected job.
    pub(crate) fn refresh_usage(&self) {
        let Some(cursor) = self.since else { return };
        let Some(manager) = self.agent.upgrade().and_then(|a| a.observability()) else {
            return;
        };
        let window = self.history().window.clone();
        let workers: Vec<_> = self
            .workers()
            .values()
            .map(|w| w.usage_scope.to_string())
            .collect();
        let (_, events, complete) = manager.checkpoint_since(cursor);
        let incomplete = !complete || !manager.config().latency.track_llm;
        let mut selected = BTreeMap::<String, Vec<_>>::new();
        let mut all = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for event in &events {
            if !matches!(
                event.event_type,
                ai_agents::observability::EventType::LlmCall { .. }
            ) {
                continue;
            }
            let id = if let Some(id) = event.dimensions.get("independent_work") {
                if !workers.contains(id) {
                    continue;
                }
                Some(format!("worker:{id}"))
            } else if event.dimensions.get("runtime.usage_scope") == Some(&window) {
                event
                    .dimensions
                    .get("task_run")
                    .map(|id| format!("run:{id}"))
            } else {
                continue;
            };
            if !seen.insert(&event.span_id) {
                continue;
            }
            all.push(event);
            if let Some(key) = id {
                selected.entry(key).or_default().push(event);
            }
        }
        let by_id = selected
            .into_iter()
            .map(|(key, events)| {
                (
                    key,
                    usage_lines("Selected", ProviderUsage::from_events(events, incomplete)),
                )
            })
            .collect();
        let total = ProviderUsage::from_events(all, incomplete);
        let warnings = total.warnings(self.warnings.tokens, self.warnings.micro_usd);
        let mut lines = usage_lines("Conversation", total);
        if warnings.tokens {
            lines.push(
                "Usage warning: conversation token threshold reached (observed window)".into(),
            );
        }
        if warnings.cost {
            lines.push("Usage warning: conversation cost threshold reached (estimate)".into());
        }
        if warnings.incomplete
            && (self.warnings.tokens.is_some() || self.warnings.micro_usd.is_some())
        {
            lines.push("Warning coverage incomplete; no headroom guarantee".into());
        }
        *self.usage.lock().unwrap() = Usage {
            window,
            workers,
            by_id,
            lines,
        };
    }

    pub(crate) fn keys(&self) -> Vec<String> {
        let mut keys: Vec<_> = self.history().runs.keys().cloned().collect();
        keys.extend(self.workers().into_keys());
        keys
    }
    pub(crate) fn lines(&self, selected: Option<&str>) -> Vec<String> {
        let unavailable = || vec!["Dashboard unavailable".into()];
        let Some(agent) = self.agent.upgrade() else {
            return unavailable();
        };
        let Some(scope) = self.scope() else {
            return unavailable();
        };
        let info = agent.session_info();
        let mut lines = vec![format!(
            "Conversation {} generation {} | storage bound: {} | retained messages: {}",
            info.id, info.generation, info.storage_bound, info.message_count
        )];
        #[cfg(target_os = "linux")]
        if let Some(controller) = self.permissions.as_ref().and_then(Weak::upgrade) {
            lines.push(controller.status());
        }
        let workers = self.workers();
        let history = self.history();
        if let Some((messages, estimate)) = history.retained {
            lines.push(format!("Last idle retained estimate: ~{estimate} tokens ({messages} messages); not provider usage"));
        }
        let runs = &history.runs;
        let first = runs.keys().next().or_else(|| workers.keys().next());
        let first = first.cloned();
        let key = selected.or(first.as_deref());
        let row = key.and_then(|k| runs.get(k)).cloned();
        let timeline: Vec<_> = history
            .timeline
            .iter()
            .filter(|(id, _, _)| Some(id.as_str()) == key && row.is_some())
            .map(|(_, revision, status)| format!("Observed revision {revision}: {status:?}"))
            .collect();
        let mut summary = Vec::new();
        for (id, (v, _)) in runs {
            summary.push(format!(
                "{} {id} {:?} {:?}",
                if Some(id.as_str()) == key { ">" } else { " " },
                v.summary.status,
                v.pending_kind
            ));
        }
        drop(history);
        for (id, w) in &workers {
            summary.push(format!(
                "{} {id} independent {:?}",
                if Some(id.as_str()) == key { ">" } else { " " },
                w.work.phase
            ));
        }
        lines.push(format!(
            "Task views: {} | observed in this conversation",
            summary.len()
        ));
        let mut local = Vec::new();
        let mut output_goal = None;
        if let Some((view, details)) = row {
            task_lines(&mut lines, &view);
            if let Some((goal, detail)) =
                details.filter(|(_, d)| d.revision == view.summary.revision)
            {
                #[cfg(target_os = "linux")]
                if let Some(controller) = self.permissions.as_ref().and_then(Weak::upgrade)
                    && let Some(text) = controller.assessment(&view.summary.key.run_id, goal)
                {
                    lines.push(text);
                }
                output_goal = Some((view.summary.key.run_id.clone(), goal));
                local.extend(
                    detail
                        .lines
                        .iter()
                        .map(|line| line.chars().filter(|c| !c.is_control()).collect::<String>()),
                );
                if detail.truncated {
                    local.push("[local details truncated; exact result unchanged]".into());
                }
            }
        } else if let Some(id) = key {
            if let Some(item) = workers.get(id) {
                let w = item.work;
                lines.push(format!(
                    "Independent {id} revision {}: {:?} | read-only | attempt {}",
                    w.revision, w.phase, w.attempt
                ));
                if let Some(kind) = item.pending {
                    lines.push(format!("Waiting for {kind:?}"));
                }
                if let Some(ms) = item.active_millis {
                    lines.push(format!(
                        "Last acknowledged active time: {ms} ms | task expiry: {:?}",
                        item.expires_at
                    ));
                }
                if item.goal_revision > 0 || w.objective_revision > 0 {
                    lines
                        .push("Previous goal superseded; earlier success does not transfer".into());
                }
                lines.push(format!(
                    "Goal {} | objective revision {} | correction pending: {} missed: {}",
                    item.goal_revision,
                    w.objective_revision,
                    w.correction_pending,
                    w.correction_missed
                ));
                lines.push(format!(
                    "Delivery: {:?} | report: {:?} | disclosure expires in {}s",
                    item.receipt,
                    item.includes_report,
                    item.remaining.as_secs()
                ));
            } else {
                lines.push("Selection unavailable".into());
            }
        } else {
            lines.push("No observed tasks. Ordinary chat stays ordinary.".into());
        }
        if let Some(b) = self
            .delivery
            .as_ref()
            .and_then(Weak::upgrade)
            .and_then(|d| d.observed_budget())
        {
            #[cfg(target_os = "linux")]
            let limits = self
                .desk
                .as_ref()
                .and_then(Weak::upgrade)
                .map(|d| d.limits());
            #[cfg(not(target_os = "linux"))]
            let limits: Option<[u64; 3]> = None;
            let admission = |n: u64, i: usize| match limits.map(|l| l[i]) {
                Some(max) => format!("{n}/{max}{}", if n >= max { " (limit)" } else { "" }),
                None => n.to_string(),
            };
            lines.push(format!(
                "Shared admissions incl. outstanding: models {} tools {} commands {}",
                admission(b.llm_calls, 0),
                admission(b.tool_calls, 1),
                admission(b.command_calls, 2)
            ));
            for (name, left) in [("wall", b.remaining_wall), ("active", b.remaining_active)] {
                if let Some(left) = left {
                    lines.push(format!(
                        "Shared {name} left: {:.1}s{}",
                        left.as_secs_f64(),
                        if left.is_zero() { " (limit)" } else { "" }
                    ));
                }
            }
            lines.push(match b.remaining_micro_usd {
                Some(left)=>format!("Shared micro-USD: reserved {} settled {} uncertain {} ({} calls) remaining {left}",b.reserved_micro_usd,b.settled_micro_usd,b.uncertain_micro_usd,b.uncertain_calls),
                None=>"Shared monetary cap: not configured (not a bill)".into(),
            });
        }
        if let Some(window) = self.window() {
            let usage = self.usage.lock().unwrap();
            if usage.window == window
                && usage
                    .workers
                    .iter()
                    .cloned()
                    .eq(workers.values().map(|w| w.usage_scope.to_string()))
            {
                lines.extend(usage.lines.iter().cloned());
                if let Some(id) =
                    key.filter(|id| workers.contains_key(*id) || self.run(id).is_some())
                {
                    let label = workers.get(id).map_or_else(
                        || format!("run:{id}"),
                        |w| format!("worker:{}", w.usage_scope),
                    );
                    if let Some(detail) = usage.by_id.get(&label) {
                        lines.extend(detail.iter().cloned());
                    } else {
                        lines.push("Selected provider usage: no attributed observation".into());
                    }
                }
            } else {
                lines.push("Usage: awaiting current observations".into());
            }
        } else {
            lines.push("Provider usage: not configured".into());
        }
        if !agent.tool_output_policy().enabled {
            lines.push("Tool output retention: not configured".into());
        } else if key.is_none() || output_goal.is_some() {
            let selected = output_goal
                .as_ref()
                .map(|(run, goal)| (run.as_str(), *goal));
            match agent.output_inventory(selected) {
                Some((available,expired,incomplete)) => lines.push(format!("Output sources available: {available} | expired markers: {expired} | incomplete capture observed: {incomplete}")),
                None => lines.push("Output sources: unavailable or revoked".into()),
            }
        }
        if let Some(p) = agent.last_request_pressure() {
            let provider = p
                .provider_limit
                .map_or_else(|| "unknown".into(), |n| n.to_string());
            let percent = p.after as f64 * 100.0 / f64::from(p.effective_limit);
            lines.push(format!("Last prepared input: ~{} -> ~{} / {} tokens ({percent:.1}%) | configured {} provider {provider}", p.before,p.after,p.effective_limit,p.configured_limit));
            let applied = if p.summarized_messages == 0 {
                "not applied".into()
            } else {
                format!("{} messages summarized", p.summarized_messages)
            };
            lines.push(format!(
                "Request compaction: {applied} | pressure {} at {}% | count trigger {}",
                p.pressure, p.trigger_percent, p.count_due
            ));
        } else {
            lines.push("Request pressure: not measured".into());
        }
        lines.extend(summary);
        lines.extend(local);
        lines.extend(timeline);
        // Never keep even a count derived from a withdrawn row. Recheck after formatting,
        // including when the work ID survived an attempt change or output backpressure.
        let current = self.workers();
        if self.scope() != Some(scope)
            || workers
                .iter()
                .any(|(id, row)| !current.get(id).is_some_and(|new| row.same_projection(new)))
        {
            return unavailable();
        }
        lines
    }
}

fn count(used: u64, limit: Option<u32>) -> String {
    format!(
        "{used}/{}",
        limit.map_or_else(|| "unlimited".into(), |v| v.to_string())
    )
}
fn task_lines(lines: &mut Vec<String>, display: &TaskRunDisplay) {
    let s = &display.summary;
    let c = &display.counters;
    let l = &display.limits;
    if let Some(max) = l.max_micro_usd {
        lines.push(format!(
            "Task charged allowance: {}/{max} micro-USD (not an invoice)",
            c.charged_micro_usd
        ));
    }
    lines.push(format!(
        "Run {} revision {}: {:?} | cancel requested: {}",
        s.key.run_id, s.revision, s.status, s.cancel_requested
    ));
    lines.push(format!(
        "Pending: {:?} | retained locally: {} | restoration review: {:?}",
        display.pending_kind, display.locally_retained, display.restoration_review_required
    ));
    lines.push(format!(
        "Active observed: {} ms / {} s | wall expiry: {}",
        display.clocks.active_millis,
        l.max_active_time_seconds
            .map_or_else(|| "unlimited".into(), |v| v.to_string()),
        display
            .clocks
            .expires_at
            .map_or_else(|| "unlimited".into(), |v| v.to_rfc3339())
    ));
    lines.push(format!(
        "Cumulative: {} turns; {} LLM; {} tools; {} commands",
        count(c.turns, l.max_turns),
        count(c.llm_attempts, l.max_llm_calls),
        count(c.tool_attempts, l.max_tool_calls),
        count(c.command_attempts, l.max_command_calls)
    ));
    lines.push(format!(
        "Last gate: {:?} (historical cycle {:?}, objective revision {:?})",
        display.last_gate, display.last_gate_cycle, display.last_gate_objective_revision
    ));
}
