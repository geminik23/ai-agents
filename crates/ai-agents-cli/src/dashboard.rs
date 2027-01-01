//! Local observations only. Selection never identifies a controller, prompt or delivery recipient.
use crate::session::FrontendSession;
use ai_agents::{RuntimeAgent, TaskHostDetails, TaskRunDisplay};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};

type Scope = (uuid::Uuid, u64, Option<String>);
type Row = (TaskRunDisplay, Option<TaskHostDetails>);
#[derive(Default)]
struct History {
    scope: Option<Scope>,
    runs: BTreeMap<String, Row>,
}

pub(crate) struct Dashboard {
    agent: Weak<RuntimeAgent>,
    history: Mutex<History>,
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
            history.scope = scope;
        }
        history
    }
    pub(crate) fn record(&self, display: TaskRunDisplay, details: Option<TaskHostDetails>) -> bool {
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
        runs.insert(id, (display, details));
        first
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
            .filter_map(|row| {
                #[cfg(target_os = "linux")]
                if let Some(desk) = &self.desk {
                    return Some((format!("#{}", desk.upgrade()?.number(row.work.id)?), row));
                }
                Some((format!("{:?}", row.work.id), row))
            })
            .collect()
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
        let runs = &history.runs;
        let first = runs.keys().next().or_else(|| workers.keys().next());
        let first = first.cloned();
        let key = selected.or(first.as_deref());
        let row = key.and_then(|k| runs.get(k)).cloned();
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
        if let Some((view, details)) = row {
            task_lines(&mut lines, &view, details.as_ref());
        } else if let Some(id) = key {
            if let Some(item) = workers.get(id) {
                let w = item.work;
                lines.push(format!(
                    "Independent {id} revision {}: {:?} | read-only | attempt {}",
                    w.revision, w.phase, w.attempt
                ));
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
        lines.extend(summary);
        if self.scope() != Some(scope) {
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
fn task_lines(
    lines: &mut Vec<String>,
    display: &TaskRunDisplay,
    details: Option<&TaskHostDetails>,
) {
    let s = &display.summary;
    let c = &display.counters;
    let l = &display.limits;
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
    if let Some(details) = details.filter(|d| d.revision == s.revision) {
        lines.extend(
            details
                .lines
                .iter()
                .map(|line| line.chars().filter(|c| !c.is_control()).collect()),
        );
        if details.truncated {
            lines.push("[local details truncated; exact result unchanged]".into());
        }
    }
}
