//! Linux repository investigation bindings for a trusted embedded host.
use super::*;
use ai_agents::autonomy::{IndependentWorkHost, WorkId, WorkOperation, WorkPhase, WorkStatus};
use ai_agents::tools::ToolExecutionRecord;

// A foreground command grant is never a reason to install its implementation in this registry.
pub(super) fn reader(id: &str) -> bool {
    matches!(id, "grep" | "glob" | "file_read" | "file_list") || changes::TOOLS.contains(&id)
}

/// Bounded, local observations from actual tool records, not a copy of the source or a model's assertions.
#[derive(Clone, Default)]
pub struct InvestigationEvidence {
    pub target_revision: String,
    pub reads: Vec<(String, PathBuf)>,
    pub lines: Vec<(PathBuf, u64, u64)>,
    pub incomplete: bool,
}

#[derive(Default)]
struct Observations {
    by_attempt: Mutex<Option<(WorkId, u64, InvestigationEvidence)>>,
    #[cfg(test)]
    after_read: Mutex<Option<tests::ReadBarrier>>,
}

impl InvestigationEvidence {
    // Retain locations only. A partially observed page cannot establish that no other matches exist.
    fn observe(&mut self, record: &ToolExecutionRecord) {
        let id = record.canonical_id.as_str();
        if !reader(id)
            || !record.executed
            || !record.success
            || record.output_truncated
            || self.reads.len() >= 128
        {
            self.incomplete = true;
            return;
        }
        let Some(path) = record.executed_arguments["path"]
            .as_str()
            .map(PathBuf::from)
        else {
            self.incomplete = true;
            return;
        };
        let Ok(value) = serde_json::from_str::<Value>(&record.output) else {
            self.incomplete = true;
            return;
        };
        self.reads.push((id.into(), path.clone()));
        self.incomplete |= value["truncated"] == true || value["scan_complete"] == false;
        if id == "file_read" {
            if let (Some(start), Some(end)) =
                (value["start_line"].as_u64(), value["end_line"].as_u64())
                && start > 0
                && end >= start
                && self.lines.len() < 256
            {
                self.lines.push((path, start, end));
            } else {
                self.incomplete = true;
            }
        } else if id == "grep" {
            for row in value["matches"].as_array().into_iter().flatten() {
                if self.lines.len() >= 256 {
                    self.incomplete = true;
                    break;
                }
                if let (Some(file), Some(line)) = (row["path"].as_str(), row["line"].as_u64()) {
                    self.lines.push((PathBuf::from(file), line, line));
                } else {
                    self.incomplete = true;
                }
            }
        }
    }
}

#[async_trait]
impl ai_agents::AgentHooks for Observations {
    fn task_providers(&self) -> Option<Vec<Arc<dyn ai_agents::LLMProvider>>> {
        Some(vec![])
    }
    async fn on_tool_execution_record(&self, record: &ToolExecutionRecord) {
        let Some(status) = IndependentWorkHost::current_work() else {
            return;
        };
        {
            let mut slot = self.by_attempt.lock().unwrap();
            if slot
                .as_ref()
                .is_none_or(|(id, n, _)| *id != status.id || *n != status.attempt)
            {
                *slot = Some((status.id, status.attempt, InvestigationEvidence::default()));
            }
            if let Some((_, _, observed)) = slot.as_mut() {
                observed.observe(record);
            }
        }
        // Hold only the selected test worker after evidence capture, never the observation lock.
        #[cfg(test)]
        if record.executed
            && record.success
            && matches!(record.canonical_id.as_str(), "file_read" | "grep")
        {
            let gate = self.after_read.lock().unwrap().take();
            if let Some(gate) = gate {
                let _ = gate.entered.send(status);
                let _ = gate.release.await;
            }
        }
    }
}

/// A single dedicated repository binding. Keep this handle to inspect evidence and revoke disclosure.
/// Empty targets authorize the visible workspace; nonempty targets allow only those relative files.
/// Use a trusted, externally controlled root. File watches detect changes but cannot sandbox external writers.
pub struct Investigation<'host> {
    host: &'host IndependentWorkHost,
    agent: Arc<ai_agents::RuntimeAgent>,
    state: Arc<State>,
    observations: Arc<Observations>,
    readers: BTreeMap<String, ToolPolicyBindings>,
    security: ai_agents::tool_security::ToolSecurityEngine,
}

impl<'host> Investigation<'host> {
    /// Build from a separate restricted repository declaration and an explicitly supplied provider.
    /// No provider request is made by preparation. Selected comparison baselines can read local files.
    pub async fn prepare(
        host: &'host IndependentWorkHost,
        yaml: &str,
        workspace: &Path,
        targets: Vec<PathBuf>,
        provider: Arc<dyn ai_agents::LLMProvider>,
    ) -> Result<Self> {
        let root = workspace.canonicalize()?;
        if !root.is_dir() || root.parent().is_none() {
            return Err("expected a trusted workspace below filesystem root".into());
        }
        let prepared = declaration(yaml, &root, None)?;
        let spec = prepared.spec();
        let grants = spec
            .tools
            .iter()
            .flatten()
            .map(|t| t.name())
            .collect::<std::collections::BTreeSet<_>>();
        if grants.is_empty()
            || grants.iter().any(|id| !reader(id))
            || prepared.output_policy().enabled
            || spec.memory.is_compacting()
        {
            return Err("use a read-only investigation declaration".into());
        }
        let selection = selection::Selection::prepare_for(spec, &root, targets, true).await?;
        if selection.as_ref().is_some_and(|s| s.instructions) {
            return Err("investigations do not forward workspace instructions".into());
        }
        let state = Arc::new(State {
            selection,
            local: Default::default(),
            permissions: Default::default(),
            root,
            watch: Default::default(),
            review: Default::default(),
            results: None,
            tested: Default::default(),
            awaiting_validation: Default::default(),
        });
        let git = grants.contains("git_status") || grants.contains("git_diff");
        *state.watch.lock().unwrap() = Some(if git {
            Watch::for_comparison(&state.root)?
        } else {
            Watch::for_workspace(&state.root, false)?
        });
        let registry = build_workspace_tools(&state, &grants, true)?;
        let readers = grants
            .into_iter()
            .map(|id| {
                let tool = registry.get(id).ok_or("missing investigation reader")?;
                Ok((id.to_owned(), tool.policy_bindings()))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let security =
            ai_agents::tool_security::ToolSecurityEngine::try_new(spec.tool_security.clone())?;
        let observations = Arc::new(Observations::default());
        let agent = host
            .worker_builder(AgentBuilder::from_prepared_spec(prepared))
            .tools(registry)
            .hooks(observations.clone())
            .llm(provider)
            .auto_configure_features()?
            .tool_security(security.clone())
            .task_interaction_delivery(true)
            .build_task_host()
            .await?;
        let version = state.revision()?;
        if let Some(selection) = &state.selection {
            selection.begin(&state.root);
        }
        if state.current() != Some(version) {
            return Err("workspace changed during preparation".into());
        }
        Ok(Self {
            host,
            agent: Arc::new(agent),
            state,
            observations,
            readers,
            security,
        })
    }

    /// Run one declared reader without a model call. Paths in the arguments must be absolute.
    pub fn lookup(&self, key: &str, tool: &str, arguments: Value) -> ai_agents::Result<WorkId> {
        let bindings = self
            .readers
            .get(tool)
            .ok_or_else(|| ai_agents::AgentError::Config("reader not granted".into()))?;
        // Bind the same effective limits the executor will apply. A later change must still fail exact admission.
        let arguments = self
            .security
            .prepare_tool_arguments_with_bindings(tool, &arguments, bindings);
        self.host.submit(
            key,
            WorkOperation::Read {
                agent: self.agent.clone(),
                tool: tool.into(),
                arguments,
            },
            self.state.clone(),
        )
    }

    /// Run a configured task. Authorized source excerpts may reach the supplied model and incur charges.
    pub fn investigate(&self, key: &str, objective: String) -> ai_agents::Result<WorkId> {
        self.host.submit(
            key,
            WorkOperation::Task {
                runner: self.agent.task_runner()?,
                objective,
            },
            self.state.clone(),
        )
    }

    /// Return only current terminal observations. A response without a successful read is insufficient.
    pub fn evidence(&self, status: WorkStatus) -> ai_agents::Result<InvestigationEvidence> {
        let missing = || ai_agents::AgentError::Config("no current investigation evidence".into());
        if !matches!(status.phase, WorkPhase::Finished(_)) || status.correction_pending {
            return Err(missing());
        }
        let mut evidence = self
            .observations
            .by_attempt
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(id, n, e)| *id == status.id && *n == status.attempt && !e.reads.is_empty())
            .map(|(_, _, e)| e.clone())
            .ok_or_else(missing)?;
        evidence.target_revision = self.host.target_revision(status)?;
        Ok(evidence)
    }

    /// Supply a bounded host projection for the exact investigation. The recipient must still authorize disclosure.
    /// No path, excerpt, model response or search argument is included in this summary.
    pub fn reporter(&self) -> impl Fn(WorkStatus) -> Option<String> + Send + Sync + 'static {
        let observations = self.observations.clone();
        let state = self.state.clone();
        let version = state.current();
        move |work| {
            if !matches!(work.phase, WorkPhase::Finished(_))
                || version.is_none()
                || state.current() != version
            {
                return None;
            }
            let slot = observations.by_attempt.lock().ok()?;
            let (id, attempt, evidence) = slot.as_ref()?;
            if *id != work.id || *attempt != work.attempt || evidence.reads.is_empty() {
                return None;
            }
            let coverage = if evidence.incomplete {
                "partial coverage"
            } else {
                "observed ranges only"
            };
            Some(format!(
                "Repository reads: {}; line ranges: {} ({coverage})",
                evidence.reads.len(),
                evidence.lines.len()
            ))
        }
    }

    // The CLI binds exactly one selected target. Report only observed locations, never matching text or model prose.
    pub(super) fn locations(
        &self,
    ) -> impl Fn(WorkStatus) -> Option<String> + Send + Sync + 'static + use<> {
        let observations = self.observations.clone();
        let state = self.state.clone();
        let version = state.observed();
        move |work| {
            if !matches!(
                work.phase,
                WorkPhase::Finished(ai_agents::autonomy::TaskRunStatus::Completed)
            ) || version.is_none()
                || state.observed() != version
            {
                return None;
            }
            let target = state.selection.as_ref()?.targets.first()?;
            let slot = observations.by_attempt.lock().ok()?;
            let (id, attempt, facts) = slot.as_ref()?;
            if (*id, *attempt) != (work.id, work.attempt)
                || facts.reads.is_empty()
                || facts.reads.iter().any(|(_, p)| p != target)
            {
                return None;
            }
            // Single-file grep reports its basename. Only accept that exact projection after checking
            // every executed input against this one absolute target, never by suffix or across files.
            let name = Path::new(target.file_name()?);
            let lines = facts
                .lines
                .iter()
                .filter(|(p, _, _)| p == target || p == name)
                .take(8)
                .map(|(_, a, b)| {
                    if a == b {
                        a.to_string()
                    } else {
                        format!("{a}-{b}")
                    }
                })
                .collect::<Vec<_>>();
            let coverage = if facts.incomplete || facts.lines.len() > lines.len() {
                "partial coverage"
            } else {
                "observed ranges only"
            };
            let ranges = if lines.is_empty() {
                "none observed".into()
            } else {
                lines.join(", ")
            };
            Some(format!(
                "{} reads; lines {ranges} ({coverage})",
                facts.reads.len()
            ))
        }
    }

    // Retain the worker's guard without creating a cycle through the independent host.
    pub(super) fn revoker(&self) -> impl Fn() + Send + Sync + 'static + use<> {
        let state = self.state.clone();
        move || {
            state.watch.lock().unwrap().take();
        }
    }

    /// Irreversibly invalidate this binding for new calls and result disclosure. Cancel separately to drain.
    pub fn revoke(&self) {
        self.state.watch.lock().unwrap().take();
    }
}

#[cfg(test)]
#[path = "explore_tests.rs"]
mod tests;
