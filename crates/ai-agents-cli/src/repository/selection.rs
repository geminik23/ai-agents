//! Repository-owned selection for the existing task instruction pipeline.
use super::*;
use ai_agents::context::{ContextProvider, ScopedInstructionFiles};
use ai_agents::tool_security::ToolSecurityEngine;
use ai_agents::tools::PathPolicyBinding;

pub(super) const SOURCE: &str = "workspace_instructions";
const NAME: &str = "AGENTS.md";
const MAX_TARGETS: usize = 32;

pub(super) struct Selection {
    pub targets: Vec<PathBuf>,
    focus: Mutex<Option<PathBuf>>,
    security: ToolSecurityEngine,
}

fn unavailable() -> ai_agents::AgentError {
    ai_agents::AgentError::Config("selected workspace file is unavailable or blocked".into())
}

impl Selection {
    // Selection is supplied by the operator. A recipe alone cannot enroll files or change the selected root.
    pub async fn prepare(
        spec: &ai_agents::spec::AgentSpec,
        root: &Path,
        targets: Vec<PathBuf>,
    ) -> ai_agents::Result<Option<Self>> {
        let instructions = matches!(
            spec.context.get(SOURCE),
            Some(ContextSource::Instructions {name}) if name==SOURCE
        );
        if targets.is_empty() && !instructions {
            return Ok(None);
        }
        if targets.is_empty() || targets.len() > MAX_TARGETS || !instructions {
            return Err(ai_agents::AgentError::Config(
                "workspace instructions require 1 to 32 --workspace-target files and a matching declaration".into()));
        }
        if !spec.tools.iter().flatten().any(|t| t.name() == "file_read") {
            return Err(ai_agents::AgentError::Config(
                "workspace instructions require file_read".into(),
            ));
        }
        let mut files = Vec::new();
        for relative in targets {
            if relative.as_os_str().is_empty()
                || !tree::visible(&relative)
                || relative.components().count() > 128
                || relative.as_os_str().as_encoded_bytes().len() > 4096
            {
                return Err(unavailable());
            }
            let path = root.join(relative);
            if !files.contains(&path) {
                files.push(path);
            }
        }
        let selection = Self {
            focus: Mutex::new(files.first().cloned()),
            targets: files,
            security: ToolSecurityEngine::try_new(spec.tool_security.clone())?,
        };
        // Validate the scope without reading instruction text, starting a provider or granting a tool call.
        for target in &selection.targets {
            selection.check_file(root, target).await?;
            selection.check_ancestors(root, target).await?;
        }
        Ok(Some(selection))
    }

    pub fn begin(&self) {
        *self.focus.lock().unwrap() = self.targets.first().cloned();
    }

    // A read outside the selection drops the old focus instead of carrying sibling rules to the next request.
    pub fn read(&self, path: &Path) {
        *self.focus.lock().unwrap() = self.targets.iter().find(|t| t.as_path() == path).cloned();
    }

    async fn check_file(&self, root: &Path, path: &Path) -> ai_agents::Result<()> {
        if !tree::discoverable(root, path)
            || path.is_dir()
            || !self
                .security
                .validate_tool_execution_with_bindings(
                    "file_read",
                    &json!({"path":path}),
                    &ToolPolicyBindings {
                        path_fields: vec![PathPolicyBinding::read("path")],
                        ..Default::default()
                    },
                )
                .await?
                .is_allowed()
        {
            return Err(unavailable());
        }
        Ok(())
    }

    async fn check_ancestors(&self, root: &Path, path: &Path) -> ai_agents::Result<()> {
        for parent in path
            .ancestors()
            .skip(1)
            .take_while(|dir| dir.starts_with(root))
        {
            self.check_file(root, &parent.join(NAME)).await?;
        }
        Ok(())
    }
}

#[async_trait]
impl ContextProvider for State {
    fn task_instruction_safe(&self) -> bool {
        true
    }

    // Supply fresh advisory text only when the existing task driver prepares a new request.
    // Never refresh the host watch here: doing so could revive stale approvals or test receipts.
    async fn get(&self, key: &str, _: &Value) -> ai_agents::Result<Value> {
        let selection = self.selection.as_ref().ok_or_else(unavailable)?;
        let focus = selection.focus.lock().unwrap().clone();
        let Some(target) = focus else {
            return Ok(json!(""));
        };
        let version = self.current().ok_or_else(unavailable)?;
        selection.check_file(&self.root, &target).await?;
        selection.check_ancestors(&self.root, &target).await?;
        let relative = target.strip_prefix(&self.root).map_err(|_| unavailable())?;
        let source =
            ScopedInstructionFiles::new(&self.root, &[relative.to_owned()], &[NAME.into()])?;
        let rules = source.get(key, &Value::Null).await?;
        if self.current().as_ref() != Some(&version)
            || selection.focus.lock().unwrap().as_ref() != Some(&target)
        {
            return Err(unavailable());
        }
        Ok(Value::String(format!(
            "Selected repository file {}\n{}",
            json!(relative),
            rules.as_str().ok_or_else(unavailable)?
        )))
    }
}
