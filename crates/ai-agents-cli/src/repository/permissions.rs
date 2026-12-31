//! A grant belongs to one live repository frontend, never to a saved conversation or a tool name.
use super::*;
use ai_agents::{RuntimeAgent, tool_security::ToolSecurityEngine};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};
use uuid::Uuid;

// Policy descriptions are borrowed by Tool. Pin one operator policy for the host lifetime;
// a replacement file requires a fresh host rather than silently changing the effective environment.
#[derive(Default)]
pub(super) struct Binding {
    policy: OnceLock<local::Policy>,
    active: AtomicBool,
    startup: bool,
}

impl Binding {
    pub(super) fn new(policy: Option<local::Policy>) -> Self {
        let startup = policy.is_some();
        Self {
            policy: policy.map(OnceLock::from).unwrap_or_default(),
            active: AtomicBool::new(startup),
            startup,
        }
    }
    pub(super) fn as_ref(&self) -> Option<&local::Policy> {
        if self.active.load(Ordering::Acquire) {
            self.policy.get()
        } else {
            None
        }
    }
    pub(super) fn is_some(&self) -> bool {
        self.as_ref().is_some()
    }
    pub(super) fn is_none(&self) -> bool {
        !self.is_some()
    }
}

pub(crate) struct Controller {
    pub(super) state: Arc<State>,
    pub(super) initial: ToolSecurityEngine,
    pub(super) cargo: Option<PathBuf>,
    pub(super) yaml: String,
}

impl Controller {
    // The frontend owns the only root input path. Never switch protocols while a task can still use one.
    fn switch(
        &self,
        agent: &RuntimeAgent,
        policy: Option<local::Policy>,
        p: &mut Permissions,
    ) -> anyhow::Result<()> {
        let state = &self.state;
        let on = policy.is_some();
        let owner = p
            .owner
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("unbound session"))?;
        let toolchain = self
            .cargo
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restricted command binding unavailable"))?;
        let (security, runner): (_, Arc<dyn CommandRunner>) = if let Some(policy) = policy {
            let prepared = declaration(&self.yaml, &state.root, Some(&policy))
                .map_err(|_| anyhow::anyhow!("incompatible local policy"))?;
            let engine = ToolSecurityEngine::try_new(prepared.spec().tool_security.clone())?
                .with_reviewed_workspace_argv();
            if let Some(old) = state.local.policy.get() {
                anyhow::ensure!(
                    old.same_source(&policy),
                    "operator policy changed; restart required"
                );
            } else {
                state
                    .local
                    .policy
                    .set(policy)
                    .map_err(|_| anyhow::anyhow!("concurrent policy change"))?;
            }
            (engine, Arc::new(local::LocalRunner(state.clone())))
        } else {
            (
                self.initial.clone(),
                Arc::new(command::CargoRunner {
                    root: state.root.clone(),
                    toolchain: toolchain.clone(),
                    state: state.clone(),
                }),
            )
        };
        let watch = Watch::for_workspace(&state.root, on)?;
        anyhow::ensure!(
            !on || state
                .local
                .policy
                .get()
                .is_some_and(local::Policy::is_current),
            "operator policy changed"
        );
        owner.3 = agent
            .runtime_control()
            .replace_host_security(owner.3, security)?;
        agent.set_command_runner(runner);
        state.local.active.store(on, Ordering::Release);
        *state.watch.lock().unwrap() = Some(watch);
        state.tested.lock().unwrap().clear();
        state.review.lock().unwrap().take();
        Ok(())
    }

    // A downgrade first closes admission. A busy foreground keeps its original verifier until idle.
    pub(crate) fn sync(&self, agent: &RuntimeAgent) -> anyhow::Result<()> {
        let info = agent.session_info();
        let mut p = self.state.permissions.lock().unwrap();
        p.bind((
            info.id,
            info.generation,
            agent.actor_id(),
            agent.runtime_control().version(),
        ));
        if p.mode != Mode::Full && self.state.local.is_some() && !self.state.local.startup {
            self.switch(agent, None, &mut p)?;
        }
        Ok(())
    }
}

const MAX_GRANTS: usize = 64;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    #[default]
    Ask,
    Remember,
    Full,
}

// Environment, tool and runner are fixed for a binding. Rebinding invalidates the whole set.
#[derive(PartialEq, Eq)]
struct Command {
    argv: Vec<String>,
    cwd: PathBuf,
}

impl Command {
    fn exact(root: &Path, args: &Value) -> Option<Self> {
        if args.get("command").is_some() || args.get("env").is_some() {
            return None;
        }
        let argv: Vec<String> = serde_json::from_value(args.get("argv")?.clone()).ok()?;
        let cwd = PathBuf::from(args.get("cwd")?.as_str()?);
        if argv.first().is_none_or(String::is_empty)
            || argv.iter().any(|v| v.contains('\0'))
            || !cwd.starts_with(root)
            || !cwd.is_dir()
            || cwd.canonicalize().ok()? != cwd
        {
            return None;
        }
        Some(Self { argv, cwd })
    }
}

#[derive(Default)]
pub(super) struct Permissions {
    owner: Option<(Uuid, u64, Option<String>, u64)>,
    mode: Mode,
    grants: BTreeMap<Uuid, Command>,
    // An old decision stays invalid even if the operator immediately selects the same mode again.
    epoch: Uuid,
}

impl Permissions {
    fn bind(&mut self, owner: (Uuid, u64, Option<String>, u64)) -> bool {
        if self.owner.as_ref() == Some(&owner) {
            return false;
        }
        self.change(Mode::Ask);
        self.owner = Some(owner);
        true
    }

    fn change(&mut self, mode: Mode) {
        self.epoch = Uuid::new_v4();
        self.grants.clear();
        self.mode = mode;
    }

    fn revoke(&mut self, id: Uuid) -> bool {
        if self.grants.remove(&id).is_none() {
            return false;
        }
        self.epoch = Uuid::new_v4();
        true
    }

    fn remember(&mut self, command: Command) -> bool {
        if self.mode != Mode::Remember || self.owner.is_none() {
            return false;
        }
        if self.grants.values().any(|v| v == &command) {
            return true;
        }
        if self.grants.len() == MAX_GRANTS {
            return false;
        }
        self.grants.insert(Uuid::new_v4(), command);
        true
    }

    fn decision(&self, root: &Path, tool: &str, args: &Value) -> Option<&'static str> {
        self.owner.as_ref()?;
        match (self.mode, tool) {
            (Mode::Full, "command" | "file_edit" | "file_write") => Some("full_access"),
            (Mode::Remember, "command") => {
                let key = Command::exact(root, args)?;
                self.grants
                    .values()
                    .any(|v| v == &key)
                    .then_some("remembered_command")
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn permission_policy_is_pinned_and_inactive_after_downgrade() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("work");
        fs::create_dir(&root).unwrap();
        let path = dir.path().join("operator");
        fs::write(&path, "{}").unwrap();
        let binding = Binding::new(Some(local::Policy::load(&path, &root).unwrap()));
        assert!(binding.as_ref().unwrap().is_current());
        fs::rename(&path, dir.path().join("old")).unwrap();
        fs::write(&path, "{}").unwrap();
        let next = local::Policy::load(&path, &root).unwrap();
        assert!(!binding.as_ref().unwrap().same_source(&next));
        assert!(!binding.as_ref().unwrap().is_current());
        binding.active.store(false, Ordering::Release);
        assert!(binding.is_none());
    }
    use super::*;

    #[test]
    fn permission_key_is_not_a_display_string_or_a_source_version() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path();
        let sub = root.join("src");
        fs::create_dir(&sub).unwrap();
        let a = json!({"argv":["check", "a b"], "cwd":root});
        let b = json!({"argv":["check", "a", "b"], "cwd":root});
        let mut p = Permissions::default();
        let owner = (Uuid::new_v4(), 1, None, 1);
        p.bind(owner.clone());
        assert!(!p.remember(Command::exact(root, &a).unwrap()));
        p.change(Mode::Remember);
        assert!(p.remember(Command::exact(root, &a).unwrap()));
        fs::write(sub.join("input"), "changed").unwrap();
        assert!(p.decision(root, "command", &a).is_some());
        assert!(p.decision(root, "file_edit", &a).is_none());
        for other in [
            b.clone(),
            json!({"argv":a["argv"],"cwd":sub}),
            json!({"argv":a["argv"],"cwd":root,"env":{}}),
            json!({"command":"check a b","cwd":root}),
        ] {
            assert!(p.decision(root, "command", &other).is_none());
        }
        let id = *p.grants.keys().next().unwrap();
        assert!(p.remember(Command::exact(root, &b).unwrap()));
        let epoch = p.epoch;
        assert!(p.revoke(id));
        assert_ne!(epoch, p.epoch);
        assert!(p.decision(root, "command", &a).is_none());
        assert!(p.decision(root, "command", &b).is_some());
        p.change(Mode::Full);
        assert!(p.decision(root, "file_write", &a).is_some());
        assert!(p.decision(root, "ask_user", &a).is_none());
        p.bind((owner.0, 2, None, 1));
        assert_eq!(p.mode, Mode::Ask);
        p.change(Mode::Remember);
        assert!(p.grants.is_empty());
    }
}
