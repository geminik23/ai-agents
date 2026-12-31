//! A grant belongs to one live repository frontend, never to a saved conversation or a tool name.
use super::*;
use uuid::Uuid;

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
