//! A storage decision is not a model/tool approval. Keep it local to the interactive frontend.
use crate::repl::{SaveScope, parse_save_load_args};
use ai_agents::{ImageSaveChoice, ImageSaveReview, RuntimeAgent};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, io::IsTerminal, sync::Arc};

type Target = (Arc<RuntimeAgent>, ImageSaveReview);
struct Pending {
    code: String,
    name: String,
    main: Target,
    children: Option<BTreeMap<String, Target>>,
    scope: SaveScope,
}
#[derive(Clone, Default)]
pub(crate) struct SaveDialog(Arc<tokio::sync::Mutex<Option<Pending>>>);
impl SaveDialog {
    pub(crate) fn pending(&self) -> bool {
        self.0.try_lock().map_or(true, |slot| slot.is_some())
    }

    pub async fn command(
        &self,
        agent: &Arc<RuntimeAgent>,
        input: &str,
        plain: bool,
    ) -> Result<String> {
        ensure!(
            std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
            "interactive storage confirmation required"
        );
        let mut pending = self.0.lock().await;
        let mut args = input.split_whitespace();
        if args.next() == Some("/save-confirm") {
            let decision = args.next();
            let code = args.next();
            let p = pending.take().context("no pending save")?;
            ensure!(
                code == Some(&p.code) && args.next().is_none(),
                "stale save decision"
            );
            let choice = match decision {
                Some("originals") => ImageSaveChoice::Originals,
                Some("text") => ImageSaveChoice::TextOnly,
                Some("cancel") => return Ok("Save cancelled".into()),
                _ => anyhow::bail!("expected originals, text or cancel"),
            };
            let current = Self::prepare(agent, p.scope, &p.name).await?;
            ensure!(
                Arc::ptr_eq(&current.main.0, &p.main.0)
                    && current.main.1 == p.main.1
                    && current.children.as_ref().map(|c| c.len())
                        == p.children.as_ref().map(|c| c.len()),
                "stale save review"
            );
            if let Some(children) = &current.children {
                for (id, (child, review)) in children {
                    ensure!(
                        p.children
                            .as_ref()
                            .and_then(|c| c.get(id))
                            .is_some_and(|(a, r)| Arc::ptr_eq(a, child) && r == review),
                        "child save scope changed"
                    );
                }
            }
            ensure!(
                choice == ImageSaveChoice::TextOnly
                    || !current.targets().any(|(_, r)| r.unavailable),
                "original unavailable; reattach or explicitly save text"
            );
            let (main, review) = current.main;
            if let Some(children) = current.children {
                let mut generations = BTreeMap::new();
                for (id, (child, r)) in children {
                    let g=child.save_reviewed_images(&r,choice).await.with_context(|| {
                        let saved=generations.keys().collect::<Vec<_>>();
                        format!("child {id} not confirmed; committed children: {saved:?}; parent not saved")
                    })?;
                    generations.insert(id, g);
                }
                let saved = generations.keys().cloned().collect::<Vec<_>>();
                main.save_image_parent(&review, choice, generations)
                    .await
                    .with_context(|| {
                        format!("parent not confirmed; committed children: {saved:?}")
                    })?;
            } else {
                main.save_reviewed_images(&review, choice).await?;
            }
            return Ok(format!("Saved session '{}'", p.name));
        }
        *pending = None;
        let (scope, name) = if plain {
            parse_save_load_args(input).context("invalid save scope")?
        } else {
            (
                SaveScope::SelfOnly,
                args.next().unwrap_or("default").to_owned(),
            )
        };
        let p = Self::prepare(agent, scope, &name).await?;
        let count = p.targets().map(|(_, r)| r.count()).sum::<usize>();
        let bytes = p.targets().map(|(_, r)| r.bytes).sum::<usize>();
        let target = match &p.scope {
            SaveScope::All => "parent + children".to_owned(),
            SaveScope::Agent(id) => format!("child {}", id.escape_debug()),
            SaveScope::SelfOnly => "self".to_owned(),
        };
        let mut message = format!("Save '{name}' ({target}): {count} originals, {bytes} B.");
        for (a, r) in p.targets() {
            if r.expired_count() > 0 {
                message.push_str(&format!(" {}: excluding {} expired original(s) and their placements; overwrite removes these links.", a.info().name.escape_debug(), r.expired_count()));
            }
            message.push_str(&format!(
                " {}: {}, up to {}s; {}{}",
                a.info().name.escape_debug(),
                a.image_store_label()?,
                r.ttl_seconds,
                if r.overwrites() {
                    format!("overwrite, {} old links; text removes links", r.replacing)
                } else {
                    "new".into()
                },
                if r.unavailable {
                    "; original unavailable, reattach or save text"
                } else {
                    ""
                }
            ));
        }
        message.push_str(&format!(
            "\n/save-confirm originals {} | /save-confirm text {} | /save-confirm cancel {}",
            p.code, p.code, p.code
        ));
        *pending = Some(p);
        Ok(message)
    }
    async fn prepare(agent: &Arc<RuntimeAgent>, scope: SaveScope, name: &str) -> Result<Pending> {
        let main = match &scope {
            SaveScope::Agent(id) => agent
                .spawner_registry()
                .and_then(|r| r.get(id))
                .context("child not registered")?,
            _ => agent.clone(),
        };
        if let SaveScope::Agent(id) = &scope {
            agent.check_image_child(id, &main)?;
        }
        let review = main.review_image_save(name).await?;
        let children = if matches!(scope, SaveScope::All) {
            let mut children = BTreeMap::new();
            let snapshot = main.save_state_full().await?;
            for entry in snapshot.spawned_agents.unwrap_or_default() {
                let child = main
                    .spawner_registry()
                    .and_then(|r| r.get(&entry.id))
                    .context("missing child")?;
                main.check_image_child(&entry.id, &child)?;
                let r = child.review_image_save(name).await?;
                children.insert(entry.id, (child, r));
            }
            Some(children)
        } else {
            None
        };
        Ok(Pending {
            code: uuid::Uuid::new_v4().simple().to_string()[..8].into(),
            scope,
            name: name.into(),
            main: (main, review),
            children,
        })
    }
}
impl Pending {
    fn targets(&self) -> impl Iterator<Item = &Target> {
        std::iter::once(&self.main).chain(self.children.iter().flat_map(|c| c.values()))
    }
}
