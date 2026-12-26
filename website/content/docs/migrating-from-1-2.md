+++
title = "Migrating from 1.2 to 1.3"
weight = 62
template = "docs.html"
description = "Upgrade existing text agents, check retention and tool policies, and opt into image turns without granting unintended access."

[extra]
group = "upgrade"
lookup = [
  { anchor = "stored-data", terms = "upgrade sqlite|session expiry|cleanup grant|--allow-session-cleanup|/cleanup", note = "Check existing sessions and actor retention before enabling cleanup." },
  { anchor = "rust-hosts", terms = "runargs|image host migration|--attachment-store", note = "Keep text callers unchanged and register external stores explicitly." },
]
+++

**Text-only agents do not need an image policy, a new model or an attachment store.** Start with your existing YAML and a copy of your data. If you are still on 1.1.x, apply the [1.2 Rust and report changes](@/docs/migrating-from-1-1-2.md) first. The 1.2.0 source compatibility exception is not a new requirement for 1.3.

## Update the application

Keep your working source, manifests and lockfile together. Rust 1.94 remains the minimum for the libraries and CLI. For a candidate build use the [matching source checkout](@/docs/getting-started.md#option-3-from-source). For a registry upgrade, wait for all the framework crates you use to be available, then update them together. For example, to stay within the 1.3 series:

```toml
[dependencies]
ai-agents = "~1.3"
```

Keep your existing features. Review `cargo tree` and the lockfile diff, then build and test with `--locked`. In a terminal using the matching CLI, run these checks from the directory containing your agent:

```sh
ai-agents-cli --version
ai-agents-cli validate agent.yaml --explain-llms
```

Look for `1.3.x` and compare each declared role with the intended alias and model. This check makes no provider call. A standalone parent now checks its declared child files and delegation targets relative to its YAML. Fix missing files, stale IDs and conflicting persistence options rather than disabling validation. A custom host still owns its runtime bindings.

## Check behavior before going live

| If you use | What to verify |
| --- | --- |
| Multiple models | Check the [actual protocol and model](@/docs/providers.md#request-checks) for the primary and fallback. Local request checks do not confirm account access. Cohere and Phind remain legacy presets; there is no automatic switch. |
| Parallel tools | Use a positive limit when enabled and distinct explicit call IDs within a batch. Independent calls can start earlier as slots free up. Match results by ID, not completion order. Mixed batches remain serial. Review [tool safety](@/docs/yaml-reference.md#parallel-tools) before marking a custom tool safe. |
| CLI automation | Plain streaming now distinguishes requests and results by call ID. A request is not execution evidence. Use structured execution records rather than parsing terminal text. |
| Report consumers | The evaluation report still uses schema 3. With observability enabled, inspect [provider usage](@/docs/evaluation.md#observability-results) separately for agent and judge calls. Compare request and reported models, priced calls, missing usage and observed HTTP attempts. A zero display price does not satisfy a cost budget. |

## Stored data

**Review fact disclosure before sending a real request.** `category` mode now recognizes `user_preference` and `user_context` as well as their short aliases. Previously omitted facts may reach your model. An empty or omitted selection in this mode now injects none. Omitting the mode still selects `all`. A zero facts allocation falls back to the injection cap; use `on_demand` or disable `inject_in_context` to stop automatic injection. Check the actual prompt with synthetic facts in a fresh conversation.

**Check child sessions on a backup.** Ordinary child sessions saved by 1.2 already use encoded keys. Earlier builds such as 1.0.0-rc.16 wrote slash names like `worker/review`, which can also be ordinary session names. Unlike 1.2, the default child adapter no longer discovers or imports these rows. The original remains in place. Do not create a replacement under the same logical name until you know which record should be used. Use [verified legacy import](@/docs/rust-api.md#verified-legacy-import) in a trusted host, not a CLI delete or a metadata edit.

Ordinary session names matching complete `a7ns1_session_…` physical keys are reserved. If an earlier ordinary save used such a name, identify it from independent records on a backup and export it under a fresh ordinary name using trusted storage access. Verify the owner, contents, tags and expiry after reopening before switching over. Never rename a child key based on its spelling alone.

Before enabling deletion, back up the database and test on a disposable copy. Check a known session's owner, tags and expiry after saving and reopening it. New [session settings](@/docs/yaml-reference.md#session-session-metadata) use a positive TTL or omit it. Restored values take precedence over new YAML defaults; existing zero or invalid lifetimes are not immediate deletion instructions. SQLite measures session expiry from the last successful save. Fact retention uses the original extraction time, not the last read.

Ordinary SQLite `/cleanup` now requires the operator to launch the local agent with `--allow-session-cleanup --actor ID`. This is not an authentication mechanism. Changing the actor in the conversation does not transfer that permission. Persistent images use their own authorized partition, not this flag.

For [saved images](@/docs/cli.md#saved-images), use a dedicated file-backed database without older writers. Saving or loading does not renew an original's lifetime or authorize another disclosure. Keep an external directory, its identity file and the database together. Do not infer child ownership or migrate unversioned development data by deleting and recreating a group.

## Rust hosts

Existing `RunArgs` literals and `run(Cli)` calls do not need an attachment field. The binary registers `--attachment-store NAME=DIR` separately from the derived parser. An embedded CLI can use `ai_agents_cli::run::run_with_attachment_store(args, binding)` for the same interactive path. A Rust agent host grants [image access](@/docs/rust-api.md#image-turns) to an installed model and separately registers [persistent storage](@/docs/rust-api.md#image-session-storage).

Custom storage implementations do not gain deletion authority by default. For external group deletion implement `ImageSessions::delete_external_child` and retain exact generation receipts across retries. For custom provider wrappers, forward [generation preflight](@/docs/rust-api.md#generation-preflight) and the operations you actually support. Test a text request with no image grant, then verify that an unapproved destination receives no originals.
