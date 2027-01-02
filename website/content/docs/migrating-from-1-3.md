+++
title = "Migrating from 1.3 to 1.4"
weight = 63
template = "docs.html"
description = "Check turn inputs, actor identity, saved sessions and Rust extensions before upgrading a 1.3 agent."

[extra]
group = "upgrade"
+++

**Start with your existing YAML.** Ordinary chat needs no independent worker, shared budget, output store or new model. Check the changes below before enabling any new options. If you are on 1.2, read the [previous upgrade guide](@/docs/migrating-from-1-2.md) first.

## Keep a working baseline

Keep the old binary, declarations, application source and lockfile together. Back up session data before allowing a new writer. Finish or cancel paused work with its original host and confirm settlement before switching processes. A saved conversation is not an executable task checkpoint.

Rust 1.94 is still the minimum. Before publication, use the [1.4 checkout](@/docs/getting-started.md#option-3-from-source) and its matching CLI. Once packages are available, upgrade the framework crates together. A Cargo requirement of `"1.3"` can resolve to 1.4; use `"~1.3"` if you need to stay on 1.3.x. For a 1.4.x application use `"~1.4"` and keep your existing features. Inspect the lockfile diff and `cargo tree`, then rebuild and test with `--locked`.

From the directory containing your agent, check the binary and declaration without calling a model:

```sh
ai-agents-cli --version
ai-agents-cli validate agent.yaml --explain-llms
```

Expect `1.4.0` for this source build. Compare the selected aliases, protocols and models with the old configuration. Validation does not check account access, grant tools or prove that an upgrade can restore a task.

## Check existing behavior

| If you use | What to check on a disposable copy |
| --- | --- |
| Required context and timeout transitions | Supply required values before the turn, not from a transition action. A missing key must stop the turn before that action runs. Correct the input and retry. Do not replay an interrupted action without reconciling its effects. |
| Actor identification | With `identification.method: from_context`, a missing or invalid ID clears the prior actor. Use `explicit` for a fixed startup identity. Test two actors and a missing ID; separate their storage and authorization scopes. |
| Nested context writes | Writing below a scalar or `null` now fails instead of replacing the parent. Create an object explicitly only if discarding the previous value is intended. See [context writes](@/docs/cli.md#context-writes). |
| Local workspace policies | Use a canonical path without symlinks. Recheck the current policy after replacement. A session permission does not bypass automatic denial. |
| Usage reports | The [evaluation report](@/docs/evaluation.md#development-report-and-rust-migration) still uses schema 3. Accept additional fields and distinguish missing counts from zero. Do not add cached input to input again, price provisional samples or count simulations as provider usage. |

## Saved conversations and memory

- Test a known save, load and rejected restore before replacing the old installation. A rejected snapshot should leave the current conversation intact. If a custom restore is interrupted or its outcome is uncertain, reconcile the store before reusing it.
- Named SQLite sessions can retain [pending actor input](@/docs/memory-and-identity.md#pending-actor-input) in a separate `session_inputs` table. Replacing or deleting a session clears its associated pending rows, so an older writer can lose deferred input. Protect the database and backups as sensitive text. Old snapshots do not attribute previous messages to an actor. Settle pending work before downgrading; do not alternate old and new writers.
- In a disposable session, compare `/session info` before and after `/new`. Save first if you need the old history. The new conversation has a different identity and no named storage binding; it can reload configured per-session sources. This is not a deletion operation. See [conversation changes](@/docs/cli.md#new-conversation).

## Rust hosts

- Keep the [prepared declaration](@/docs/rust-api.md#editing-a-prepared-declaration) when editing YAML-derived configurations. Use `with_edited_spec` for changes such as renaming. A plain `AgentSpec` cannot represent all source policies; do not discard a failed conversion or silently substitute defaults.
- Custom memory stores need atomic `trim_to_budget` support for automatic eviction. The default reports an over-budget store rather than guessing which messages to discard. Implement `try_clear_for_new_session` only if replacement is atomic. Return extraction errors for incomplete results, not successful empty changes.
- Only advertise `AgentStorage::supports_session_inputs` if pending input can be saved atomically with its session, loaded for the matching owner and revision, and settled across aliases. Keep private text out of display metadata.
- Recheck [turn preparation](@/docs/compatibility.md#turn-preparation) and [host limits](@/docs/compatibility.md#shared-budget-scope) with the bindings you actually install. A session save does not recreate a shared budget, a live worker or a [private output lookup](@/docs/compatibility.md#output-limits). Keep the original process available for those waits.

## Enable new features separately

Start with one change and a known input. Compare the retained history with the actual request when enabling [request compaction](@/docs/yaml-reference.md#request-compaction): a shorter request is not proof of storage eviction. For [independent work](@/docs/rust-api.md#independent-work), confirm that a second chat turn finishes while the read is pending, then check the result against the current objective. Neither completion nor a dashboard entry proves that a user received a notice.
