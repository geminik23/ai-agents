+++
title = "Remember People and Conversations"
weight = 22
template = "docs.html"
description = "Separate conversation history, saved sessions, actor facts, and relationships."

[extra]
group = "build"
+++

Decide what must survive before choosing a memory feature. Recent messages, a saved conversation, and a returning person's preferences have different owners and lifetimes.

## Choose what to remember

[Compare the next turn, a save, a restart and a player change](@/explore/memory.md) before choosing what to keep.

| Information | Feature | Lifetime and scope |
| --- | --- | --- |
| Recent turns | In-memory conversation memory | The active runtime, bounded by its message window |
| Older conversation context | Compacting memory | A summary plus a recent verbatim tail |
| A conversation you can resume | Storage snapshots | Explicit save and load across runtime instances |
| A picture to select again | [Persistent images](@/docs/cli.md#saved-images) | Explicitly saved originals, subject to their own expiry and disclosure checks |
| A person's preferences and decisions | Actor facts | Keyed by agent and actor identity |
| Trust, familiarity, and other dimensions | Relationship memory | Keyed by agent and actor identity |
| The agent's character and presentation | Persona | The agent's configured identity |

Use the [conversation memory example](@/examples/recipe-conversation-memory.md) first. Ask a question that depends on an earlier turn, inspect the memory, then reset the conversation and compare the result.

## Bound conversation history

This fragment retains a limited rolling window:

```yaml
memory:
  type: in-memory
  max_messages: 50 # Keep a bounded number of conversation messages.
```

Choose compacting memory when a long conversation should retain a summary of older material. Configure the compression threshold, recent-message protection, summarizer model, and token allocation together. Summarization is a model operation: it consumes model resources and can lose detail. Test the information your application actually needs to retain.

In development, [request compaction](@/docs/yaml-reference.md#request-compaction) can respond to a few large results before a message-count trigger would fire. It reduces the request, not the stored transcript. A reusable chat prefix is local to matching history, actor and conversation generation; reset, restore and a new conversation invalidate it. Tasks first select history under their conversation policy. A pending capacity checkpoint may retain prepared summary text, so protect it like the conversation. If a completed summary or merge did not reduce the input, resuming the same preparation keeps the originals or the last useful summary without repeating the call. This decision is not a durable task summary or proof of work.

The repository has separate [basic](https://github.com/geminik23/ai-agents/blob/main/examples/yaml/memory/memory_basic.yaml), [compacting](https://github.com/geminik23/ai-agents/blob/main/examples/yaml/memory/memory_compacting.yaml), and [token budget](https://github.com/geminik23/ai-agents/blob/main/examples/yaml/memory/memory_budget.yaml) examples.

## Save a session or recognize an actor

A snapshot restores a conversation. In the development checkout, [start a new conversation](@/docs/cli.md#new-conversation) to discard unsaved chat history and refresh session context without deleting saved conversations. Actor memory lets a new conversation retrieve facts about the same actor. These are separate operations; seeing a preference in recent message history does not prove cross-session recall.

Use a stable actor ID from your application or, for explicit identification, the CLI's `--actor` option. Agents configured with `identification.method: from_context` instead read their configured context path. Facts and relationships are scoped by `(agent_id, actor_id)`. The host must associate that ID with the intended user; memory configuration does not authenticate the person.

Changing an actor is not a conversation reset. A shared conversation can still contain earlier questions, answers and summaries. Use separate runtimes and authorized storage scopes for independent customers. With `from_context`, supply a nonblank string on every turn. A missing or invalid ID does not authorize reuse of the previous actor’s facts. A turn-specific binding or an admitted task retains its own identity.

Among built-in storage backends, file and Redis support snapshot operations. SQLite additionally supports actor facts, actor relationships, and richer session metadata. Unsupported backend operations return capability errors. Select the backend for the operations you need, not only the storage format you prefer.

Follow the [multi-actor session example](https://github.com/geminik23/ai-agents/blob/main/examples/yaml/session/multi_actor.yaml) to study context-based actor identification and persistence. It reads `player.id`; use `--context player.id=player_1` for that example rather than `--actor`. Keep its storage configuration and required prompt variables when adapting it.

### Can a saved conversation outlive a picture?

Yes. A text snapshot can contain a description of a picture without the original bytes. In the [saved image example](@/examples/_index.md#yaml-session), reloading the catalog does not resend either picture. The original expires one hour after its first persistent save, even if you save the conversation again. After expiry the description can remain, but a new request cannot reuse that original.

By contrast, a [SQLite session TTL](@/docs/yaml-reference.md#session-session-metadata) is measured from the last successful save. It determines eligibility for explicit cleanup, not when the session becomes unreadable. For ordinary SQLite sessions the trusted CLI operator must grant cleanup at startup. See [upgrading stored data](@/docs/migrating-from-1-2.md#stored-data) before trying it on a copy.

## Pending actor input (development checkout) {#pending-actor-input}

Automatic facts and relationship updates consume different parts of the same actor's conversation. A successful empty extraction retires its input even if the relationship model fails. Later jobs wait for earlier jobs with the same actor and purpose, then select only unfinished turns within their original range. They cannot claim later messages or move another conversation's progress. The [facts interval](@/docs/yaml-reference.md#incremental-actor-memory) applies to ordinary chat, including streaming, not to controller instructions or manual history extraction.

While work is pending, eligible text can outlive its removal from the main transcript. It may include readable tool exchanges in ordinary chat, not the original image bytes or opaque native replay state. Tasks contribute the admitted operator input, not their internal conversation. Pending targets are bounded to 256 turns and a 1 MiB text allowance including a 128-byte charge per message. The latest relationship reference is separate. An oversized input cannot be admitted: ordinary chat reports a maintenance warning rather than evicting older pending targets, while required task maintenance fails. A chat answer alone is not proof that memory was updated.

To keep an unfinished batch across restart, use an explicit **named SQLite session save** with one matching actor and no outstanding background jobs or uncertain writes. The private pending rows are stored with the session, outside listing metadata. Open the same database with the same agent, permitted actor and consumers. Acknowledging a saved input retires it across saved aliases; deleting or replacing a session removes its pending rows. A write interrupted after its durable fence can prevent loading the affected batch until the original writer settles it. Use a single writer and protect the database and backups. No exactly-once guarantee is made for arbitrary storage or external hooks.

Raw state snapshots are not a queue backup. Drain pending work before using a backend without pending-input support, a multi-actor save or versioned image storage. Saving does not force a model call. Reset and new conversations do not transfer unsaved pending targets. The ordinary `/facts extract` command re-reads identifiable recent history; it does not drain the automatic queue. Rust hosts can [flush pending memory](@/docs/rust-api.md#pending-actor-memory) explicitly.

## Add relationship memory only when useful

Facts describe what the agent knows about an actor. Relationships describe how it currently relates to that actor. The [support relationship example](https://github.com/geminik23/ai-agents/blob/main/examples/yaml/relationships/support_relationship.yaml) demonstrates dimensions such as trust and rapport alongside actor memory.

The evaluator proposes bounded updates; the runtime validates and clamps those updates. Relationship values can inform prompts and configured conditions. They do not replace authentication or application authorization.

## Test with a fresh runtime

Compare independent runs, keeping the agent ID and storage backend fixed. Start a new runtime for each column. Do not load a conversation snapshot for the actor-isolation check.

| Saved by actor A | Fresh runtime for A | Fresh runtime for B |
| --- | --- | --- |
| Only in-memory messages | Empty window | Empty window |
| Session snapshot | Conversation only after an authorized load | No automatic recall; the host must authorize snapshot access |
| Stored actor facts or relationship | Read A’s records from a supporting store | Read B’s own records, never A’s by default |

To prove durable memory, save the relevant data, rebuild the runtime with the same storage and actor identity, and ask a question that depends on it. Repeat with another actor and verify isolation. The [evaluation reference](@/docs/evaluation.md) includes fixtures and assertions for facts, relationships, and session persistence.

Continue with [memory configuration](@/docs/yaml-reference.md#memory), [storage capabilities](@/docs/yaml-reference.md#storage), [actor facts](@/docs/concepts.md#actor-memory-key-facts), and [relationship memory](@/docs/concepts.md#relationship-memory).
