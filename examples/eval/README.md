# Evaluation Suites

Evaluation suites are organized by run mode first, then by example category. This keeps no-key CI suites separate from suites that can call live providers or cost money.

- `mocked/` contains deterministic no-key regression suites for local checks and CI.
- `live/examples/` contains intentional real-provider smoke checks for runnable examples.
- `live/quality/` contains semantic or judge-based live checks.
- `replay/` contains cassette guidance and optional local replay artifacts.

Category folders mirror `examples/yaml/` where practical. The runner discovers matching suite files, so this document does not maintain a separate category tree.

The SQLite stale-approval regression fixture has a separate suite in `examples/rust/order-resolution/tests/ledger-regression/tests/substitution.yaml`. Run `cargo +1.97.0 test --manifest-path examples/Cargo.toml -p example-order-resolution --locked` from the repository root. Its EvalRunner uses the application installer and an isolated SQLite ledger; it is not part of the generic mocked suite registry.

## Safe default

Use mocked suites for default local and CI checks:

```sh
# Run all no-key mocked suites
sh examples/eval/mocked/run_mocked_evals.sh

# Run one category
sh examples/eval/mocked/run_mocked_evals.sh --category state-machine

# List all mocked suites
sh examples/eval/mocked/run_mocked_evals.sh --list
```

Or run a single suite directly:

```sh
cargo run -p ai-agents-cli -- eval \
  --scenarios examples/eval/mocked/basic/simple_chat_mocked.yaml \
  --output target/eval/mocked/basic/simple_chat_mocked
```

Most suites declare their own `agent:` path, so `--agent` is optional unless you intentionally want to override it.

Host-required domain suites also build the separate examples workspace. Prepare its local lock explicitly when absent or stale with `cargo +1.97.0 update --manifest-path examples/Cargo.toml --workspace`, then validate with `cargo +1.97.0 test --manifest-path examples/Cargo.toml --workspace --locked`. Preserve existing lock evidence and inspect any required changes rather than deleting it; add `--offline` when packages and the index are cached. See `examples/README.md` for the workspace/toolchain boundary.

The context-overflow suite distinguishes two contracts: admissible messages accumulate into compressible old history while the recent tail remains intact, and an oversized first input is refused without a provider request. The former asserts the configured summarizer and actual final request contents; the latter uses `expect_error` plus zero captured LLM requests, not a canned success response.

## Task suites

`mocked/autonomy/` exercises typed task operations, automatic state/skill entry, retained decisions, shared composition, domain evidence and isolated real file effects. Use the matching CLI and host from this checkout. Sequential task steps and scenario foreground controls consume the same runtime controller; they do not install production restart hosting.

```sh
sh examples/eval/mocked/run_mocked_evals.sh --category autonomy
```

The helper recognizes only the fixed `# Eval host: task-domain-evals` marker for the repository-owned Rust host example. Those suites need actual named Rust adapters and, for the capped file-artifact profile, an explicit host ceiling; they are not ordinary CLI-only agents. The binary uses the same `EvalRunner` and no provider keys. Run one host-required suite directly from the repository root:

```sh
cargo run --manifest-path examples/Cargo.toml -p example-custom-llm --bin task-domain-evals -- examples/eval/mocked/autonomy/research_mocked.yaml target/eval/research
```

For `task-domain-evals`, the agent recipe must declare `metadata.domain_eval_contract`: `corpus_comparison`, `retained_ticket`, `incident_review`, `tool_free`, or `suite_only`. This is a local example-host convention, not an EvalRunner field. It applies to all scenarios evaluated against that recipe by this executable. Missing or unknown declarations fail preflight. Use `suite_only` when the suite assertions are the whole contract. A scenario ID is a reporting label, never a switch for required evidence. Every completed evaluation writes `acceptance.json`, including suite-only runs, so a previous detailed report cannot be mistaken for the current result.

For the [full catalog comparison](live/examples/autonomy/research_corpus_task_live.yaml), the example host cross-checks the public `context.catalog_report_fields` against the selected profile's required `host.corpus` check. Use one explicit task run per report scenario. The field list must include `id`, contain no duplicates and exist on every source. The detailed check compares the acknowledged candidate with the original catalog and requested fields, not just the judge score. Look for `research_list_before_reads`, `research_full_coverage` and `research_required_fields` in `acceptance.json`. The [named subset mock](mocked/autonomy/research_corpus_mocked.yaml) omits this setting on both sides. These are example conventions, not general evaluation keys or access controls.

Other autonomy suites use the standard CLI. `fixtures.files` initializes bounded relative files in the attempt workspace without overwriting existing effects; exact generated tokens can also appear in typed agent and tool-fixture values. Profiles requiring domain adapters cannot be made executable merely by loading their IDs. Mocked providers do not mock command/network/tool effects: keep their fixtures and workspace policy intact.

Reports in 1.3 use schema 3 and separate scenario success from acknowledged task status. Task observations are bounded and redacted; exact evidence remains assertion-only. Suite observability aggregates observed event prefixes, and task metrics do not double-count cumulative resume snapshots. Unacknowledged cleanup retains files and prevents automatic retries, so do not treat every error as proof that an attempt directory can be removed. Full fields, actions, migration and limitations are in `website/content/docs/evaluation.md`.

Scenario `interactions` service exact typed decisions for actual independent child tasks while an ordinary parent is still pending. See `independent_research_mocked.yaml`; coordinating task children instead use their original outer pending request. The result keeps parent and child-control evidence separate, retains completed control evidence after an interrupted parent, and rejects ambiguous targets or unavailable assertion sources. Other suites cover objective/capacity/stop/cancel, reviewed replanning, current-cycle progress at exact capacity, unrelated state exit, command failure, unavailable capability refusal and mutation followed by fresh validation.

The research suite rejects duplicate-only evidence, missing citations and unrecorded source IDs before accepting the matching answer. Its IDs are actual isolated host records, not authenticated web sources. The support suite checks three snapshots of the same run: source recorded before the question, selection recorded before the separate approval, and one actual resolution. Both resumes retain the source and share the enclosing provider allowance. Operations retains failed health and actual escalation; its host does not implement health recovery.

`cargo test --manifest-path examples/Cargo.toml -p example-custom-llm --test task_domain_acceptance` inspects the same suites' exact in-memory evidence, verifies required operations stage order and executes `task-domain-host` as an actual offline process. It also checks that a lower enclosing provider budget refuses the next dispatch without turning an interrupted semantic cursor into a clean terminal result; that deliberate negative case requires the exact cleanup-unacknowledged error. Reports stay redacted. This is contract acceptance, not live model quality or production-service validation.

For your own domain executable, reuse your application's registration in `EvalHost::configure` and preserve the supplied provider budget, hooks and workspace policies. The runtime-only `task_domain.rs` and its two host consumers demonstrate that split; a new domain does not require a new marker, core gate or driver. See `website/content/docs/task-autonomy.md`.

## Attempt-local fixtures

Every scenario attempt receives an opaque temporary workspace. Generated values are available in runtime context as `eval.workspace` and, when enabled, `mock_server.base_url`.

Mock LLM response fixtures can reference only these generated tokens:

```yaml
fixtures:
  llm:
    mode: mock
    responses:
      - '{"tool":"http","arguments":{"method":"GET","url":"{{ mock_server.base_url }}/status"}}'
      - '{"tool":"file_write","arguments":{"path":"{{ eval.workspace }}/note.md","content":"review","dry_run":true}}'
```

Interpolation is JSON-safe and leaves unrelated template expressions unchanged. Referencing `mock_server.base_url` without enabling the mock server is a configuration error.

Parent storage and `spawner.shared_storage` file, SQLite, or Redis backends are isolated per attempt. The runner removes its temporary attempt workspace after acknowledged cleanup; uncertain task cleanup retains it for host inspection rather than promising safe removal. When a source agent has an existing path policy, `fixtures.workspace_policy` can narrowly add the attempt workspace to named policies without disabling other restrictions:

```yaml
fixtures:
  workspace_policy:
    write_tools: [file_write]
```

Use `fixtures.web_fetch_transport` for exact-URL, no-socket responses through the real `web_fetch` implementation. This does not bypass URL, domain, redirect, private-network, or response-size policy.

```yaml
fixtures:
  web_fetch_transport:
    routes:
      - url: https://docs.example.test/article
        status: 200
        headers:
          content-type: text/html
        body: "<h1>Fixture article</h1>"
```

## Sequenced LLM outcomes and request evidence

Use `outcomes_by_alias` when one alias must fail and then recover:

```yaml
fixtures:
  llm:
    mode: mock
    outcomes_by_alias:
      default:
        - type: error
          message: transient provider outage
          status: 503
        - type: response
          content: Recovered response.
```

The final outcome repeats after exhaustion. An error without `status` retains the legacy status-less API error behavior.

Use `llm_request` to verify the actual messages sent to an LLM rather than trusting a canned response:

```yaml
assert:
  llm_request:
    count_gte: 1
    system_contains: "Senior Support Representative"
    user_contains: "account"
    same_request: true
```

LLM request contents remain in memory for assertions and are not serialized into eval reports or assertion summaries.

## Deterministic HITL suites

The `mocked/hitl/` suites exercise approval behavior without API keys, real HTTP, or human input:

| Suite | Coverage |
|-------|----------|
| `examples/eval/mocked/hitl/hitl_basic_mocked.yaml` | Ordered approve, reject, and timeout outcomes across turns. |
| `examples/eval/mocked/hitl/hitl_conditions_mocked.yaml` | No-approval GET path plus approve, reject, modified arguments, and timeout for state-changing HTTP conditions. |
| `examples/eval/mocked/hitl/hitl_multilingual_mocked.yaml` | Exact localized English, Korean, and Japanese approval messages and outcomes. |

Run the category with:

```sh
sh examples/eval/mocked/run_mocked_evals.sh --category hitl
```

`fixtures.approvals` installs a deterministic approval handler. Rules are checked in declaration order; the first matching rule whose optional 1-based `occurrence` matches wins. Each rule has its own counter, incremented when evaluation reaches that rule and its trigger matches; later rules are not visited after a winner is selected. Rules can match `tool` triggers with optional exact `args`, `condition` triggers with optional exact `matched`, `state_transition` triggers with optional `from` and required `to`, or `disambiguation_escalation` triggers with an optional exact `reason`. If no rule matches, `default` is returned. An omitted default is `unavailable`, and `unavailable` fails closed as a rejection with reason `Approval fixture unavailable`.

This is the ordered syntax used by `hitl_basic_mocked.yaml`:

```yaml
fixtures:
  approvals:
    preferred_language: en
    supported_languages: [en]
    rules:
      - trigger: { type: tool, name: http }
        occurrence: 3
        outcome: timeout
      - trigger: { type: tool, name: http }
        occurrence: 2
        outcome: reject
        reason: fixture rejection
      - trigger: { type: tool, name: http }
        occurrence: 1
        outcome: approve
    default:
      outcome: reject
      reason: unexpected approval request
```

Supported outcomes are `approve`, `reject` with optional `reason`, `modify` with top-level argument `changes`, `timeout`, and `unavailable`. For example, `hitl_conditions_mocked.yaml` replaces selected arguments before execution:

```yaml
- trigger:
    type: condition
    name: state_changing_http
    matched: "method in [POST, PUT, DELETE, PATCH]"
  occurrence: 3
  outcome: modify
  changes:
    url: "https://api.example.test/v1/safe-items/42"
    body: '{"name":"safe-item"}'
```

`preferred_language` and `supported_languages` are exposed to the HITL message resolver. This allows deterministic checks of the localized message shown to the handler, not just the decision.

Each scenario attempt receives a fresh handler and fresh per-rule occurrence counters. Counters continue across turns and agent resets in that attempt, while retries and parallel scenario attempts are isolated from one another.

Use `approval_requested` to match retained approval evidence and `approval_not_requested` to prove that an approval path was bypassed:

```yaml
assert:
  all:
    - approval_requested:
        count: 1
        trigger:
          type: condition
          name: state_changing_http
          matched: "method in [POST, PUT, DELETE, PATCH]"
        raw_decision: modified
        effective_decision: modified
        message: "Approve PUT request to https://api.example.test/v1/items/42?"
        original_args:
          path: url
          eq: "https://api.example.test/v1/items/42"
        modified_args:
          path: url
          eq: "https://api.example.test/v1/safe-items/42"
        effective_args:
          path: body
          eq: '{"name":"safe-item"}'
    - tool_called:
        id: http
        executed: true
```

```yaml
approval_not_requested:
  trigger:
    type: condition
    name: state_changing_http
```

Approval assertions accept boolean form or object filters. Object form supports `count`, `count_gte`, `count_lte`, normalized trigger fields, `raw_decision`, `effective_decision`, exact/substring message checks, rejection reason checks, resolution error checks, and path assertions over `original_args`, `modified_args`, and `effective_args`. All filters must match one record. Assertion state triggers use `type: state`, unlike fixture rules, which use `type: state_transition`.

Raw decisions describe the handler response: `approved`, `rejected`, `modified`, or `timeout`. Effective decisions describe runtime resolution: `approved`, `rejected`, `modified`, or `error`. The example agents resolve timeout to rejection, so the suites use `raw_decision: timeout` with `effective_decision: rejected`. Modified arguments are the original object patched by `changes`; effective arguments are the values eligible for execution. Rejected, timed-out, or errored approvals have no executable effective arguments.

Expected runtime failures belong on the individual turn and accept one substring or a list of alternatives:

```yaml
- input: Trigger the approval error path.
  expect_error: [timeout, unavailable]
  assert:
    approval_requested:
      raw_decision: timeout
      effective_decision: error
      error_contains: "timed out"
```

A matching `expect_error` becomes a passing assertion. Missing or non-matching errors fail it. When the runtime returns an error from a turn, the runner still retains that turn and its approval/tool/state/latency evidence before stopping; setup failures and outer scenario-attempt timeouts cannot retain a turn that was never produced.

Approval evidence is used in memory for assertions. Raw `TurnEvidence` is omitted from JSON/JSONL, and approval arguments, localized messages, rejection reasons, and errors are non-serializing. Default `settings.redact_outputs: true` also redacts assertion actual/expected values. Disabling output redaction is only for trusted local debugging and still does not serialize raw approval evidence.

Mocked HITL suites must also mock the LLM and approved tools. Real HTTP and real human input remain excluded.

## Live provider suites

Live suites are opt-in release smoke checks for real-model tool and skill use, threshold-aware disambiguation, memory and cross-runtime session behavior, actor isolation, personas and relationships, public plan-and-execute outcomes, observability and recovery, exact state lifecycle routing, selected runtime optimizations, one bounded orchestration pipeline, context use, and input/output processing. They require provider credentials, network access, and acceptance of provider cost and nondeterminism.

```sh
cargo run -p ai-agents-cli -- eval \
  --scenarios examples/eval/live/examples/tools/code_search_live.yaml \
  --output target/eval/live/examples/tools/code_search \
  --real-llm
```

For convenience, `examples/eval/live/run_live_example_evals.sh` can list, parse-check, or run live example suites by category:

```sh
sh examples/eval/live/run_live_example_evals.sh --dry-config-check --category context
sh examples/eval/live/run_live_example_evals.sh --yes-live --category process
```

Do not glob all of `examples/eval/**/*.yaml` in default CI because that includes live suites. Use one of these narrower globs instead:

```text
examples/eval/mocked/**/*.yaml
examples/eval/live/examples/**/*.yaml
examples/eval/live/quality/**/*.yaml
```

## Naming convention

Mocked suites:

```text
examples/eval/mocked/<category>/<example_or_contract>_mocked.yaml
```

Live example suites:

```text
examples/yaml/<category>/<example>.yaml
        -> examples/eval/live/examples/<category>/<example>_live.yaml
```

Live quality suites:

```text
examples/eval/live/quality/<category>/<example>_<quality>_live.yaml
```

Use the same category folder names as `examples/yaml/`, such as `state-machine` and `runtime-optimization`.

## Safety boundaries

- Mock exact tool-call sequences, denial paths, unavailable providers, deterministic HITL approvals, blocked commands, and blocked network behavior.
- Keep live example suites focused on one primary behavior per scenario.
- Keep real shell commands, tool-initiated public network calls, MCP child processes, real HTTP approval effects, human input, and actual file mutation out of automatic live suites until their safety boundary is explicit. Intentional LLM-provider traffic is the expected exception for live suites.
- Keep semantic judge suites under `live/quality/`, separate from example smoke checks.

For persistence checks, use advanced `!run`, `!reset_agent`, `!set_actor`, and `!set_context` steps. Preserve attempt-local storage and rebuild or clear conversation state so prior messages cannot satisfy a fact-recall assertion.

For object-form `tool_called`, every configured source, argument, result, and execution predicate matches one record. `count` and `count_gte` count those complete matches. Plan-and-execute tool steps use `source_in: [plan]`.

For safety-sensitive tool contracts, use a separate unfiltered exact count in addition to filtered evidence. This rejects extra calls that do not satisfy the safe filter:

```yaml
assert:
  all:
    - tool_called: { id: file_write, count: 1 }
    - tool_called:
        id: file_write
        executed: true
        success: true
        args_executed: { path: dry_run, eq: true }
```

Multi-call live scenarios should also declare a scenario `budget`; see the public evaluation guide for call, token, pricing, and retry semantics.

In 1.3, `summary.json` with observability includes `provider_usage`. Compare `agent` and `judge` before interpreting combined usage. Check `total.priced`, `total.calls`, `total.partial` and `unknown_attempt_calls` rather than assuming a zero subtotal means a free run. Mock and replay estimates are simulations. A cost budget requires actual configured rates even if the display policy is `zero`.

See `examples/eval/live/README.md` for the live suite registry and risk tags.
