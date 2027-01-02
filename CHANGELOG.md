# Changelog

## 1.4.0 - Unreleased

### Added
- Task dashboard: inspect progress, independent work, context, output and optional usage warnings in either terminal without answering a pending decision
- Repository completion: distinguish retained changes from reverted edits, optionally check all resolved file targets and required text, and inspect current source ranges in validation results
- Session permissions: choose individual review, remember exact commands or enable and revoke trusted local access in the Linux repository CLI and TUI
- Independent work: keep chatting during bounded read-only tasks in a Rust host or opt into selected-file investigations with shared limits and idle results in the Linux repository CLI
- Result delivery: receive current authorized notices in Rust and embedded terminal hosts and retry unconfirmed notices on reconnect without rerunning work
- Shared budgets: limit model, tool and command calls, time and verified provider costs across chat and tasks in one Rust host, with separate usage warnings
- Usage reports: inspect the source of each token count, role-specific totals, simulated calls and partial cost estimates with optional cache creation rates
- Repository discovery: search in either Linux repository mode and opt into scoped instructions, task change ranges and file-specific Git comparisons
- Task recovery: compare verified attempts and show selected failure reasons while retaining the existing repair and replanning limits
- Task working context: share selected verification facts and source visibility with the next primary request through a Rust validator or the Linux repository host
- Prepared configurations: edit agent names, prompts and host bindings in Rust while retaining YAML iteration limits, image restrictions, memory settings and tool output policy
- Tool output: opt into bounded retention, literal search and line reads from a previous execution with a Rust host or Linux repository session
- Private lookups: resume approval and capacity waits with the live task owner and keep native replay material out of saved history
- Actor memory: batch automatic fact extraction by turn and resume pending input from named SQLite sessions
- Conversations: start a new conversation and inspect its identity in Rust, the plain CLI or TUI without changing how reset and saved sessions work
- Memory: configure retained summary length and opt into estimated context-based compaction before chat and task requests, including single-model Linux repository sessions with separate consent

### Changed
- Retained output: explain one-request page visibility and cursor behavior to models using the optional readers
- Workspace policies: use a canonical local policy path without symbolic links so replacement invalidates validation
- Memory extensions: report extraction failures as errors, reserve empty success for completed input and return an explicit changes array for relationship evaluation
- Custom memory: provide atomic budget trimming to support automatic eviction when the stored history exceeds its budget
- Task history: scoped tasks skip whole-store summarization and report any remaining storage budget overflow

### Fixed
- Autonomous tasks: avoid Debug stack overflows when generating agents, delivering nested messages or resuming child questions during host validation
- Ollama usage: preserve available counts as provisional when a decoded non-streaming response fails message or completion checks
- Repository checks: distinguish an unusable exit report interpretation from a wrong answer instead of automatically rewriting the answer
- Interactive tasks: surface a failed continuation after an approval is consumed instead of waiting for another answer to a closed prompt
- Retained output: keep retired private reader receipts out of later model requests so a corrected task can use a fresh source without replaying the old lookup
- Task validation: reject incomplete model judgments and unexpected tool requests even when the response contains valid JSON
- Repository investigations: apply configured search limits before binding a direct lookup so the executor can verify the exact operation
- Stream usage: require a clean transport end after the Chat or OpenRouter marker before accepting final usage
- Search pages: preserve complete JSON rows after an offset and distinguish skipped files from a complete scan
- Repository requests: distinguish unclear instructions from missing file contents when deciding whether an edit or test is required
- Repository visibility: exclude nested repositories from direct reads, listings, discovery and restricted test inputs
- Edit recovery: respect repository read exclusions in edit diagnostics and allow a fresh foreground read without renewing stale approvals or checks
- Task evidence: prevent a replacement host implementation from consuming an operation selected for the previous one
- Tool records: preserve the executor's classification and admission details when a tool returns conflicting metadata
- Repository evidence: distinguish incomplete command receipts and pre-existing artifacts from failed checks and recheck replaced artifacts before suggesting repairs
- Model limits: enforce the Rust host's admission across background memory work, concurrent children and broadcasts. Keep the host scope open until queued calls have started.
- Session restore: keep the current conversation when a snapshot is rejected and block reuse after an interrupted or unverified custom memory restore
- Context writes: reject empty paths and report non-object parents without replacing their values. The plain CLI now reports failed nested writes instead of printing a success message.
- State transitions: check required inputs and select the current actor before timeout actions. Supply required keys before entry and move any initial values to host input or defaults.
- Private lookups: reject expired reviews and model waits before consuming the pause so the host can still cancel it
- Repository checks: verify named Cargo tests through a separate libtest result pipe instead of accepting success lines printed to stdout
- Personal memory: separate failed and completed input and avoid repeating relationship changes when retrying storage
- Summarization: reject incomplete or empty model summaries before replacing history
- Task recovery: avoid repeating completed compaction calls and start hooks when resuming after a capacity pause
- Memory budgets: remove the smallest safe prefix needed for the estimated excess and report unsatisfied limits

## 1.3.0 - 2026-12-26

### Added
- Image input: interleave text and images in Rust or the interactive CLI, with explicit host permission and CLI confirmation before sharing originals
- Image reuse: optionally retain bounded in-memory originals for explicit selection without saving them in conversation snapshots
- Image storage: explicitly save originals in SQLite or a host-installed store, keep unsent drafts separate and reselect verified images after restart
- Image sessions: isolate versioned child saves by parent, exclude expired originals from active limits and check local text sessions before deletion
- Provider usage: inspect request and response models, reported and estimated tokens, cache discounts, pricing coverage and known HTTP attempts
- Evaluation reports: separate agent calls from judge calls and identify simulated usage
- Model selection: explain declared aliases and their sources without contacting a provider
- Provider checks: reject incompatible main and fallback requests before dispatch

### Changed
- Child sessions: verify legacy slash-key ownership in a trusted host before import and use logical names instead of physical child storage keys
- Session cleanup: require an explicit host grant for ordinary SQLite cleanup and limit it to the bound agent and actor
- Actor memory: filter facts by their original extraction date and sweep managed rows on access without enrolling legacy records for deletion
- Custom memory: supply compression measurements to continue receiving compression events instead of inferred counts
- Parallel tools: reuse free slots for independent calls while preserving result order and serial execution of mixed batches
- Prompt tool calls: reject duplicate explicit IDs within a batch while continuing to generate omitted IDs
- Provider guidance: mark Cohere and Phind as legacy without changing existing connections

### Fixed
- SQLite image sessions: release locks when the last user finishes even if a spawned process still holds a duplicate file descriptor
- Research evaluation: reject missing requested fields and incomplete source coverage in the full catalog comparison, even with a passing judge score
- Actor facts: honor standard category names, inject nothing for an empty category selection and stop reusing stale context identities
- Actor deletion: reject deletion while the runtime has pending writes for that actor
- Conversation history: preserve the current question through history limits without counting it twice or sending an oversized request
- Session saves: distinguish partial child saves from a fully acknowledged group in the plain CLI
- Concurrent agents: count failed joins when applying failure policies and reporting participant results
- Memory diagnostics: report comparable compression estimates and separate managed conversation usage from actor memory
- Image cleanup: preserve sessions without valid positive lifetimes and avoid expiring unrelated child saves during deletion
- Windows CLI: show the plain prompt and handle commands without waiting for piped input to close
- Nested tasks: prevent stack overflow during agent delegation and reject calls back to active ancestors on default thread stacks
- Session metadata: apply YAML tags and TTL to new sessions, preserve parent metadata on full saves and reject conflicting SQLite owners
- Configuration checks: diagnose invalid standalone child declarations, missing orchestration targets and conflicting persistence controls before running an agent
- SQLite sessions: preserve sessions that expire later on the same day during TTL cleanup
- Streaming CLI: distinguish repeated tool requests and their results by call ID and omit unknown transition sources
- Tool execution: prevent an exclusive operation selected by approval changes or fallback from overlapping active calls in the same parallel batch
- Model attribution: use the registered provider instead of an inactive default when estimating costs
- Evaluation budgets: reject missing prices even under zero display policy and retain allowances for uncertain retries
- Streaming: export configured usage reports before terminal delivery and distinguish interrupted streams from final receipts

## 1.2.1 - 2026-12-19

### Changed
- OpenAI examples: use GPT-6.1 Terra with Responses for primary work and GPT-6 Luna with Chat for lightweight roles without changing library defaults
- Rust provider wrappers: forward the blocking fallback check to preserve the wrapped provider's restrictions

### Fixed
- Rust API documentation: fix the runtime type-checking failure that prevented documentation builds for the facade, evaluation library and CLI
- Streaming: report DeepSeek and Phind compatibility streams as unsupported and prevent unintended blocking fallback requests
- Parallel tools: reject a zero limit when parallel execution is enabled instead of panicking on multiple calls

## 1.2.0 - 2026-12-17

- Upgrade notice: 1.2 breaks Rust source compatibility, including some Stable APIs, and requires Rust 1.94 or newer. Preserve your working lockfile and upgrade all framework crates together: https://ai-agents.rs/docs/migrating-from-1-1-2/

### Added
- Task rework: choose separate responses to missing evidence, needed repairs and incomplete answers without repeating verified work
- Task choices: let a Rust host require a matching answer in the current objective before requesting separate approval for a tool
- Order agent: place, inspect, amend and cancel test-shop orders with separate approvals and refreshed shop data when a review becomes stale
- Homepage walkthroughs: compare repository repair policies, and verify which sources answered a research question
- Workspace execution: explicitly opt into reviewed local commands and verify each requested process exit, named test or fresh artifact without requiring a Rust toolchain
- Repository CLI: use provider-native endpoint configuration and record goal-review replies with their acknowledged outcomes
- Repository reports: distinguish missing or stale checks, insufficient passes, exit reporting and answer relevance from the final task status
- Repository coding agent: run a YAML-configured session in the Linux CLI, select conversation history independently of goal-change review, and verify approved edits and Cargo tests
- Task guidance: preserve required references during completion checks and accept fresh guidance after an inconclusive objective-change decision
- Diagnostics: connect trusted stdio language servers from Rust hosts, expose advisory reports and validate current rust-analyzer diagnostics for policy-authorized documents
- OpenAI Chat: migrate legacy compatibility settings to the native SDK with bounded same-endpoint retries and preserve raw Rust access
- Anthropic: use native Messages for the default YAML and Rust paths with existing request defaults and signed tool continuation
- Local Ollama: use native chat and text streaming from Rust and YAML with explicit generation options and daemon model retention
- OpenRouter: call Chat Completions from Rust and YAML, preserve parallel tool settings, enforce required routing parameters, settle declared costs against the reported model, and resume approved native tools with the original reasoning on a pinned route
- Tool execution: validate arguments against the registered input schema before approval and recheck the final arguments before invocation
- Ollama Cloud: use native chat, text streaming and single native tool calls from Rust and YAML, with approval and supported task restoration
- Model catalogs: list models from OpenAI, Anthropic, and Ollama Cloud from the Rust SDK with provider-reported metadata and Anthropic pagination
- OpenAI Decisions: classify text into an exact label from Rust and opt in to structured agent routing from YAML with task continuation. Scenario evals can use other providers alongside an unused Decisions alias
- Anthropic Messages: call official and explicitly configured compatible endpoints from Rust or YAML, stream text and resume approved native tools with their original signed history
- OpenAI Responses: call the stateless Responses API from Rust or YAML, stream text, and resume approved native functions with their original call IDs and provider history
- Chat Completions: call OpenAI-compatible endpoints from Rust with text, image and audio inputs, stream incremental text, and pass completed function calls through the framework adapter
- Live task examples: run provider-backed analysis, synthetic corpus research, retained support confirmation and reviewed incident escalation through shared application and evaluation hosts, with evaluation budgets separate from ordinary application settings
- Task invocation settings: development Rust and CLI callers can override one task or skill profile while preserving required reviews, host ceilings and settings across retained or explicitly prepared continuation
- Workspace file protection: development Rust hosts can confine built-in file tools to one workspace root or selected entries, track created files and expose a cooperative mutation revision without adding write authority
- Scoped instructions: opt-in host-bound workspace rules refresh for supported model work without widening tool authority
- Code agent example: run the scripted sample or connect selected workspace files, or a whole workspace root with protected checker inputs, and a provider to an approved host-owned checker
- Foreground task observations: opt-in REPL hosts prepare per-task local observations and report acknowledged results without adding execution authority
- Task evaluation: development typed operations and foreground child decisions share configured hosts, exact continuation, isolated domain bindings and bounded redacted results without replacing the parent's response
- Task observability: development task lifecycle facts carry run, profile and stage attribution through existing aggregation without replacing authoritative invocation accounting
- Task TUI: development terminal sessions share task hosting and exact human decisions with the plain frontend, show bounded task evidence and retain original work through acknowledged shutdown
- Local task details: authenticated development hosts can read bounded human-readable observations without exporting recovery data or treating historical checks as current completion proof
- Task CLI: development task commands and plain REPL share configured runners, retained human decisions, scoped provider-free journal management, bounded output and acknowledged foreground shutdown
- Foreground task hosts: development integrations track actual participating controllers through existing composition boundaries, expose prompts only after public acknowledgement and preserve protection after uncertain effects
- Configured task hosting: development Rust hosts prepare configured task-capable storage, inspect safe snapshots with storage alone, and share explicit and automatic runners with truthful response availability and cleanup
- Task host inspection and cancellation: development Rust hosts read bounded redacted snapshots and typed pending prompts, distinguish cancellation requests from acknowledged cleanup, and preserve controller delivery and final-stage review
- Automatic task entry: development-only YAML state and selected-skill tasks share the existing controller, retained host decisions, bounded lifecycle events and acknowledged completion without replaying prepared work
- Task event streams: development-only Rust hosts observe bounded, default-redacted task execution, retained decisions and acknowledged outcomes with explicit foreground close and recovery-safe drop
- Task artifact validation: development profiles collect authorized file metadata or explicit host artifact projections with exact validation-proof freshness
- Task numeric telemetry: development completion gates consume acknowledged run-scoped observations across pause and reconstruction; missing, lossy and unmeasured metrics remain unknown
- Task recovery: development-only reviewed recovery preserves interrupted usage and effect commitments without replay, including cancellation-only reconstruction of prepared cursors
- Task persistence policies: development-only Rust profiles prepare restartable safe pauses and select a unique compatible startup checkpoint without consuming human decisions or adopting abandoned owners
- Task priced execution: development-only audited model and endpoint contracts reserve complete token ceilings and bounded internal retries, settling matching complete usage while retaining unknown commitments
- Task write capabilities: development-only local utilities and host-bound footprints preserve actual implementation ownership; retained question answers do not invoke ordinary UI handlers
- Task maintenance: development-only actor facts and relationships share task ownership, invocation accounting and original bounds through inline, parallel and background work
- Task speculation: development-only alternatives settle before winner effects, retain exact transition review and tool-batch pauses, and resume only genuinely uninvoked work without resetting allowance
- Task restoration: configured YAML, Rust and CLI hosts resume prepared SQLite tasks across processes with OS time evidence, preserved state and usage, fresh review and guarded preparation recovery
- Task controller scheduling: development-only standalone profiles enforce required stage/check ordering, bounded repair and retained replanning without repeating completed work or selecting interventions twice
- Task interaction profiles: development-only reject, policy-only and per-stage review settings execute without auto-approving required human decisions; final controller views reflect consumed allowance and selected decisions
- Task skill execution: development-only explicit skill entry preserves the admitted definition, inherited accounting and completed steps before continuing under the same task controller
- Task controller interaction: development-only stagnation, blockage and premature-finish questions plus limit questions/pauses retain exact work positions and require explicit responses or host limit revisions
- Task evidence: development-only frozen host revision sources bind validation and external waits to actual targets; explicit delivery-loss reports follow stop/fail policy without polling or replay
- Task host controls: development-only retained objective changes retire safe pending work, preserve audit/usage and canonical todos, and require explicit revision-bound continuation
- Task supervision: development-only lifecycle advancement/fix rewinds, controller replans and initial/reflection executable-plan adoption retain exact approval/rejection positions without proposal regeneration
- Standalone task execution: development-only foreground Rust invocation with runtime reservation, managed-attempt journaling, persisted message provenance and deadline-aware finalization; explicit and automatic scoped hosts share the same controller
- Task resource admission: development-only declared-priced reservations, logical write targets, shared child execution and todo authority, objective templates and initial skill continuation without replay; supported managed origins share admission
- Task interaction continuation: development-only clarification/confirmation, transition approval and rejection, script/actions/fallback and model-tool composition retain exact progress; shared targets defer new histories, explicit host stop closes safe pauses and host limit revision preserves pending work, without granting authority from serialized receipts
- Task broadcast continuation: development-only typed broadcasts retain recipient operations and ordered results under a live tool-message permit; ordinary broadcast and calls without a permit remain blocking
- Task recovery cleanup: development-only explicit host acknowledgement releases abandoned live protection after acknowledged host effect reconciliation, including interrupted terminal cleanup; automatic replay and arbitrary in-flight reconstruction remain unavailable
- Task checkpoint storage: development-only conditional in-memory and SQLite persistence with explicit ownership, recovery, cancellation and actor deletion safety; journal readability does not itself install executable reconstruction
- Task validation: development-only tri-state checks, tool/fallback/child observation continuation and external signals preserve post-turn controller progress; fixed host permits and single logical journal charges survive re-pause, without adding a second executor or inferring completion from unavailable evidence

### Changed
- SQLite storage: use a patched bundled SQLite for WAL databases without requiring a system installation
- Research comparison: check that current reads cover the services named in the active question before scoring the answer
- Task approvals: skip review requests for tools blocked by incomplete lifecycle stages
- Repository reports: distinguish omitted intermediate reports from inconclusive assessments and check requested final results separately from fresh file creation
- Domain example evaluations: select checks from the recipe so renaming a scenario cannot disable its acceptance report
- Host tools: independent tools no longer require built-in services by name; fixed validation and approvals remain bound to their actual implementation
- Tool registration: explicit duplicate tools fail agent construction instead of silently using the first implementation
- Display context: configure a relationship display-name path and use nested locale hints for approval messages without changing actor identity
- Auxiliary calls: fact, relationship and web extraction preserve the selected model’s settings and smaller output limits instead of forcing sampling defaults
- Reflection: require an explicit quality verdict and compare reported confidence at the configured precision without rounding it up to a pass; automatic review models return a JSON boolean
- Disambiguation: social, complete tool request and custom checks require a JSON boolean instead of interpreting prose as permission to skip clarification
- Follow-up disambiguation: recognize replies across languages without requiring a trailing question mark; custom skip models must return a boolean decision object for this condition
- Handoff routing: require an explicit stay or exact recipient ID instead of guessing from prose, and return the last recipient’s answer without another routing call when the transfer limit is reached
- Group decisions: directed speaker selection requires an exact participant ID, and malformed consensus replies no longer end or extend the conversation
- Group chat: reviewers approve only with a standalone approval marker, and invalid termination replies from a configured manager now return an error instead of guessing whether to continue
- Repository verification: repeated checks in the restricted runner require distinct passing calls on the current source
- Evaluation budgets: declare a suite-only generation default and reserve the output limit sent by each provider request
- Generation limits: ordinary requests defer to the provider by default; Anthropic Messages and hard cost admission require an explicit output bound
- Google authentication: bind official key sources to the official HTTPS origin and require dedicated credentials for custom endpoints
- Model output limits: Rust agent declarations use `Option<u32>` for `max_tokens` to preserve omitted limits and forward explicit Chat limits
- OpenAI Chat: preserve omitted sampling options, validate documented model and effort restrictions, and keep the compatible-server temperature default. Rust agent specifications use `Option<f32>` for `temperature`.
- Rust command compatibility: command response literals include a defaulted execution state; legacy exited observations remain compatible while ambiguous interruptions retain recovery protection
- Observation privacy: approval completion events retain decision states rather than free-form reasons, and tool arguments or copied failure bodies follow their respective disclosure opt-ins
- Rust memory compatibility: `MemorySnapshot` and `ConversationContext` literals include defaulted incomplete-history observations; custom memory implementations explicitly opt into restoring them
- Rust instruction compatibility: context source matches and skill cursor literals account for the new instruction source and retained prompt field
- Task execution defaults: new autonomous tasks omit cumulative count and time limits unless explicitly configured or host-bounded; ordinary chat and saved finite limits retain their contracts
- Code agent workflow: add checker-free read-only tasks, selected new-file creation, local per-task change observations and an explicitly cooperative revision option alongside scoped edits and bounded failed-check feedback
- Rust task approval compatibility: development `TaskHostPrompt::Approval` patterns include the retained `trigger` field; exact trigger data is sensitive
- Rust task time compatibility: development validation drives and final publications accept absent aggregate deadlines without bypassing live evidence, cancellation, conditional ownership or original explicit bounds
- Code agent settings: choose model output and checker time limits while denied or unavailable checks still require guidance
- Task validation: allow an exact command check to specify its attempt timeout within the host and tool policy limits
- Evaluation compatibility: development report schema 3 separates participant control results from parent turns, retains acknowledged evidence after interrupted foreground work and rejects task controls in chat-only JSONL
- Rust evaluation compatibility: scenario and turn literals add empty interaction collections; existing typed task fields, task-step variants and lifecycle categories retain their owning module paths
- TUI integration compatibility: low-level question, log and app constructors use bounded senders; modal literals include review scrolling and constructors remain the preferred interface
- Approval review: development task approvals expose the exact retained trigger to trusted local hosts and refuse approval when the CLI review display is truncated; existing context fields remain visible without tool-specific filters
- CLI command compatibility: development command matches include the task family while ordinary run, validation and evaluation retain their distinct result contracts
- Rust task hosting: development automatic tasks retain shared runtime state and explicit host access; finish fluent configuration before publishing retained controller handles
- Task validation names: development check IDs reserve the runtime journal namespace and reject collisions before ownership or execution
- Rust recovery compatibility: development task mutations add guarded reconciliation and cleanup-only claim/publication; custom stores opt into recovery and compatibility-aware candidate inspection
- Rust session metadata: the setter now returns an ownership-aware result, and ordinary session rebinding and actor deletion reject reserved task runtimes
- Rust recovery errors: exhaustive development storage-error matches distinguish clock continuity loss from actual admission deadline exhaustion
- Rust resource compatibility: development tool contexts add an optional admitted-footprint receipt, transparent tools forward combined preparation and response-only capabilities, and host footprint methods default to unsupported
- Rust task participation: custom hooks, storage, fact extractors and relationship evaluators declare captured providers through default-unsupported captured-provider capability methods; ordinary chat remains usable without opting in
- Rust restoration compatibility: development host reconstruction bindings and versioned manifests are explicit, custom task stores opt into guarded reconstruction writes, and legacy checkpoints require live preparation rather than automatic executable migration
- Rust controller compatibility: development premature-finish/limit literals add `on_unavailable`, pending-kind matches add `Limit`, and validator executors gain a defaulted capacity-preflight hook; serialized data still cannot restore live execution authority
- Rust validation compatibility: development evidence/scope/progress literals add validation dependency maps; executable driver round trips use `restore_retained` with a live predecessor, while JSON-only restore remains audit-only
- Rust task evidence compatibility: development final-checkpoint literals add a live evidence guard that custom stores must preserve at backend admission; validation drivers retain private monotonic bounds and use constructors rather than external struct literals
- Rust task host-control compatibility: development response/pending matches add `Continue`/`HostContinue`; stores gain certified no-write claim outcomes and opt-in objective control, and private checkpoints retain review and plan-adoption data without an executable migration promise
- Rust task checkpoint compatibility: development payloads add multi-call coordination, script/action/controller and non-tool interaction locations, observation child groups, fallback ancestry and deferred finalization; older runtimes are not guaranteed to decode them, and unchanged envelope versions do not promise executable restart
- Rust task execution compatibility: tools gain an additive typed task-execution bridge, and exhaustive development effect-state matches must handle acknowledged suspended message invocations without refunding consumed attempts
- Rust task continuation compatibility: development response and validation outcome matches add external signals and safe suspension, driver literals add parked observation data, and executors gain compatible asynchronous suspension acknowledgement; task stores gain default-unsupported paused limit control and host-control literals include original expiry bounds
- Rust task compatibility: message literals include optional provenance, actor/context mutation APIs report ownership errors, and additive provider billing, tool footprint and task-todo methods declare capabilities; existing serialized messages remain readable
- Rust configuration compatibility: typed autonomy fields, validation driver bounds and objective-bound todo identities require affected struct literals to be updated; these development additions are not the published stable API

### Fixed
- Tool approval: apply the default deadline to mandatory confirmations without allowing timeout approval to bypass them
- Research example: check the budget source and require full current coverage for catalog-wide comparisons
- Domain examples: require a matching ticket decision and action for completion, and reject reports left over from another task
- Repository CLI: distinguish intermediate failure reports from final command requirements and avoid prompting for edits already blocked by a failed check
- Task validation: distinguish invalid model replies from low scores and uncertain calls without repeating completed work
- Task CLI: let settled foreground operations exit when storage inspection takes longer than the display refresh interval
- CLI REPL: keep foreground session state out of caller poll frames to prevent stack exhaustion in nested task validation
- Task restoration clock: report the kernel call error or synchronization state and maximum error when configured restart rejects OS time evidence
- MCP transport security: bound HTTP JSON and error response buffering and enable certificate-verified HTTPS through native TLS
- Dependency security: refresh locked OpenSSL, rustls, and webpki versions to address TLS advisories
- Command lifetimes: keep output readers under the original work deadline and caller lifetime, with explicit uncertain effects after unconfirmed cleanup
- Default approval logging: omit approval bodies and rejection reasons while preserving exact local review and trusted execution records
- Task diagnostics: preserve partial-result and path-filter semantics, reject changed-query or fallback completion proof, and distinguish output limits from malformed host results
- Task resume errors: settle returned controller failures after acknowledged tool-batch continuation without replaying work, while interrupted interactions, uncertain effects and storage failures retain recovery protection
- File mutation effects: built-in file mutation tools validate limits before creating parent directories, remove only the directories they created and report any failure that may leave a change behind as an uncertain task effect
- Workspace file protection: ordinary file tool rejections no longer stop a guarded session or change its revision
- Long-task context: retain controller state and incomplete native history across compaction and context recovery without treating missing results as execution proof
- Task validation feedback: preserve host target revisions and completed hooks across one-shot feedback and capacity pauses without replay or stale provider results
- Task continuation: preserve legacy capacity-review identity and reject changed model-loop bindings before consuming pending work
- Task allowance display: distinguish unbounded wall time and show cumulative command and model usage alongside configured limits
- Native tool history: keep unsigned call and result batches intact during bounded memory retention and reject context overflow that cannot preserve them
- File mutation: preserve ordinary Unix modes, publish new files without replacing a raced destination, and retain uncertain task effects after unacknowledged create cleanup
- Command output: preserve bounded error tails and structured exit results when command logs exceed output limits
- File editing: show accurate authorized previews and mismatch hints, and refuse writes when the effect cannot be reported
- Default agent logging: omit message, response, tool argument and tool or skill failure text while preserving trusted hook records
- Task objective templates: explicit invocation accepts the same accepted-input aliases as automatic scope templates without mutable-context shadowing
- Evaluation request evidence: actual provider dispatch captures scripted skill and validation calls while preserving native requests, budgets and capability bindings
- Evaluation custody: task timeouts drain original work, retain files and stop retries after uncertain cleanup, while missing or truncated evidence cannot pass through negation
- Task host pause lifetimes: retire unserviceable volatile questions and reviews through acknowledged cleanup, preserve cancellation precedence and retain protection after failed or lost receipts
- Task reconstruction bounds: reject predictable intermediate-journal size failures before claiming a usable pause and compare registry membership independently of listing order
- Task pause acknowledgements: verify exact batch and composed checkpoint receipts before transferring revision, numeric-observation cursors or safe-pause ownership
- Task effect boundaries: recheck cancellation and clocks after final host proof, preserve acknowledged effects while rejecting late task credit, and retain ordinary timeout recovery and resumed-message history cleanup
- Task branch identity: pre-invocation cancellations retain correlatable branch identities and truthful dispositions without refunding consumed alternatives
- Task reconstruction clocks: distinguish backward UTC from expired allowance while preserving preclaim pauses and charged post-claim custody
- Task admission handoff: settle earlier ordinary maintenance without holding a gate needed by its callbacks, and preserve child operation attribution and optional failure policy across spawned work
- Task branch outcomes: preserve reviewed alternatives until actual adoption, distinguish uninvoked selection from no-match, and retire interrupted observations without replaying effects or erasing committed transitions
- Task provider lifetime: reject late synchronous results and post-acknowledgement success while preserving consumed attempts, original stream restrictions and proven pre-dispatch refunds
- Background maintenance: preserve tracked joins through cancelled drains and sibling failures, retain late admissions and preserve same-key inline-overflow ordering
- Actor maintenance: reject foreign runtime mutation during a task, exclude controller-only relationship interactions and propagate failed fact eviction instead of publishing a false authoritative cache
- Task restoration custody: cancelled preclaim capture preserves its usable pause, failed reconstruction does not leak owner cycles, and temporary participant retirement cannot clear newer ownership
- Task composition: preserve distinct repeated-child operations through pause and outcome acknowledgement, and unblock successors after settled optional nested failures without replaying completed work
- Task owner cleanup: interrupted child release can resume without inspecting or clearing a newer owner of an already released runtime
- Task checkpoint latency: reduce repeated recovery-data processing during nested continuation while preserving complete validation, exact receipts and original deadlines
- Task response admission: retain the original reviewed implementation and request deadlines through preparation and admission waits, use the actual pending child's timeout policy, and preserve exact timeout dispositions across later gates without transferring approval
- Task command evidence: approved replacement commands retain their actual execution records without proving success of the original validation command or changed working-directory, argv or environment operands
- Task skill bindings: retain the original state generation through prompt, tool, checkpoint, completion-credit, reflection and output waits without replaying completed effects or publishing stale success
- Task controller continuation: resume only the pending schedule/planner work, preserve parent capacity pauses after completed child delivery, and keep normal stage/repair work separate from forced continuation limits
- Task capacity continuation: preserve skill steps, native calls, model iterations and validator attempts across resource waits; publish no new executable pause after actual expiry and retain protection for uncertain acknowledgements
- Task proof eligibility: unavailable or stale metrics cannot prove absence or progress; derived validator and progress results retain exact upstream proof freshness across multiple host targets
- Task invocation admission: preserve original validation bounds and pinned host proof through tool/provider admission, child tasks and returned streams without refunding already dispatched work
- SQLite task cancellation: roll back orphaned transaction initialization before connection reuse so interrupted admission or refund cannot retain a write lock in the pool
- Independent validation: production SDK observations track actual nested and interrupted mutations, while retained restoration preserves the original live monotonic bound without enabling restart
- Task validation publication: recheck original deadlines, frozen target bindings and cached-result freshness after persistence waits, including reviewed stage credit and backend completion admission
- Task acknowledgement safety: reject inconsistent checkpoint receipts and retain runtime custody for ambiguous storage errors regardless of error variant
- Task checkpoint identity: preserve finite JSON numbers exactly across serialization so timing metadata and validation metrics do not spuriously invalidate retained checkpoints
- Task resume clocks: anchor active-interval markers to acknowledged storage time so UTC rollback cannot invalidate a resumed checkpoint or reset monotonic usage
- Task review admission: preserve original root/child deadlines and control bindings through claim, consumption and application waits while retaining explicit configured timeout-policy behavior
- Task objective handoff: preserve intervention limits, archive superseded validator attempts and reconstruct required-check eligibility without replaying completed work
- Task fallback recovery: retain retry position, original lifecycle and distinct hop evidence across message pauses without duplicate rate admission or stale approval rebinding; uncertain task timeouts cannot start fresh fallback work
- Task state actions: reject changed state bindings after awaited preparation before prompt dispatch, context publication or the next saved action
- Task clarification: development-only retained questions honor configured human-review deadlines and settle expiry without semantic replay; in-flight state changes preserve newer exchanges instead of clearing them
- Task validation continuation: preserve immutable attempt identity after mutations, reject oversized responses before claim, acknowledge signals before callback reentry and safely settle cancellation or expiry racing resume acknowledgement
- Task action continuation: preserve approval and rejection positions, original escalation input, processed skill context through re-pause and single finalization; exhausted or unavailable clarification cannot pass completion gates, and heap-owned boundaries protect default nested stacks
- Task message continuation: retain pipeline/concurrent/group/handoff/broadcast cursors and generated-child identity; capture all prior declared/model dispatches, validate dynamic group predecessors and reject ancestor-source waits without replay or premature reentry
- Task limit revision: keep controller and admission ceilings consistent, reject expired backend control writes and invalid acknowledgements, and preserve live pauses after proven non-writing refusal
- Task checkpoint reads: serialize snapshot delivery with shared updates so parallel participants do not spuriously stop with ownership conflicts
- Task registry: retain actual registered instances through task cleanup and blocking SDK preparation, including unstarted manager/synthesizer agents and late-registered targets; prevent removal and admission races without granting execution authority
- Task broadcasts: preserve optional dependency failure policy across spawned recipients and return results in stable registry-ID order
- Interrupted turns: dropping a pending state re-dispatch no longer leaves later messages and response hooks attached to the abandoned turn
- Shared model providers: concurrent requests retain their own prompt and model settings through dispatch and stream opening, including extra fallback settings and exact configuration cache matching

## 1.1.2 - 2026-10-11

### Fixed
- Redis cleanup: preserve snapshots changed after expiry inspection and count only sessions actually deleted

## 1.1.1 - 2026-10-05

### Fixed
- Evaluation execution: reduce nested construction stack usage to avoid stack overflow in affected embedded suite and reset/retry paths without requiring enlarged thread stacks

## 1.1.0 - 2026-10-05

### Added
- Auxiliary model routing: typed router defaults and role-specific aliases cover state, skills, processing, reasoning, memory, orchestration, spawning, web extraction, approval text, and evaluation judges

### Changed
- Rust configuration compatibility: 1.1 includes a one-time approved source-breaking change for router selectors and four local alias fields, with migration guidance; scalar YAML selection remains legacy
- Hierarchical child snapshots: loaded skill declarations are saved inline in a persistence-only spec copy, and retained-child routing differences fail before restore mutation

## 1.0.11 - 2026-09-27

### Fixed
- Planning tool scope: failures to resolve effective tool availability now stop before planner invocation instead of exposing all registered tools

## 1.0.10 - 2026-09-27

### Changed
- Judge responses: default evaluation judges now require the complete response to be valid JSON; lenient Rust configuration still accepts embedded JSON and owns raw-response retention
- Specialized LLM fallback: transient network, rate-limit, and selected server errors retry one specialized capability call with the primary provider while configuration, parsing, terminal, and non-transient errors remain unchanged
- Tool provider descriptors: duplicate or foreign-owned canonical IDs reject the complete registration or refresh even when an executable tool is unavailable

### Fixed
- Tool provider registry: registration, refresh, removal, aliases, snapshots, and version evidence publish atomically; same-provider refreshes serialize and stale registrations cannot overwrite replacements
- Reflection overrides: state-specific evaluation gates, criteria, evaluators, and retry limits now remain consistent through the complete response reflection loop
- Disambiguation context: configured history, state, and tool visibility now applies to detector, skip, and clarification model requests without weakening state ownership or local state checks
- Evaluation privacy: malformed judge result errors no longer include model-supplied values

## 1.0.9 - 2026-09-24

### Fixed
- Required runtime context: blocking and streaming turns now reject missing required keys before model work; failed context initialization can be retried on the next turn

## 1.0.8 - 2026-09-19

### Added
- Streaming actor context: RuntimeAgent::chat_stream_events_with_actor_context runs one event-stream turn with turn-scoped actor identity, mirroring chat_with_actor_context

### Changed
- Streaming buffering: turns with reflection enabled or auto, or with reasoning mode cot or react, buffer the main response so provisional chunks match the committed content; the auto-reflection judge is no longer consulted before the response exists

## 1.0.7 - 2026-09-19

### Fixed
- Streaming recovery: the main streaming provider call now applies the configured LLM retry and `on_failure` fallback policy when opening the stream; failures after the first visible delta remain terminal
- Speculative branches: when skills are defined but no skill branch is scheduled (`speculative_skill_routing` off, capacity, or schedule failure), skill selection runs serially after transition routing resolves instead of committing a main draft that bypasses skills; parallel transition speculation is preserved
- Buffered streaming routing: `buffer_until_routing_done` falls back to the serial path when reasoning is enabled, and resolves skill selection before releasing the buffer when skills are defined, so committed responses match blocking execution
- Streaming transitions: post-response transitions with regeneration disabled no longer emit the committed content a second time
- Streaming input rejection: rejected input finalizes the turn as an authoritative response instead of a stream error, matching blocking execution
- Streaming clarification metadata: event-stream `Final` responses for disambiguation questions carry the same options and detection metadata as blocking responses
- Streaming skill clarification: confirmation questions are recorded in memory under the same condition as blocking execution
- Streaming preflight: pre-response deterministic transitions run under `buffer_until_routing_done` as well as `preflight_only`
- Streaming tool events: `ToolCallStart` is emitted in admission order before results; memory write failures surface as stream errors instead of being ignored

### Changed
- Runtime internals: blocking and streaming loops share tool-call handling, post-loop application, skill commit, and the disambiguation gate

## 1.0.6 - 2026-09-13

### Changed
- Google provider ownership: normal `provider: google` execution now uses the framework's first-party GenerateContent and text-SSE adapter, while the low-level `build_llm()` compatibility escape hatch retains the upstream backend
- Native tool history: replay-bearing provider state is preserved as an opaque signed exchange across runtime, memory, snapshots, record/replay, and committed speculative or streaming paths without widening tool authorization
- Google usage reporting: completion usage includes reported thinking tokens, and streamed cumulative usage is settled once at terminal completion

### Fixed
- Google native tool continuation: Gemini function-call `thoughtSignature`, original part ordering, call IDs, and correlated function responses are returned on subsequent requests instead of being dropped before the second model iteration
- Native history safety: malformed, truncated, or evicted active exchanges fail before continuation or tool replay; incomplete prior turns are projected without re-executing their tools
- Native history privacy: replay state is removed before non-Google fallback requests and first-party observation payloads while provider-input token estimates still account for the original request
- Evaluation guardrails: hard budget failures and cassette record/streaming contract failures remain terminal instead of being hidden by retry or fallback
- Google streaming: premature SSE EOF, malformed frames, blocked candidates, and partial function calls terminate without promoting a successful final response or executing parsed tool text
- HTTP/2 transport: prevents unbounded memory growth from streams containing excessive empty DATA frames

## 1.0.5 - 2026-08-15

### Changed
- TUI dependencies: updated Ratatui, Crossterm, and the maintained textarea package, removing the transitive unmaintained `paste` and vulnerable `lru` versions

### Fixed
- Error recovery retries: main LLM max_retries now counts retries after the initial attempt, matching its public meaning and tool recovery behavior
- Tool timeouts: security, recovery, and call-level limits share one validated range, the narrowest cap drives both deadline and timer, and invalid post-approval classification retains terminal non-execution evidence
- Tool fallback recovery: canonical cycle detection is rechecked after final resolution, cancellation remains terminal, and a fixed hop limit prevents recursive fallback chains from invoking tools without bound

## 1.0.4 - 2026-08-09

### Changed
- Root turn ownership: blocking and streaming calls on one runtime serialize through finalization or stream drop while nested ownership cycles fail before waiting
- Tool timeouts: each admitted tool invocation and safely retried invocation receives an independent timeout and deadline after approval and resource waits
- Evaluation observability: turn assertions use only events retained since that turn began instead of cumulative manager history

### Fixed
- Streaming clients: the CLI and TUI report incomplete event streams, cancel pending delivery when the UI closes, and ignore late terminal events from abandoned turns
- Tool availability: unavailable command, diagnostics, and web search requests stop before approval and are rechecked before execution
- Root turn reentry: response hooks, concurrent orchestration, and registry broadcasts reject same-runtime ownership cycles instead of waiting indefinitely
- Tool fallback evidence: failed original requests complete their own hooks and execution records before fallback execution begins

## 1.0.3 - 2026-08-09

### Added
- Streaming final responses: event streams expose authoritative committed content, metadata, and tool-call records while legacy chunk streams remain compatible

### Changed
- Streaming clients: evaluations, the CLI, and the TUI use finalized responses while retaining live content, tool, state, and error events

## 1.0.2 - 2026-08-08

### Changed
- Web fetch cache: process-local responses use bounded retention, checked storage-time expiry, and per-response byte limits across redirects

### Fixed
- Disambiguation confirmation: state-level confirmation keeps clarified requests pending until explicit agreement, invalidates stale and in-flight ownership on reset, restore, timeout, or state change, and preserves configured stop or escalation behavior
- Process sanitization: router prompts use explicit PII names and require complete replacement so multiword types such as credit card numbers are not collapsed into ambiguous labels
- Web fetch approval: approval-required initial domains execute only with approved or modified context evidence while redirects requiring separate approval remain blocked

## 1.0.1 - 2026-08-08

### Changed
- Tool scope: runtime and nested state scopes only narrow declared grants, and state changes invalidate stale final admission before invocation

### Fixed
- Filesystem containment: missing roots and dangling symlinks use resolved workspace-aware checks while deny, unavailable, and approval restrictions remain fail-closed
- Result limits: built-in `max_results` inputs and per-tool policy reject zero instead of returning no results or silently raising it to one
- Web fetch cache: cached responses obey the current effective redirect limit and incompatible redirect chains are fetched again under the stricter call

## 1.0.0 - 2026-08-02

### Added
- HITL evaluation: deterministic fixtures and assertions cover approval, rejection, modification, timeout, unavailable handlers, localized prompts, and execution outcomes
- Eval isolation: each attempt receives isolated workspace and storage values without touching configured source paths
- Eval network fixtures: real HTTP and web fetch behavior can use attempt-local or no-socket routes while retaining security checks
- LLM eval evidence: sequenced outcomes and request assertions cover retry, memory, persona, reasoning, and plan execution without serializing sensitive requests
- Eval provider budgets: scenarios enforce shared limits for LLM calls, tokens, and configured provider cost across aliases, resets, and retries
- Eval attempt cleanup: runner-owned temporary workspaces are removed after completion, failure, timeout, or cancellation
- Mutation evidence: filesystem mutations report whether an operation was performed and keep planned effects separate from applied effects
- Storage capabilities: backends report supported persistence behavior and unsupported operations fail explicitly instead of returning successful empty results
- Tool choice: optional auto, required, specific, and none selection uses native provider requests where available and one bounded prompt correction elsewhere

### Changed
- Evaluation execution: mocked built-in tools retain their schemas and safety behavior, while failed turns preserve partial responses and structural evidence
- YAML and eval validation: fixed framework objects reject unknown fields, unused provider sections and HTTP context cache settings now error instead of being accepted without effect, empty assertions and zero selections fail, replay misses error, and provider-backed modes require authorization
- Agent and spawner construction: rewritten specs retain resource directories, shared providers remain authoritative, and all child paths use fail-closed admission and capacity checks
- Skill and routing results: successful skills retain their selected identity, and disambiguation applies intent clarity and effective subsystem thresholds consistently
- State lifecycle: first arrival runs entry behavior and later returns run reentry behavior
- Context and web fallback: callback context resolves by its YAML name, and unavailable web search remains no-socket and suggestion-only
- Mutation and memory defaults: filesystem mutations execute unless preview is explicit, while compacting memory enforces recent retention with deterministic progress
- Storage and restore contracts: backend tiers are explicit, namespaced data remains isolated and migratable, and parent-child topology commits or rolls back with session identity
- API compatibility: framework errors are non-exhaustive, invalid child prefixes fail during configuration, and detached child records require explicit construction
- Configuration API: removed inert provider configuration types, facade exports, and the unused provider-presence helper instead of preserving Rust APIs with no runtime effect
- Minimum Rust version: published crates and the CLI require Rust 1.88 or newer

### Fixed
- Web fetch addressing: non-public and special-use destinations are blocked before the default transport binds to validated addresses with proxy-side hostname resolution disabled
- Storage readiness: blocking and streaming turns stop before execution when configured persistence capabilities are unavailable
- Namespaced persistence: filtering, deletion, actor data, and legacy sessions no longer leak, collide, or silently lose scoped data
- SQLite consistency: snapshots, metadata, tags, and privacy deletion commit atomically and survive reopen
- Redis session indexes: expiration, ownership changes, deletion, and legacy migration remain consistent under one server-side boundary
- Filesystem replacement: committed copy and move replacements report truthful mutation evidence when backup cleanup fails
- Speculative streaming: cancelled provider branches are dropped before committed redispatch so they cannot retain shared provider resources

## 1.0.0-rc.16

### Added
- Tool identity: canonical IDs, aliases, versioned registries, safety classification, and structured evidence make tool calls stable and auditable
- Workspace tools: glob, grep, file inspection, diagnostics, and bounded Git status and diff provide safe local investigation
- Host utilities: ask_user, todo, and sleep support interactive questions, session tasks, and bounded waits with explicit fallback behavior
- File mutation: write, edit, patch, copy, move, and delete support dry-run review, path policy, read-before-write checks, and bounded traversal
- Command execution: exact argument allowlists, working-directory and environment policy, and bounded output provide controlled process execution
- Tool security: domain, path, command, operation, and result limits fail closed when required policy information is unavailable
- Tool context: custom and built-in tools receive consistent permissions, limits, cancellation, host configuration, and execution evidence
- Runtime controls: hosts can override tool security, effective scope, emergency denial, and cancellation without changing agent definitions
- Web retrieval: web fetch and web search provide policy-aware network access, redirect and address safety, bounded results, and unavailable fallbacks
- Evaluation workflow: deterministic mocked checks and opt-in live smoke checks cover safe tool discovery, denial, fallback, and dry-run behavior

### Changed
- Tool grants: omitted or empty top-level grants expose no ordinary tools, while states and generated features can only narrow or explicitly opt in
- Tool execution: model, skill, state, plan, fallback, and manual calls apply the same security, approval, timeout, recovery, and evidence rules
- Execution safety: side-effecting calls are serialized by resource and non-idempotent calls are not retried unless explicitly safe
- Web fetch cache: cached responses are revalidated against the active security policy before reuse
- Tool prompts: compact schemas reduce prompt size without changing the canonical input contract
- TUI interaction: ask_user calls use the interactive modal flow and return the selected answer to the running agent

### Fixed
- File mutation: edit no-match failures are explicit, and patch dry runs enforce delete and parent-path policy checks
- Command safety: command execution fails closed when no matching allowlist binding is configured
- Spawned execution: parent and child runtimes share safety locks for cross-tool serialization
- HITL modifications: changed tool arguments are rechecked against security policy before execution
- Repository safety: raw Git metadata paths are blocked while bounded repository tools remain available
- Tool admission: approved calls are re-prepared and revalidated against current identity, scope, policy, availability, control generation, and resource locks before atomic rate admission
- Tool fallback: primary resource locks are released before fallback re-enters the shared authorization and execution path
- Resource locking: path mutations and unbound side effects use conservative shared locks with deterministic acquisition, cancellation cleanup, spawned-runtime sharing, and hook-safe release
- Patch transactions: pre-apply conflicts and rollback conflicts preserve external changes instead of silently overwriting them
- Eval recording: cassette destinations are preflighted before provider calls and shared writers serialize JSONL records across aliases
- Speculative scheduling: deterministic routes preserve low budgets and exhausted reservations fall back to the serial path

## 1.0.0-rc.15

### Added
- Runtime optimization: disabled-by-default policy block for pre-response routing, background maintenance, bounded runtime work, and speculative branches
- Transition timing: pre-response and parallel transition timing with response-dependency safety checks
- Pre-response routing: deterministic guard and resolved-intent routes can skip stale old-state responses
- Background maintenance: facts and relationship updates can run inline parallel or background with task-aware freshness waits
- Speculative branches: bounded main drafts, parallel transition decisions, skill routing, auto reasoning, and buffered streaming routing
- Branch observability: committed, discarded, failed, and cancelled branch outcomes expose status, winner, optimization, commit behavior, and speculative dimensions
- Evaluation coverage: no-key runtime optimization suites cover pre-response routing, speculative branches, losing tool drafts, reasoning decisions, and buffered streaming
- Rust API: runtime optimization policy types and TransitionTiming are re-exported for host configuration

### Changed
- State transitions: selection, approval, commit, and fallback are separated so side effects happen only after the winning path is known
- Turn lifecycle: user-message commit, response finalization, post-turn maintenance, and redispatch cleanup share one root-turn path
- Speculative scheduling: branch task capacity and speculative LLM budgets are bounded and support partial scheduling under low caps
- Streaming optimization: buffered routing is scoped to response-independent parallel state transitions and emits committed output only
- Speculative scheduling: plain drafts commit only when they preserve the equivalent serial reasoning path
- Runtime optimization examples: speculative examples now enable branch observability reports for committed, discarded, failed, and cancelled outcomes
- Orchestration voting: vote extraction can run with bounded concurrency while preserving declaration-order tie breaking
- Documentation: roadmap, website docs, examples, and guides describe runtime optimization and speculative branch behavior as one release

### Fixed
- Pre-response safety: staged extractor context and user memory are not committed when route approval rejects
- Background maintenance: completed task errors are preserved until flush and overflow errors surface according to policy
- Transition timing: post-response guard or intent transitions no longer run as pre-response routes
- Tool approval lifecycle: rejected tool terminal outcomes run shared finalization in blocking and streaming paths
- Losing branches: discarded drafts cannot write memory, execute parsed tool calls, mutate context, fire response hooks, or leak streaming output
- Branch telemetry: failed, cancelled, and discarded branches preserve exact safe dimensions including speculative labels
- Auto reasoning: judge failures and reservation exhaustion no longer appear as committed none decisions
- Reasoning preservation: forced reasoning modes skip plain speculative drafts, and low-cap auto reasoning falls back to the serial judge path
- Skill routing: low-cap speculative skill routing falls back to serial skill routing instead of reporting no match
- Root-turn cleanup: blocking and streaming errors reset root-turn state before the next turn
- Buffered streaming: main branch failures finalize telemetry before stream errors are returned
- Buffered streaming: buffer capacity is enforced only while routing is unresolved

## 1.0.0-rc.14

### Added
- Evaluation framework: YAML and JSONL suites can test agents through the normal runtime path with assertions and CI reports
- Evaluation fixtures: mock tools, context overlays, local HTTP routes, and mock, replay, record, or real LLM modes are available for suites
- Evaluation judge: optional semantic scoring can use a configured LLM while deterministic assertions remain rule-based
- Evaluation examples: no-key suites cover basic chat, multi-turn, streaming, and observability, with a live real-LLM suite for explicit smoke tests

### Changed
- Evaluation output privacy: default reports redact inputs and responses and omit raw turn evidence from machine-readable artifacts
- Evaluation execution: suites now validate configuration before running and can run scenario-isolated cases concurrently
- Evaluation storage: file and SQLite eval runs use isolated temporary storage before spawned agents are configured

### Fixed
- Evaluation no-op fields: metadata, facts, relationships, orchestration, observability, judge aliases, streaming, mock server, and scenario timeout settings now have explicit behavior
- Evaluation CLI validation: invalid tag modes, incompatible LLM fixture overrides, and output write failures now exit with configuration errors

---

## 1.0.0-rc.13

### Added
- LLM capability overrides: YAML can declare function calling, vision, and JSON mode support for providers and OpenAI-compatible servers, and those overrides now drive capability checks
- Ollama provider options: YAML can pass context window, GPU layer, and keep-alive settings through native Ollama provider config, with named values merged into request bodies
- Multi-provider routing facade: multi-LLM routing is available through the main crate without a direct provider-crate dependency
- Observability and tracing: YAML can collect privacy-safe latency, token, cost, trace, report, CSV, raw event, and Prometheus text metrics across chat, skills, process stages, facts, relationships, HITL, reasoning, and orchestration
- Observability pricing files: JSON and YAML pricing tables can be shared across agents with inline overrides

### Changed
- Observability privacy: approval metadata, tags, and errors are stored as safe labels or redacted summaries instead of debug strings
- Observability reporting: reports and exports drain pending events before metrics are read

### Fixed
- Ollama errors: invalid extra body shapes are rejected and connection or model failures show actionable serve and pull hints
- Observability provider coverage: process, spawner, and auto-spawned agent paths no longer bypass observed providers
- Observability attribution and trace continuity: process stages, clarification calls, delegation, registry broadcast, and concurrent orchestration now keep distinct purpose labels and connected traces
- Observability config and export: token count flags, pricing files, unknown-price error tagging, JSON raw events, Prometheus labels, and JSON export path collisions now behave as documented
- Observability privacy leaks: errors, tags, approval triggers, and approval results no longer expose raw details by default

---

## 1.0.0-rc.12

### Added
- Relationship memory: actor-scoped trust, sentiment, familiarity, rapport, custom dimensions, and notable events with prompt and context injection
- Relationship persistence: relationship state now survives across sessions in SQLite and full session snapshots
- Relationship commands and panel: inspect and adjust current actor relationship state in the REPL and TUI
- Two-sided relationship model: track agent-to-actor and perceived-actor-to-agent scores with a derived mutual view
- Actor-aware inter-agent context: spawned agents and orchestration flows preserve the original actor identity for facts and relationship memory
- Relationship prompt budgeting: token budgeting can reserve prompt space for relationship memory
- Perspective-aware relationship updates: REPL and TUI can update agent-to-actor or perceived-actor-to-agent directly
- Runtime observability: successful fact extraction and relationship updates now emit info-level logs with actor and update details

### Changed
- Two-sided relationship evaluation: automatic updates now write only the two stored perspectives while mutual remains a derived read-only view
- Relationship prompts and displays: two-sided prompt text now shows stored perspectives without duplicating the derived mutual view
- Actor-scoped memory isolation: facts are cached per actor and relationship context is rendered per turn to avoid leakage across actor switches and agent handoffs
- Relationship display: REPL and TUI label mutual values as derived and provide clearer two-sided inspection

### Fixed
- Relationship evaluator parsing: missing perspective or confidence no longer silently defaults to agent-to-actor or disappears at zero confidence
- Two-sided relationship updates: derived mutual proposals are rejected instead of being applied as stored relationship changes
- Unicode safety: Korean and other multibyte text no longer panics logging, previews, or memory summary rendering in relationship and actor-memory flows
- Relationship evaluator diagnostics: skipped proposals now surface clearer logs for low confidence, unknown dimensions, and invalid perspectives

---

## 1.0.0-rc.11

### Added
- Actor memory: cross-session identity via --actor flag or from_context path; returning actor's facts load automatically before the first turn without any application code
- Key facts extraction: router LLM extracts structured facts after each turn, persists to SQLite, and injects them via {{ actor_facts }} in the system prompt
- Session metadata: memory.session block for static tags and TTL on sessions; /cleanup removes sessions past their TTL
- Key facts dedup: exact mode (Levenshtein with same-category and cross-category thresholds) and llm mode (prompt-based semantic dedup)
- Actor identity: switching actors mid-session invalidates the cache and loads the new actor's facts on the next turn
- token_budget.allocation.facts: controls the injected fact block token size, overriding injection.max_tokens when set
- Actor memory hooks: on_facts_extracted, on_actor_memory_loaded, on_session_created, on_sessions_expired
- CLI --actor <ID> flag: sets actor identity at startup
- REPL /actor, /actor set, /actor facts, /actor delete commands
- REPL /facts and /facts extract commands
- REPL /sessions --actor and /sessions --tag for filtered session listing; /cleanup for TTL-based session removal
- REPL /memory extended with actor identity and cached fact count
- TUI: status bar shows active actor ID; facts panel shows live fact entries for the current actor
- TUI: /actor, /facts, /sessions, /cleanup slash commands and autocomplete wired for all actor memory commands
- Extraction errors visible by default: ai_agents_facts=warn added to the default tracing filter; post-turn [facts] notification shows how many facts were extracted each turn

### Changed
- Actor memory: streaming and blocking chat paths share the same actor loading, fact extraction, and session lifecycle
- Storage: AgentStorage extended with 9 methods for session metadata and actor facts; FileStorage and RedisStorage compile unchanged using no-op defaults
- Key facts: fact eviction is now durable; evicted facts are deleted from storage, not just dropped from the in-memory set

---

## 1.0.0-rc.10

### Added
- TUI: ratatui alternate-screen interface starts automatically on interactive terminals; use --plain to force the line REPL
- TUI status bar: agent name, version, current state, token budget percentage, and thinking spinner
- TUI side panels toggled with F1-F8: Help (commands), States (machine visualization), Memory (token budget), Context (values), Tools (last call), Persona (identity), Facts, Agents (spawned registry)
- TUI HITL modal: approval requests appear as an overlay dialog so the user can approve or reject without leaving the chat
- TUI streaming: tokens appear in real time with tool calls and state transitions shown inline in the chat
- TUI log rendering: tracing events captured and shown as dim cards in the chat timeline instead of writing raw text to the terminal
- TUI themes: 11 color themes (dark, light, one-dark, catppuccin-mocha, dracula, tokyo-night, vscode-dark, nord, gruvbox-dark, one-half-light, github-light) selectable via --theme flag, metadata.cli.theme YAML field, or Ctrl+T cycling at runtime
- TUI command completion: typing / opens a floating popup listing all slash commands with descriptions; Tab fills, Enter executes, Up/Down navigates
- CLI --context and --context-file flags: inject runtime context values at startup without writing Rust code
- REPL /context set and /context unset commands: modify context values during a session
- REPL /info command: shows agent name, version, skill count, and current state

### Changed
- TUI startup hints displayed as a grouped block with > prefix markers and distinct italic styling, separate from system messages
- TUI default tracing level is WARN in TUI mode; set RUST_LOG=info for verbose output
- RGB themes fill the terminal background with their own color for consistent appearance across terminals; ANSI themes (dark, light) defer to the terminal's native background

### Fixed
- TUI log corruption: tracing output no longer writes raw bytes into the alternate screen in TUI mode
- TUI input area: typed text clears correctly after pressing Enter instead of persisting on screen
- TUI agent responses: consecutive blank lines from LLM paragraph breaks are stripped; blank line separators appear only when the message role changes


---

## 1.0.0-rc.9

### Added
- Agent persona: structured identity, traits, goals, secrets, evolution, and templates via a top-level persona block in YAML
- Persona prompt injection: identity, traits, goals, and backstory are rendered into the system prompt automatically and preserved across all prompt_mode values
- Context-conditional secrets: secrets are revealed only when typed matcher conditions pass against runtime context
- Persona evolution: mutable persona fields can change over time with audit history, with optional LLM-driven updates behind double opt-in
- Persona persistence: persona state is saved and restored as part of session snapshots
- Agent hooks: persona evolution and secret reveal events are exposed through AgentHooks
- Reasoning: plan reflection loop with on_step_failure handling and max_replans is now active
- Reasoning: multi-step plan results are synthesized into a coherent final response

### Changed
- AgentSnapshot now includes an optional persona field with backward-compatible loading

### Fixed
- Reasoning: max_iterations now caps the reasoning loop at the lower of the agent-level and reasoning-level limits
- Reasoning: reflection.pass_threshold now requires both a PASS verdict and confidence at or above the threshold
- Reasoning: state-level reasoning.output, planning config, and max_steps overrides are now respected at runtime
- Reasoning: planning.available.tools and planning.available.skills now filter the planner prompt to the specified IDs
- Reasoning: plan status now reflects step failures instead of always reporting as completed
- Reasoning: planner prompts now include tool descriptions and argument schemas so the LLM generates valid tool arguments
- Reasoning: tool steps with dependencies now use LLM-driven argument generation instead of brittle template substitution
- Orchestration: post-transition re-generation now re-enters full dispatch so transitions into orchestration or reasoning states activate the correct handler in the same turn


---

## 1.0.0-rc.8

### Added
- Orchestration: five coordination patterns (router, pipeline, concurrent, group chat, handoff) as declarative state configs or LLM-invoked tools
- Orchestration: delegate states forward messages to registry agents with context mode (input_only, summary, full) controlling how much parent history reaches the sub-agent
- Orchestration: context_mode field on all four non-delegate patterns forwards parent conversation history to sub-agents across turns
- Orchestration: group chat with four styles (brainstorm, consensus, debate, maker-checker), LLM-directed speaker selection, manager.agent for custom termination and turn control, participant roles in prompts, and consensus auto-detection
- Orchestration: concurrent execution with aggregation strategies (voting, llm_synthesis, first_wins, all), weighted voting, tiebreaker (first, random, router_decides), and on_partial_failure (abort, proceed_with_available)
- Orchestration: pipeline with per-stage Jinja2 templates, named stage references via stages.<agent_id>, and minijinja rendering
- Orchestration: handoff with structured JSON decisions (action, confidence, reason) and fuzzy text fallback
- Orchestration: maker-checker on_max_iterations supports accept_last, escalate, and fail
- Orchestration: auto-spawn build-time validation fails with a clear error when referenced agents are missing
- Orchestration: five tool implementations (route_to_agent, pipeline_process, concurrent_ask, group_discussion, handoff_conversation) registered via orchestration_tools config
- Orchestration: structured results stored in context.orchestration after each run, accessible in Jinja2 templates and guard conditions
- Orchestration: all input templates expose user_input and context.<key> variables consistently
- Orchestration: lifecycle hooks for delegate, concurrent, group chat round, pipeline stage, and handoff events
- LLM config: timeout_seconds, reasoning, reasoning_effort, reasoning_budget_tokens as first-class YAML fields with merge support
- LLM builder forwarding: resilient transport settings, Azure config, extra_body escape hatch, OpenAI web search, and xAI search params read from YAML extra fields
- Disambiguation: skill-level overrides with required_clarity enforcement fire at runtime after skill routing
- Disambiguation: LLM-based detection of clarification abandonment and topic switches during pending clarification

### Changed
- LLM config: reasoning_effort promoted from extra-only to a first-class field with backward-compatible fallback

### Fixed
- Disambiguation: detection threshold was overridden by the LLM is_ambiguous boolean, causing false positives on clear inputs
- Disambiguation: clarification_templates with custom keys were silently ignored
- Disambiguation: required_clarity fields were not enforced, allowing unrequested fields in clarification
- Disambiguation: answering_agent_question skip condition fired on any assistant message ending with a question mark instead of checking semantic relevance
- Disambiguation: max_attempts off-by-one produced one extra exchange
- Disambiguation: skill-level pending state was cleared before the runtime read it, silently falling through to re-routing

## 1.0.0-rc.7

### Added
- Dynamic agent spawning: create and manage child agents at runtime from YAML templates or LLM-generated specs, with shared LLMs, storage, shared context, spawn limits and  tool allowlists
- Spawner template metadata: spawn_agent (rename from `generate_agent` in rc.16) tool auto-discovers template names, descriptions, and variables so the LLM selects the right template without system prompt instructions
- CLI session persistence: /save, /load, /sessions, /delete commands with spawner-aware cascading that persists the full multi-agent graph
- CLI HITL approval handler with multi-language support, configurable via metadata.cli.hitl
- Error recovery wiring: fallback_llm, fallback_response, tool skip, and tool fallback actions now execute at runtime
- State machine: on_reenter action, regeneration control, transition cooldown, dead state detection, LLM-based context extractors, and per-state process pipeline override
- Build-time tool validation: agent build fails if YAML declares tools not registered in the tool registry

### Changed
- Spawner templates support file path references alongside inline strings
- HITL approval returns a full result type instead of boolean, and Modified arguments are merged into the tool call

### Fixed
- Exists and Compare guards were ignored during YAML parsing due to variant ordering in ContextMatcher
- Context extractor dotted keys were stored flat instead of nested, and guard comparison did not coerce types between strings and YAML booleans or numbers
- Tool result messages did not include the tool name, and assistant tool-call messages were not stored before execution
- HITL checks used display names instead of tool IDs, approval messages showed raw template syntax instead of rendered text, and LLM-based message fallback failed when the router LLM was missing
- Spawner shared_storage was deserialized but silently ignored at runtime
- SqliteStorage failed to open when parent directories did not exist

## 1.0.0-rc.6

### Added
- MCP integration via rmcp v1.2 SDK: each MCP server exposed as a single builtin tool with function dispatch (stdio, HTTP, SSE transports)
- MCP view tools: named function subsets of an MCP server registered as separate tools for per-state scoping, sharing the parent connection
- MCP per-function HITL via security.hitl_functions, enforced uniformly across parent and view tools
- OpenAI-compatible and OpenRouter provider types with base_url and api_key_env YAML fields
- Agent-level tool scoping: tools field controls which tools the LLM sees
- Parallel tool call support end-to-end: prompt, parser, and executor
- CLI crate with reusable REPL, tracing init, and YAML-first workflow
- Reasoning effort passthrough (low, medium, high) for supported providers
- Custom CLI command callbacks via on_command builder method

### Changed
- Streaming path now has full feature parity with blocking chat
- Examples moved to independent workspace grouped by feature area
- CLI REPL commands now require / prefix
- HttpTool always available: http-tool feature gate removed
- LLM config fields (temperature, max_tokens, top_p, base_url) forwarded from YAML to providers
- System prompts passed via builder.system() instead of user-message conversion

### Fixed
- Tool scoping: LLM prompt, disambiguation, and planning now respect declared tools
- Context manager initialization was never called on startup
- Skill loader relative file path resolution against YAML directory instead of CWD
- Parallel tool call parser now handles JSON arrays
- Streaming final chunk sentinel with is_final and finish reason
- Post-transition tool calls were returned as raw JSON text instead of being executed

## 1.0.0-rc.5

### Added
- First release of the rewritten framework (previously published as 0.x)
- Intent disambiguation: LLM-based ambiguity detection, clarification generation, multi-turn resolution
- State/skill-level disambiguation overrides with configurable thresholds

## 1.0.0-rc.4

### Added
- Reasoning modes: none, chain-of-thought, ReAct, plan-and-execute, auto (LLM selects)
- Reflection: LLM self-evaluation with criteria, retry on failure, configurable thresholds
- Per-state and per-skill reasoning/reflection overrides

## 1.0.0-rc.3

### Changed
- Split monolithic crate into workspace architecture (17 crates)

## 1.0.0-rc.2

### Added
- Tool provider system and aliases for extensible tool support

## 1.0.0-rc.1

### Added
- CompactingMemory with auto-summarization and token budgeting
- Storage backends (SQLite, Redis) with YAML integration

## Pre-RC (initial development)

### Added
- YAML-defined agents with system prompt, tools, skills, and behavior in one file
- Multi-LLM support with aliases (default, router, evaluator) and auto-fallback
- Skill system with LLM-based intent routing and multi-step execution
- State machine with hierarchical states, LLM-evaluated transitions, guards, entry/exit actions
- Dynamic context injection from runtime, file, HTTP, env, and callback sources
- Template rendering with Jinja2-compatible syntax (minijinja)
- Built-in tools: calculator, datetime, JSON, random, HTTP, file, text, template, math
- Conditional tool availability: context, state, time, semantic, and composite conditions
- Streaming with real-time token streaming and tool/state events
- Parallel tool execution with configurable concurrency
- Agent hooks for lifecycle events (message, LLM, tool, state, error, response)
- Human-in-the-loop: tool, condition, and state approval with multi-language localization
- Error recovery: retry with backoff, LLM fallback, context overflow handling
- Tool security: rate limiting, domain/path restrictions, confirmation requirements
- Input/output process pipeline: normalize, detect, extract, sanitize, validate, transform, format
