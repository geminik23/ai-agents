+++
title = "LLM Providers"
weight = 52
template = "docs.html"
description = "Choose a YAML provider, check its request path and configure credentials, streaming, tools and fallback."

[extra]
group = "reference"
lookup = [
  { anchor = "openai", terms = "gpt-6.1-terra|gpt-6-luna|terra|luna|reasoning_effort", note = "Choose a model, protocol and effort for the main agent or router.", priority = 8 },
  { anchor = "openai-responses-development", terms = "responses api|protocol: responses|responsesclient", note = "Select Responses instead of Chat Completions for OpenAI native tools.", priority = 8 },
  { anchor = "provider-support-in-1-2-development", terms = "build_llm|provider support", note = "Compare framework requests, direct clients and the external llm compatibility API." },
  { anchor = "ollama-cloud-development", terms = "ollama-cloud", note = "Use the authenticated Cloud endpoint and opt in to native tools." },
  { anchor = "tool-choice-support", terms = "tool_choice|function_calling", note = "Check native selection, prompt fallback and restrictions by preset." },
  { anchor = "streaming-and-fallback", terms = "streaming fallback|fallback_llm", note = "Check which backends can receive a streaming fallback request." },
]
+++

The 1.3 framework recognizes **14 YAML presets**. Eight use [first-party integrations](#first-party-integrations) for ordinary chat by default. Six use [compatibility backends](#compatibility-backends) from the external `llm` crate. A preset identifies a request path, not a guarantee that a service, model or feature is available.

[Run Ollama locally](#ollama) · [Check tool selection](#tool-choice-support) · [Choose a streaming fallback](#streaming-and-fallback) · [Compare Rust clients](#provider-support-in-1-2-development)

## Overview

Choose the endpoint first, then a model available to your account or local server. Model IDs below are examples. Before sending data, check the destination, credential source and cost. A successful `validate` does not contact the model or prove access.

### First-party integrations

The framework uses its own SDK for seven presets and a separate GenerateContent adapter for Google. The [request matrix](#provider-support-in-1-2-development) notes options that switch the transport. A compatible endpoint must implement the protocol you select.

| Provider | YAML `provider:` value | Credential | Example models |
| --- | --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` | [GPT-6.1 Terra and GPT-6 Luna](#openai) |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-6`, `claude-haiku-4-5-20251001` |
| Messages-compatible | `anthropic-compatible` | Optional explicit `api_key_env` | Server-supplied model IDs |
| Google Gemini | `google` | `GOOGLE_API_KEY` | `gemini-2.5-flash`, `gemini-2.5-pro` |
| Ollama | `ollama` | *(none)* | `llama3.1`, `qwen3:8b`, `mistral` |
| Ollama Cloud | `ollama-cloud` | `OLLAMA_API_KEY` | Explicit Cloud model ID |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-5.4-mini`, `anthropic/claude-sonnet-4.6` |
| OpenAI-compatible | `openai-compatible` | Optional explicit `api_key_env` | Server-supplied model IDs |

For a custom API base, use [OpenAI-compatible Chat](#openai-compatible-servers) or [Messages-compatible](#first-party-messages-development) as appropriate. The default Anthropic preset uses the official Messages endpoint.

### Compatibility backends

These existing presets use `llm` 1.3.7, not a dedicated client in `ai_agents_llm::sdk`. DeepSeek, xAI and Phind use fixed chat endpoints. These six framework integrations use prompt-based tools rather than native function selection.

| Provider | YAML `provider:` value | Credential | Example models or limitations |
| --- | --- | --- | --- |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat`, `deepseek-reasoner` · [blocking only](#deepseek) |
| Groq | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Mistral | `mistral` | `MISTRAL_API_KEY` | `mistral-large-2512`, `mistral-small-2503` |
| Cohere | `cohere` | `COHERE_API_KEY` | [Legacy preset; compare wire options before migrating](#cohere) |
| xAI (Grok) | `xai` | `XAI_API_KEY` | `grok-4.20`, `grok-3-mini` |
| Phind | `phind` | `PHIND_API_KEY` | [Legacy preset; no streaming, hosted availability unverified](#phind) |

A model served through a gateway uses that gateway’s adapter. For example, a DeepSeek model on Ollama Cloud is not a test of `provider: deepseek`.

## Provider support in 1.3 {#provider-support-in-1-2-development}

These are different entry points in the 1.3 checkout. For changes since published 1.1.2, see [migration](@/docs/migrating-from-1-1-2.md#model-settings).

- **Framework (YAML, CLI or Rust):** the runtime manages tool approval, execution and task state. The table shows the default request path and exceptions.
- **Direct Rust SDK:** the caller manages requests, history and any tool execution. Compatible presets can share a client. Google has a framework adapter but no dedicated direct SDK client.
- **Raw Rust compatibility:** `UnifiedLLMProvider::build_llm()` returns `Box<dyn llm::LLMProvider>` for 12 presets with compatible settings and their default protocol. This uses the external crate (**upstream**), even when ordinary framework chat uses a first-party client. Constructing the object does not verify any service operation.

| YAML preset | Framework request path | Direct Rust SDK for generation or decisions | Raw `build_llm()` |
|---|---|---|---|
| `openai` | Chat by default. Select `responses` for Responses or `decisions` for choice-only routing. | `ChatClient`, `ResponsesClient`, `DecisionClient` | Yes for legacy Chat settings. Responses, Decisions and Chat `provider_options` are rejected. |
| `openai-compatible` | Chat at the configured API base. Native functions require `function_calling: true`. | `ChatClient` | Yes for existing Chat settings. SDK-only options are rejected. |
| `anthropic` | Messages by default. With protocol omitted, `resilient: true` uses the legacy transport, which rejects signed Messages replay. | `MessagesClient` | Yes with protocol omitted and compatible settings. Explicit Messages is rejected. |
| `anthropic-compatible` | Messages at the configured endpoint with its selected authentication and API version. Native functions require opt-in. | `MessagesClient::compatible` | Rejected |
| `google` | First-party GenerateContent adapter with signed tool history. | No dedicated client | Yes, official v1beta endpoint only |
| `ollama` | Local native chat and text streaming without authentication. `resilient: true` selects upstream. | `OllamaLocalClient` | Yes for legacy settings. Native `provider_options` are rejected. |
| `ollama-cloud` | Authenticated native chat, NDJSON text streams and single-tool turns. | `OllamaCloudClient` | Rejected |
| `openrouter` | Gateway Chat. `resilient: true` or an explicit boolean `normalize_response` (even `false`) selects upstream with compatible settings. | `OpenRouterClient` supports reasoning replay on a pinned route via `Request::push_assistant`. | Yes with default settings. Returns the upstream OpenRouter client. |
| `mistral` | Upstream Chat and text streaming | No dedicated client | Yes |
| `deepseek` | Upstream blocking Chat. No token streams or fallback from a failed stream. | No dedicated client | Yes |
| `xai` | Upstream Chat. Blocking requests can send search parameters. Streams omit them. | No dedicated client | Yes |
| `groq` | Upstream Chat and text streaming | No dedicated client | Yes |
| `cohere` | Upstream Chat and text streaming at the compatibility endpoint | No dedicated client | Yes |
| `phind` | Upstream, no token streams or fallback from a failed stream. Hosted availability is unverified. | No dedicated client | Yes, construction only verified |

Model discovery is a separate operation. The SDK provides catalogs for OpenAI, Anthropic and Ollama Cloud. Raw callers can list models on local Ollama and OpenAI-compatible servers. YAML generation uses the configured model directly. [Model catalog APIs](@/docs/rust-api.md#direct-model-catalog-sdk-development)

For tasks, check the protocol-specific limits for [native tool choice](#tool-choice-support) and [cost admission](#declared-priced-task-capabilities-development-only). The framework owns approval, tool execution and checkpoint recovery. For example, Google's adapter preserves signed parts on the follow-up tool request.

**Verification scope.** CLI tests for Messages-compatible, Ollama Cloud and pinned-route OpenRouter additionally resume a file-backed SQLite task in a new process against a local HTTP fixture. The official OpenRouter gateway was also tested with `anthropic/claude-haiku-4.5` pinned to Anthropic for a streaming tool call and a follow-up request carrying the reasoning history and tool result. [Configured restart requirements](@/docs/compatibility.md#features-and-environments)

## First-party Chat Completions {#first-party-chat-completions-development}

Version 1.3 sends ordinary `openai` and `openai-compatible` requests to the Chat Completions endpoint through `ai-agents-llm`. The base URL includes the API prefix. A compatible server can accept unauthenticated requests when its optional key is absent. An explicitly selected key variable for the official OpenAI preset must be available. Select credentials explicitly for an OpenAI preset with a custom origin. The direct client disables redirects.

```yaml
llm:
  provider: openai-compatible
  base_url: http://localhost:8000/v1
  model: your-model
  protocol: chat-completions
  reasoning_effort: xhigh
  provider_options:
    logprobs: true
```

`protocol` is optional. The first-party codec sends an ordinary request's nonempty effort string verbatim and omits it when absent. Choose a value and extensions supported by your server. The adapter combines explicit `provider_options` and legacy `extra_body` on distinct JSON paths. Conflicting values and overrides of messages, tools, model, stream controls, output ceilings, credentials or other owned fields fail before sending a request. Hard-priced calls require the audited option set. An existing `extra_body.response_format` with `text`, `json_object`, or `json_schema` maps to the owned Chat response format. An omitted format leaves the key absent. An explicit `extra_body.response_format: null` sends JSON null. Direct SDK callers can select `Some(ResponseFormat::Null)` for the same request.

For ordinary YAML Chat, `openai` omits an unspecified temperature from the HTTP request and `openai-compatible` sends its historical `0.7`. Both shorthand and named YAML configurations preserve omission on save. Omitting `max_tokens` sends no framework ceiling. The service chooses the available output capacity for the requested model and context, including reasoning tokens. An explicit number is forwarded.

The direct client on the official OpenAI origin and the framework OpenAI preset apply the same documented Chat restrictions to explicit sampling options and native tools. For example, GPT-6.2 Astra/Sol and GPT-6 Astra/6.1 Sol require Responses for native tools and reject explicit sampling. GPT-6.1 Terra requires Responses for native functions even with effort `none`. GPT-6 Sol/Luna allow Chat native tools and sampling with effort `none`. GPT-5.2/5.4 allow sampling with effort `none`, their default. Unknown model IDs pass through to the endpoint. A compatible server owns its own model rules. [GPT-6.2 guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra) · [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6-astra) · [GPT-5.4 guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.4)

Ordinary OpenAI and OpenAI-compatible Chat uses the SDK endpoint with legacy retry, deployment, search and reasoning settings. Earlier restrictions on combining legacy settings with explicit SDK options still apply before dispatch. A deployment field alone does not construct an Azure deployment URL, and the legacy search flag alone does not add hosted search to the request. [Transport-level retries](@/docs/providers.md#transport-level-resilience)

The SDK reads text as it arrives. A successful stream requires a finish reason and a complete `[DONE]` event. A disconnect after visible text reports an error. The framework also reports explicit non-success text finishes such as `length` and `content_filter` as terminal errors. Previously published deltas remain provisional and cannot trigger tools or a successful final response. Native tool calls require distinct, nonempty IDs. Arguments are assembled by call index, parsed as JSON objects and checked against the requested function selection before delivery. Direct SDK consumers validate their application schema before acting on a call. Framework tool approval and execution use the existing executor. Incomplete calls never become executable. The direct client exposes the provider finish reason and complete token receipt. The framework continues to publish its own processed agent response.

Rust applications can also send ordered text, image URL or image bytes, and WAV/MP3 audio bytes through the [direct Chat SDK](@/docs/rust-api.md#direct-chat-completions-sdk-development). Media support depends on the chosen server/model. The [interactive CLI](@/docs/cli.md#image-drafts) supports explicit image drafts for an authorized main binding. A Rust host can also submit [ordered image turns](@/docs/rust-api.md#image-turns) through the agent runtime, rather than managing history and tools itself.

## OpenAI Responses {#openai-responses-development}

Set `protocol: responses` on `provider: openai` for text, streaming or native functions. This uses the framework’s own `ResponsesClient`, not the external `llm` crate. The API base includes `/v1`, not the final `/responses` path. The separate `openai-compatible` preset and raw `build_llm()` compatibility API do not select Responses.

This complete agent lets Terra request the calculator. `tool_choice: auto` permits a direct answer too; use `required` when the turn must call a tool. A grant is still required.

```yaml
name: Calculator
system_prompt: Use the calculator for arithmetic.
llm:
  provider: openai
  protocol: responses
  model: gpt-6.1-terra
  reasoning_effort: low
  tool_choice: auto
tools: [calculator]
```

For unbuffered text streaming, omit `tool_choice` and avoid reflection or reasoning modes that require buffering. With an explicit tool choice the runtime buffers the decision before showing it. Omitting the choice keeps the framework’s prompt-based tool path; selecting Responses alone does not force native functions.

The adapter sends ordered input items with `store: false`. An explicit YAML `max_tokens` sets `max_output_tokens`. Omission leaves the output ceiling to the endpoint. Token-limited or cost-limited evaluations require a declared output ceiling. An explicit `provider_options.reasoning.mode` or `effort` is passed through. Specify effort once. The adapter rejects unsupported options, including server conversation handles, legacy transport settings and overrides of tools, storage or output ceilings. GPT-6.2 Astra and Sol accept native functions here. Omitted sampling options stay absent. The framework uses its existing tool grants, approval and executor.

The direct SDK returns ordered output items, including private encrypted reasoning when supplied. A trusted caller can append these items and its `function_call_output` with the original `call_id` to the next input. Managed tool turns retain the original items and call bindings across supported task continuation. Replay requires the same provider, API, endpoint and model. Ordinary tool-free framework turns continue from readable messages. Applications requiring encrypted reasoning continuity across tool-free turns must manage those items through the direct SDK.

Text deltas are provisional. Function calls become available only on verified completion. Incomplete, failed or disconnected streams surface errors. Shared task accounting settles only complete matching final usage after consumption. Reasoning tokens are included in total output tokens. A declared pricing contract for Responses must name the actual endpoint ending in `/responses`. Reasoning-mode overrides are outside the audited hard-priced class. [Direct Rust API](@/docs/rust-api.md#direct-responses-sdk-development)

## Reading provider usage {#reading-provider-usage-development}

In a development checkout, [shared host budgets](@/docs/rust-api.md#shared-budgets) reserve the maximum before a managed request starts. A provider call can include multiple HTTP attempts. The last attempt's usage alone cannot release the earlier bound. Reporting a partial cost or reaching an advisory threshold does not change the amount available to spend.

The [usage report](@/docs/evaluation.md#observability-results) records the selected alias and provider separately from the request model. `llms.default` does not require a redundant top-level selector for reporting. A shared child uses the inherited binding; a fallback produces its own row. Custom providers without fixed model metadata remain unpriced rather than inheriting an unrelated YAML model.

For Chat and Responses, compare `requested_model`, `reported_model`, `model_mismatch` and `pricing_key`. A server can report a versioned name or omit the ID. The framework does not strip suffixes or substitute a server-reported name for the configured price. Missing or conflicting evidence cannot prove what a gateway billed. Cache reads and reasoning counts, when present, are already included in the totals. A stream needs a terminal usage frame and normal EOF for a final reported count. Earlier cumulative frames, errors and dropped streams cannot prove a complete receipt.

The protocol adapter can supply [individual counters](@/docs/yaml-reference.md#usage-fields) even when the SDK cannot form a complete usage receipt.

- Chat Completions and Responses keep independent input, output and total counts. Cache reads are part of input and reasoning is part of output. A valid tool call can have no text. In a development checkout, Chat and OpenRouter require a clean end of transport after the final marker.
- Messages combines ordinary input, cache reads and cache creation. `fields.uncached_input` preserves the ordinary part. A starting output counter alone cannot confirm the final stream output. Cumulative updates replace earlier samples.
- Google combines candidate and thought counts for output. `fields.candidate_output` preserves the candidate count. A derived sum remains distinct from a reported total.
- Ollama exposes terminal prompt and generation counts when present. A local provider's own approximation is marked as estimated. In development builds, if a decoded native non-streaming record fails message or completion checks, available counts remain provisional only. They do not certify the response or settle its cost.

`http_attempts` counts observed generation sends in instrumented transports, not server acceptance or billing. A configured retry ceiling is not evidence that retries ran. Uninstrumented backends may report no count. Model listing and tool traffic are not generation attempts. Observational estimates do not authorize a request or change the [audited task contract](@/docs/providers.md#declared-priced-task-capabilities-development-only).

## SDK model catalogs {#sdk-model-catalogs-development}

The [direct Rust SDK](@/docs/rust-api.md#direct-model-catalog-sdk-development) lists models from the official OpenAI, Anthropic, and Ollama Cloud endpoints. Applications can use the reported IDs and metadata in a configuration interface or an inventory tool. YAML uses the explicitly configured model and runs independently of catalog availability.

## OpenAI Decisions {#openai-decisions-development}

Use a choice-only preset for the orchestration routing role alongside a separate generation preset. This excerpt assumes `primary` is declared under `llms` for the main agent.

```yaml
llms:
  dispatch:
    provider: openai
    protocol: decisions
    model: gpt-6-luna
llm:
  default: primary
  router:
    orchestration:
      routing: dispatch
```

Grant `route_to_agent` through the normal orchestration and tool configuration. The tool passes its input and candidate IDs to the selected provider. With a single registered candidate it can select directly. With multiple candidates it requires an exact ID from a complete answer. A refusal or invalid answer produces no child dispatch. The runtime retains the actual child binding across supported task resume and restoration. A tool call may omit `method` or use `llm` in this mode.

With `base_url` omitted, the OpenAI preset sends a single text classification question to `https://api.openai.com/v1/decisions`. It accepts a configured model, timeout, credential and API base URL. A custom origin requires an explicit credential. Generation settings, native tool requests, streaming and declared-priced task calls are unsupported for this preset. A scenario can declare an unused Decisions alias without its API key. If routing needs a model decision, the eval returns an unsupported-operation error before sending a request or using a text fixture. Use the [direct Rust SDK](@/docs/rust-api.md#direct-decisions-sdk-development) to classify text independently of an agent.

## Declared-priced task capabilities {#declared-priced-task-capabilities-development-only}

Ordinary provider support is not hard-priced task support. The development standalone Rust task runner can use an immutable host-audited `DeclaredPricing` contract installed before provider handles are captured. The same object can be declared as `llm.declared_pricing` or on a named `llms` entry; it is optional and is not forwarded as provider JSON. It does not activate YAML task entry or change the published 1.1.2 task contract.

| Adapter | Priced request classes with an audited contract | Explicit limits |
|---|---|---|
| OpenAI Chat Completions | Completion, native tools, stream | Native choice follows the Chat model and effort contract |
| OpenAI Responses | Completion, native functions, text stream | Audit the full Responses endpoint separately. Complete terminal usage is required for final settlement. |
| OpenAI-compatible | Completion, stream; native tools with explicit `function_calling: true` | The host must audit the actual server, model and reporting semantics; compatibility is not a price proof |
| Google GenerateContent | Completion, native auto tool choice, stream | Signed native history and the normal first-party request builder are retained |
| OpenRouter | Completion, native tools, stream | Routing and model-tier prices require a complete host contract; unknown native service options are rejected |
| Groq, Cohere, Mistral | Completion, stream | Native tool requests retain their existing unsupported status |
| Anthropic, Messages-compatible, DeepSeek, xAI, Phind, local Ollama and Ollama Cloud | Unsupported for the built-in hard-priced capability | These adapters lack an audited dispatch and settlement contract for hard-priced tasks |
| Custom/local Rust providers | Explicit host implementation of request bounds and settlement | Neither local execution nor a provider label implies free or conforming execution |

`DeclaredPricing` binds `schedule_id`, exact `model`, normalized HTTP(S) `endpoint`, `server_input_token_limit`, `server_output_token_limit`, integer `input_micro_usd_per_million` and `output_micro_usd_per_million`. Optional fields are `request_fee_micro_usd` (default `0`), `max_internal_attempts` (default `1`, including the initial upstream call) and `complete_usage` (default `false`). Token ceilings are audited server-enforced maxima, not desired client limits or token estimates. Rates must cover the highest applicable input/output tiers, cached input and reasoning classes. A false host declaration is not made true by parsing it; hosts are responsible for verifying that external contract.

Model-generated child YAML cannot install an audited pricing contract. Inside a hard-priced task, a spawner without a host-installed authoritative shared provider registry rejects fresh child construction before provider/credential setup. Shared mode ignores child provider and pricing declarations and uses the actual host-installed handles; hosts can also register already prepared child runtimes explicitly. A generated model name, zero-rate table or copied identity cannot mint a new priced capability.

The full input/output ceilings plus request fee are reserved for every possible internal attempt, with checked integer arithmetic and upward rounding. This intentionally trades utilization for a conservative bound without introducing an unproven generic tokenizer. Effective per-call output and reasoning settings must stay inside the contract. Unknown extras, arbitrary body overrides and native search/service fees without a complete adapter bound are rejected under hard pricing; no fallback may bypass that denial. Enabled internal resilience needs an explicit total-attempt count no larger than the installed contract. Multi-attempt results retain the full reservation because upstream may report only the final attempt.

Only audited complete provider usage may release unused reservation. Google additionally requires an explicitly reported total rather than relying on a display total synthesized by normalization. Missing/partial usage retains the complete upper bound. Google streams can settle a complete explicitly reported terminal usage receipt only after normal EOF; early cumulative or later partial reports are not final billing evidence. OpenAI and compatible Chat settlement requires the usage receipt to name the exact model in the pricing contract. A missing or different reported model retains the full reservation. For streams, the usage-bearing terminal frame must name the model, reported model IDs must be consistent, and the end marker must arrive. Streams through legacy adapters retain the full bound when the upstream stream supplies no billing receipt. Errors, cancellation after possible dispatch, drop and lost acknowledgements never imply a refund or cleanup. The guarantee covers declared prices for managed conforming model requests, not actual invoices, unrelated tool-service fees, arbitrary host I/O or exactly-once effects.

See [Rust task APIs](@/docs/rust-api.md#guarded-standalone-execution-development-only) and [YAML pricing fields](@/docs/yaml-reference.md#declared-pricing-development-only). Offline fixture acceptance is separate from live provider/billing validation; no live paid run is needed to use the tests.

## OpenAI

Set `OPENAI_API_KEY` outside the YAML. For one model, start with the [complete chat example](@/docs/getting-started.md#your-first-agent-cli). To separate user-facing answers from high-volume classification, give each role an alias:

```yaml
llms:
  main:
    provider: openai
    model: gpt-6.1-terra
    protocol: responses
    reasoning_effort: low
  fast:
    provider: openai
    model: gpt-6-luna
    reasoning_effort: none
llm:
  default: main
  router: fast
```

These are **example choices**, not library defaults. A router runs only when a feature needs it. Effort is set per alias: if routing and summarization share one alias, they share its effort too. Use a separate summarizer alias to tune it independently. [Explore role selection](@/explore/roles.md) or see [the full selector rules](@/docs/yaml-reference.md#llm-selector-llm-role-map).

| Request | Suggested starting point | What to check |
| --- | --- | --- |
| Main answer or reflection | Terra · Responses · `low` | For a native function, [select it explicitly](#openai-responses-development). Terra does not support native functions on Chat. |
| Planning, autonomous tasks or grading | Terra · Responses · `medium` | Allow room for reasoning within `max_tokens`. A judge can add a separate paid request. |
| Routing, language detection or extraction | Luna · Chat · `none` | Omit `protocol` for Chat. Luna supports Chat native functions only at `none`. |
| Summarization | Luna · `low` | Use Responses if you also need native functions with reasoning. |

Both [Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra/) and [Luna](https://developers.openai.com/api/docs/models/gpt-6-luna/) support `none` and `low`; both default to `medium` when effort is omitted. This varies by model, not just generation. Changing the model ID does not change the endpoint. Leave `temperature` and `top_p` unset for reasoning requests.

**Upgrading older examples?** Check [OpenAI’s retirement schedule](https://developers.openai.com/api/docs/deprecations/) for every alias, including fallback and summarizer. A new model or protocol cannot resume an incompatible native tool exchange. Finish the old exchange before switching, or start a fresh session. See [cost estimates](@/docs/yaml-reference.md#pricing-file-example) for pricing units.

---

## Anthropic

```sh
export ANTHROPIC_API_KEY=sk-ant-...
```

```yaml
llm:
  provider: anthropic
  model: claude-sonnet-4-6
  max_tokens: 16384
```

Other models:

```yaml
# Fast and affordable
llm:
  provider: anthropic
  model: claude-haiku-4-5-20251001
  max_tokens: 8192
```


### First-party Messages {#first-party-messages-development}

The default Anthropic preset uses the native Messages SDK and the official API with `x-api-key` and `anthropic-version: 2023-06-01`. With `protocol` omitted, `resilient: true` instead selects the upstream transport, which cannot replay signed Messages history. The default temperature is 0.7. Messages requires a positive `max_tokens` for the selected model, including when `protocol` is omitted. An omitted `top_p` stays absent. An alternate `base_url` requires the `anthropic-compatible` preset. With `resilient: true`, the framework validates the effective thinking budget and tool choice before dispatch. Its retry policy applies to attempts at the official endpoint. The SDK, resilient transport and raw Rust client all refuse to follow HTTP redirects.

With the default preset, `reasoning: true` sends manual thinking on ordinary and buffered tool requests. Set a compatible model, a thinking budget of at least 1024, and a larger `max_tokens`. The historical omitted budget is 16000. Ordinary text streams omit the thinking field. Blocking replies in the default preset join text blocks with a newline. Explicit Messages and native text streaming concatenate the text as received. The SDK stream requires `message_stop` before yielding a final response.

Choose `protocol: messages` for native thinking and effort options. The SDK sends the configured model ID as supplied.

```yaml
llm:
  provider: anthropic
  protocol: messages
  model: claude-sonnet-4-6
  max_tokens: 2048
  tool_choice: auto
  provider_options:
    thinking: {type: adaptive}
    output_config: {effort: low}
```

Messages requires an explicit positive `max_tokens` for generation. An omitted temperature stays absent. For API-supported manual thinking, use `thinking: {type: enabled, budget_tokens: 1024}` with a budget below `max_tokens` on the official endpoint. Declare thinking and effort once. Forced selection is checked against the selected official model and thinking mode. An unsupported configured `required` or `specific` choice returns a configuration error.

Use `provider: anthropic-compatible` with an explicit `base_url` that includes the API prefix, a server-specific model ID and `max_tokens`. A compatible endpoint can run without credentials or use a server-specific `api_key_env`. With a key, the compatible preset uses Bearer authentication by default. Set `messages_auth: api-key` for servers expecting `x-api-key`. Set `anthropic_version` when a server requires a different API version. Native choices on a compatible endpoint require `function_calling: true`.

The framework displays text and manages complete native tool calls through its existing tool grants, approval and execution path. Explicit tool choice uses the buffered framework path. The direct SDK can stream a native function response and returns complete calls on verified termination. It retains ordered private thinking blocks for the active tool exchange and replays them only to the matching provider, endpoint, API version and model. Direct SDK consumers retain tool-free thinking themselves. Stream text stays provisional until `message_stop` and successful completion. The SDK accounts for cumulative output usage and records cache input separately. Hard-priced task admission rejects Messages before dispatch. [Direct Rust API](@/docs/rust-api.md#direct-messages-sdk-development)

The official endpoint was tested with Claude Sonnet 4.6 for signed thinking replay, native functions and streaming. The compatible codec was tested against a local HTTP fixture. vLLM has no verified server/version/model combination in this checkout.

---

## Google Gemini

```sh
export GOOGLE_API_KEY=AI...
```

```yaml
llm:
  provider: google
  model: gemini-2.5-flash
```

Other models:

```yaml
llm:
  provider: google
  model: gemini-2.5-pro
```

The implicit `GOOGLE_API_KEY` and explicitly named Google key sources (`GOOGLE_API_KEY`, `GEMINI_API_KEY`) are bound to the HTTPS origin `https://generativelanguage.googleapis.com`. Use the Google preset for these named official key sources. A custom origin needs a dedicated `api_key_env` or an explicit Rust credential for that destination. A missing selected credential fails construction. The client does not follow redirects. Google can choose the model's output budget when `max_tokens` is omitted.

The normal `provider: google` path uses the framework's first-party Google Developer API adapter. It preserves the original model `Content.parts`, function-call IDs, and Gemini `thoughtSignature` values across native tool continuations. Native selection remains opt-in with `tool_choice: auto`; omitted choice uses the framework's prompt-JSON protocol, and `required` or `specific` uses the existing bounded prompt fallback.

Google native history is replay data rather than tool authority. Calls reconstructed from that history still pass through the effective grant, policy, HITL, resource locks, final admission, and execution evidence. If required current-turn history is malformed or cannot fit configured memory/context limits, the runtime fails locally instead of retrying the user request or executing a tool again. An incomplete exchange from an earlier user turn is sent as a non-executing description rather than native replay, including when that earlier turn contains trailing assistant text. Missing recorded results do not prove that the tool did not execute or that retry is safe.

If ordinary recovery switches from Google to a different provider after an API or transport failure, the destination receives a readable call/result projection without Google's opaque signed state. A later compatible Google continuation still uses the original memory representation; projection never mutates stored history.

The first-party path reports thinking tokens as completion usage and rejects an SSE response that ends without a terminal `finishReason`. Provisional text already emitted before a stream error cannot be withdrawn, but an incomplete response is not promoted to an authoritative final response. Google `functionResponse.response` values are sent as objects using the compatibility wrapper `{name, content}`, including when a tool returned a scalar, array, or plain string.

`UnifiedLLMProvider::build_llm()` remains a low-level compatibility escape hatch returning the upstream `llm` crate's provider type. It accepts only the official v1beta route because the upstream backend hardcodes that endpoint. It refuses redirects and cannot replay signed history. Google's OpenAI-compatible endpoint also remains outside this fix because its `extra_content.google.thought_signature` representation requires a separate compatibility path.

---

## Ollama Cloud {#ollama-cloud-development}

Set `OLLAMA_API_KEY` and explicitly select a model available on your Ollama account.

```yaml
llm:
  provider: ollama-cloud
  model: deepseek-v4.1-flash
```

The preset sends native requests to `https://ollama.com/api/chat` and preserves the configured model ID. The default key is bound to the official origin. A custom base URL requires an explicitly selected credential for that endpoint. Chat can run independently of catalog availability. Plain text uses the native NDJSON stream when streaming is requested and tool choice is omitted.

Use `tool_choice: auto` for a tool-capable model and grant the function through the usual YAML configuration. The framework handles at most one call per response. It validates the requested function, passes arguments to the existing tool executor and retains the exact assistant message and result binding for supported continuation. `tool_choice: none` omits tool definitions. Requests for `required` or a specific tool are rejected. YAML tool turns use the existing buffered path. Tool-shaped text stays text in ordinary, speculative and resumed turns. A configured fallback can use this preset when the active tool request can be sent natively to both providers.

Omit sampling and output options to use the provider defaults. An explicit `max_tokens` maps to `options.num_predict`. Use `provider_options.think` for a boolean or a model-defined level and `provider_options.options` for native generation options. Declare mapped options only once. Cloud token usage is provider-reported and strict task cost admission requires a separate audited pricing contract. The official endpoint was verified with `deepseek-v4.1-flash` for direct text and streaming, and `glm-5.3-flash` for a YAML tool round trip. CLI process restoration was verified with a local HTTP fixture. [Direct Rust SDK](@/docs/rust-api.md#direct-ollama-cloud-sdk-development)

## Ollama

Ollama runs locally - no API key needed. Start the [Ollama](https://ollama.com) server and pull a model before running your agent.

```sh
ollama serve
ollama pull llama3.1
```

```yaml
llm:
  provider: ollama
  model: llama3.1
```

If Ollama runs on a different host or port, set `base_url`. Native Ollama uses the server root URL, without a `/v1` suffix:

```yaml
llm:
  provider: ollama
  model: llama3.1
  base_url: "http://192.168.1.100:11434"
```

In 1.3, local chat and text streaming use the native `/api/chat` SDK. The preset sends no authorization header, even when `api_key_env` is present. The configured server root can include a path prefix. The SDK submits one request and does not follow redirects. A stream must end with a daemon completion record to produce a final response. Configured framework tools continue to use the prompt tool path. [Direct Rust SDK](@/docs/rust-api.md#direct-local-ollama-sdk-development)

### Migrating local Ollama options

Choose the native YAML field when you want a value to reach the daemon in both blocking and streaming chat. Moving a setting that was previously omitted changes the request. Remove the old declaration when moving it.

| Existing field under `llm` | Existing local chat request | To send the value |
|---|---|---|
| `num_ctx`, `num_gpu`, `temperature` | Omitted | Place each key under `provider_options.options`. |
| `max_tokens` | Omitted | Use `provider_options.options.num_predict`. |
| `keep_alive` | Omitted | Use `provider_options.keep_alive`. |
| `top_p` | Explicit value sent as `options.top_p` | Keep the existing declaration. |
| `top_k` | Top-level YAML sends `options.top_k` as null. Rust's typed `LLMConfig::with_top_k` sends a number. | Use `provider_options.options.top_k` for a numeric YAML setting. |
| `extra_body.options` | Legacy generation options omitted | Move the individual options you want into `provider_options.options`. |

```yaml
llm:
  provider: ollama
  model: llama3.1
  provider_options:
    options:
      num_ctx: 8192
      num_predict: 256
      top_k: 30
    keep_alive: 5m
```

The local SDK checks documented option types before sending a request. Use integers for `num_ctx`, `num_gpu`, `num_predict`, `top_k` and `seed`, numbers for `temperature` and `top_p`, and a string array for `stop`. Daemon-specific extensions inside `options` pass through. The legacy `reasoning_effort` field accepts `low`, `medium` or `high` case-insensitively and leaves the daemon’s thinking mode at its default.

For token- or cost-budgeted evaluations, use a positive native `num_predict` or the [suite generation default](@/docs/evaluation.md#scenario-provider-budgets).

Duplicate declarations and invalid native option types fail before the request reaches the daemon. `resilient: true` selects the existing upstream transport before generation and cannot be combined with native options. Ollama reports token usage when available. Hard-priced task admission remains unavailable for this preset.

To access Ollama through its OpenAI-compatible endpoint instead, use `provider: openai-compatible` and include `/v1` in the URL:

```yaml
llm:
  provider: openai-compatible
  model: llama3.1
  base_url: "http://localhost:11434/v1"
```

---

## DeepSeek

The [direct service documentation](https://api-docs.deepseek.com/) currently names `deepseek-flash` and `deepseek-v4-pro`. Check service availability separately; the older IDs on this page describe existing configurations. The preset does not automatically upgrade model IDs or enable the service's native tools. [Thinking with tools](https://api-docs.deepseek.com/guides/thinking_mode/) requires replay of private reasoning even from earlier turns without tool calls; the existing prompt-only path is not that contract.

This [compatibility backend](#compatibility-backends) supports blocking chat at its fixed service endpoint. It sends the model, messages and temperature. A YAML output limit does not reach the request. [Do not use it for token streaming or as a streaming fallback](#streaming-and-fallback).

```sh
export DEEPSEEK_API_KEY=sk-...
```

```yaml
llm:
  provider: deepseek
  model: deepseek-chat
```

---

## Groq

```sh
export GROQ_API_KEY=gsk_...
```

```yaml
llm:
  provider: groq
  model: llama-3.3-70b-versatile
```

---

## Mistral

```sh
export MISTRAL_API_KEY=...
```

```yaml
llm:
  provider: mistral
  model: mistral-large-2512
```

---

## Cohere

**Legacy preset.** Keep existing configurations when needed; do not start a new integration on this preset. The example below shows the existing configuration shape, not a recommendation or confirmation of model availability.

For a new integration, evaluate [Cohere's Compatibility API](https://docs.cohere.com/docs/compatibility-api) with an explicitly selected `openai-compatible` Chat endpoint, `base_url: https://api.cohere.ai/compatibility/v1`, `api_key_env: COHERE_API_KEY` and a model available to your account. Check that the key is present: the compatible preset also supports unauthenticated servers. No automatic conversion is performed.

The two configurations are **not interchangeable**. The legacy client sends `max_tokens`; the framework compatible client sends `max_completion_tokens` for the same YAML limit and requests `stream_options.include_usage` for streaming. Cohere documents `max_tokens` and does not support `parallel_tool_calls`. Confirm the actual limit, stream termination, token receipts and tool behavior on your endpoint before relying on them. Neither configuration enables native functions by default. Recheck retry settings and use the new provider/model pricing key; a shared URL is not a price or authorization guarantee.

```sh
export COHERE_API_KEY=...
```

```yaml
llm:
  provider: cohere
  model: command-r-plus-08-2024
```

---

## xAI (Grok)

```sh
export XAI_API_KEY=xai-...
```

```yaml
llm:
  provider: xai
  model: grok-3-mini
```

Other models:

```yaml
# Most capable
llm:
  provider: xai
  model: grok-4.20
```

---

## Phind

Do not select this preset for new agents. No equivalent hosted Chat or Messages endpoint has been verified. A host-provided integration is a separate binding, not an automatic replacement. Existing YAML IDs and Rust variants remain available.

> **Legacy preset.** Only client construction has been verified, not hosted availability. The following example shows the configuration shape, not a verified model ID. The backend reads the response into one text result. [Streaming and streaming fallback are not supported](#streaming-and-fallback).

```sh
export PHIND_API_KEY=...
```

```yaml
llm:
  provider: phind
  model: Phind-CodeLlama-34B-v2
```

---

## OpenRouter

Version 1.3 uses its own Chat adapter for ordinary OpenRouter requests. Existing YAML keeps its model ID, temperature default of `0.7`, an explicitly requested output ceiling sent as `max_tokens`, and supported `extra_body` extensions. The legacy top-level `reasoning_effort` accepts `low`, `medium`, and `high` and stays off the wire. Use `provider_options.reasoning.effort` to enable reasoning explicitly.

OpenRouter acts as a gateway to many providers through a single API key. Use the full `provider/model` string as the model name:

```sh
export OPENROUTER_API_KEY=sk-or-...
```

```yaml
llm:
  provider: openrouter
  model: anthropic/claude-sonnet-4.6
```

```yaml
llm:
  provider: openrouter
  model: openai/gpt-5.4-mini
```

Existing YAML can set `extra_body: {parallel_tool_calls: false}` to send an explicit boolean. The OpenRouter SDK also accepts `provider_options.parallel_tool_calls` in YAML and `Request::parallel_tool_calls` in Rust. Omission uses the gateway default. Declare the field once across the two YAML maps.

The SDK sends one generation request with no automatic retry or model list lookup. Ordinary calls use the gateway's default routing unless you specify options. Required and specific native tool choices enforce `provider.require_parameters: true` and validate the returned function. An explicit `false` conflicts with those choices. Separate gateway routing from framework fallback aliases. Pin a route before inviting a reasoning model to return native tools that must resume.

```yaml
llm:
  provider: openrouter
  model: anthropic/claude-haiku-4.5
  tool_choice: auto
  provider_options:
    provider:
      only: [anthropic]
      allow_fallbacks: false
    reasoning:
      effort: low
```

The adapter needs one explicit provider route and the exact resolved model to accept a native tool response carrying private reasoning for replay. It preserves the assistant blocks and tool IDs through the existing approval and restart path. Gateway aliases, model fallbacks, and a changed destination can make a reasoning turn ineligible for replay. The regular text stream treats partial output as provisional. HTTP 200 followed by an SSE error or disconnection before `[DONE]` fails the turn.

`provider.max_price` filters unit rates. A hard-priced task uses the host's `DeclaredPricing` contract, which must cover every eligible gateway route and internal attempt. Arbitrary routing overrides, extra billable services and model fallback options require their own audit. The current priced SDK request path rejects explicit gateway extensions before sending a request, including when a route and reasoning are configured for private replay. Final settlement requires one audited attempt and a complete token receipt for the exact model in the pricing contract. A missing or different reported model retains the full reservation, as do missing usage and stream interruption. A framework stream with declared pricing exposes final token usage only for a matching model. The direct SDK returns the gateway’s reported model and usage.

For a custom API origin, select a dedicated `api_key_env` or pass an explicit Rust credential for that destination. Existing `resilient: true` or explicit `normalize_response` select the legacy backend before dispatch and conflict with new SDK options. The low-level `build_llm()` API still exposes the upstream provider. [Direct OpenRouter Rust SDK](@/docs/rust-api.md#direct-openrouter-chat-sdk-development)

---

## OpenAI-Compatible Servers

Use `openai-compatible` for servers implementing the Chat Completions operations you need. You **must** provide a `base_url`. The API key is optional and read from whatever env var you specify in `api_key_env`.

```yaml
llm:
  provider: openai-compatible
  model: my-local-model
  base_url: "http://localhost:1234/v1"
```

Some OpenAI-compatible servers support tool calls, vision, or JSON mode, but the framework cannot know that from the URL. Declare capabilities in YAML when you want framework checks to treat the server as capable:

```yaml
llm:
  provider: openai-compatible
  model: qwen3:8b
  base_url: "http://localhost:11434/v1"
  function_calling: true
  json_mode: true
```

These declarations affect framework capability checks, validation, and routing. They are not copied into the provider request body as model parameters. For OpenAI-compatible servers, `function_calling: true` also allows the framework to choose its native tool-request path.

If your server needs an API key:

```yaml
llm:
  provider: openai-compatible
  model: my-model
  base_url: "https://my-server.example.com/v1"
  api_key_env: MY_SERVER_API_KEY
```

```sh
export MY_SERVER_API_KEY=secret-...
```

### LM Studio

[LM Studio](https://lmstudio.ai) exposes an OpenAI-compatible server on port 1234 by default:

```yaml
llm:
  provider: openai-compatible
  model: lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF
  base_url: "http://localhost:1234/v1"
```

### vLLM

[vLLM](https://github.com/vllm-project/vllm) serves models with high throughput:

```sh
python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.1-8b-chat-hf --port 8000
```

```yaml
llm:
  provider: openai-compatible
  model: meta-llama/Llama-3.1-8b-chat-hf
  base_url: "http://localhost:8000/v1"
```

### Text Generation Inference (TGI)

[TGI](https://github.com/huggingface/text-generation-inference) from Hugging Face:

```sh
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8b-chat-hf
```

```yaml
llm:
  provider: openai-compatible
  model: meta-llama/Llama-3.1-8b-chat-hf
  base_url: "http://localhost:8080/v1"
```

### Capability Overrides

Declare capabilities for the actual endpoint and model. For example, if a compatible server implements native functions:

```yaml
llm:
  provider: openai-compatible
  base_url: http://localhost:8000/v1
  model: your-model
  function_calling: true
```

Overrides inform framework routing and validation. They are not model parameters and cannot add an operation to a backend. In particular, setting `function_calling: true` on local `ollama` does not implement native tool selection. Use the [tool-choice table](#tool-choice-support) for the selected preset.

### Tool-choice support

**Omitted or `null`** leaves the policy unset. Presets that allow prompt tools can interpret a model’s JSON reply as a tool request. **Ollama Cloud is different:** omission exposes no tools and tool-shaped text stays text. Use `tool_choice: auto` with a tool-capable Cloud model and explicit grants.

**To receive a proposed action as text**, use `tool_choice: none`. An empty tool grant still allows prompt interpretation on compatible adapters. In the [offline JSON comparison](@/docs/yaml-reference.md#json-proposals), an interpreted but denied proposal costs another provider entry. The runtime keeps the primary decision's choice on fallback and can narrow prompt support to match the backup. Set `none` on the primary to disable parsing for this decision. Setting it only on the backup does not replace an active prompt protocol. A native-only fallback cannot receive a request that requires an incompatible prompt protocol. Final processing can still transform text.

An explicit choice, including `none`, buffers the model decision before the runtime emits content or tool events. Omission or `null` can use incremental delivery when the provider and other settings permit it. Check the [ordinary stream lifecycle](@/docs/rust-api.md#ordinary-stream-inputs) and the [fallback contract](#streaming-and-fallback) when comparing the first visible text.

`auto` opts into native selection where supported. `none` explicitly disables tool exposure and tool-call parsing for that decision. The following limits apply to framework generation, not direct SDK calls or choice-only routing.

| Provider | Native `auto` | Native `required` / `specific` | Behavior when native choice is unavailable |
| --- | --- | --- | --- |
| OpenAI | Model and protocol dependent | Model and protocol dependent | Check [Chat restrictions](#first-party-chat-completions-development); some models require Responses for native tools. |
| Anthropic | Yes | Depends on the Messages model and thinking mode. | Messages reports an error for an unsupported explicit forced choice. |
| Messages-compatible | Opt in with `function_calling: true` | Requires opt-in and server support | `auto` can use prompt tools. Unsupported forced choices are rejected. |
| OpenRouter | On a supporting route | Requires a supporting route | Check [gateway routing and replay](#openrouter). |
| Google first-party GenerateContent | Yes | No | One bounded prompt corrective retry |
| OpenAI-compatible | With `function_calling: true` | With `function_calling: true` | Prompt fallback when not enabled |
| [Local Ollama](#ollama) | No | No | Prompt-based selection, not native functions. |
| [Ollama Cloud](#ollama-cloud-development) | Yes, at most one call per response | Rejected | No prompt fallback. Use `auto` for tools or `none` to disable them. |
| [Compatibility backends](#compatibility-backends) | No | No | Prompt-based selection. |
| Custom Rust providers | No by default | No by default | Depends on the provider’s [native and prompt contracts](@/docs/rust-api.md#custom-llm-providers). |

`none` is enforced by the runtime by exposing neither native definitions nor prompt tool instructions. `required` and `specific` fail if the provider returns no compliant call; prompt fallback gets at most one corrective retry. Selection never grants or authorizes a tool. Only effective granted tools are visible, and returned calls still pass through the shared policy, approval, locking, rate-admission, execution, and evidence path.

---

## Multi-LLM Setup

[Explore role selection](@/explore/roles.md) without calling a model. Inheriting a configured alias chooses a model before dispatch; it is not a retry after a failed call.

You can define multiple LLM providers and assign roles to each one. This is useful when you want a fast, cheap model for internal operations (routing, detection, evaluation) but a powerful model for conversation.

### Define named providers with `llms:`

```yaml
llms:
  primary:
    provider: anthropic
    model: claude-sonnet-4-6
    temperature: 0.7
    max_tokens: 4096

  fast:
    provider: groq
    model: llama-3.3-70b-versatile
    temperature: 0.3
    max_tokens: 1024

  local:
    provider: ollama
    model: llama3.1
    temperature: 0.5
    max_tokens: 2048
```

### Map roles with `llm:`

The `llm:` block assigns named providers to framework roles:

```yaml
llm:
  default: primary    # Main conversation model
  router: fast        # Fast model for internal operations
```

The framework has two roles:

| Role | Purpose |
| --- | --- |
| `default` | Main conversation model - generates user-facing responses |
| `router` | Lightweight model for subsystem operations such as skill routing, intent classification, state transition evaluation, language detection, disambiguation, reflection, and summarization |

If `router` is not specified, all operations use `default`. The `router` role is where you save the most cost and latency - internal decisions don't need a frontier model.

### Full example

```yaml
name: MultiLLMAgent
system_prompt: "You are a research assistant."

llms:
  smart:
    provider: anthropic
    model: claude-sonnet-4-6
    temperature: 0.7
    max_tokens: 4096

  quick:
    provider: groq
    model: llama-3.3-70b-versatile
    temperature: 0.2
    max_tokens: 1024

llm:
  default: smart
  router: quick

tools:
  - calculator
  - web_fetch
```

This setup uses Claude for main responses and ordinary model tool selection, while Groq handles configured router and subsystem decisions such as skill routing, semantic transition evaluation, and disambiguation. Deterministic guards do not use either model.

---

## Fallback Configuration

Use `error_recovery` for main-response failures. The retry policy can retry transient failures such as rate limits. `llm.on_failure` chooses the outcome after an eligible failure; terminal errors do not trigger provider fallback. `llm.on_context_overflow` can truncate or summarize prompt history.

### Request checks {#request-checks}

**Development checkout.** [Rust host admission](@/docs/rust-api.md#host-call-limits) follows ordinary framework workers and the actual provider selected for each attempt. A priced request needs a valid bound from that implementation. A route name, a previous attempt's quote or an estimated cost in a usage report cannot supply one. Keep transport retries within the provider's declared bound.

The main response path checks the selected binding with the actual prompt or native definitions, including buffered decisions. A local rejection stops before retry or a static fallback can hide it. After a recoverable failure the backup must accept the active tool protocol and the same required input. Normal admission and cost checks still apply to every dispatch. Opening a stream ends recovery, even if its first event fails.

The Chat and Responses adapters use their existing request encoders for the local check. A successful check is not proof of account access. An unverified implementation can still handle existing text calls. `vision: true` does not install a codec or grant access to an image. The [text preflight](@/docs/rust-api.md#generation-preflight) still rejects required images.

For [Rust image turns](@/docs/rust-api.md#image-turns), the built-in `openai` preset encodes original bytes as data URLs in Chat `image_url` or Responses `input_image` parts. `vision: false` disables the operation. The model must accept the input and the selected tool mode. The `openai-compatible` preset does not opt in. Only the host-authorized main binding receives images. Retries on that binding can resend them, but neither a different provider nor a static answer can replace an image request on failure.

### Streaming and fallback

**Choose a streaming-capable primary and an authorized backup.** If opening the primary stream fails with an eligible error, the runtime follows the retry policy and then the configured `on_failure` action. Once the stream opens, an error ends that attempt without retry or provider switching, even before the first token arrives.

For `fallback_llm`, the runtime checks tool compatibility and requests a stream when the backup supports it. A blocking-only backup can instead return one complete response if its adapter allows that use. The same request limits, history checks and cost admission still apply. Naming an alias does not authorize a different endpoint or credential. A turn buffered from the start (for example, for explicit `tool_choice`) uses the ordinary blocking policy, not this stream recovery path.

**`deepseek` and `phind` cannot serve either role on this path.** On 1.2.0 the streaming flag could report `true` despite the upstream rejection. The corrected adapters report `false` even with a Rust `true` override. A direct stream request fails with a terminal configuration error; it is not silently converted to a blocking call. As a backup after a stream opening failure, both presets are rejected before sending the conversation. Their fixed upstream clients do not honor a custom `base_url` or transmit the output limit, and the selected credential source cannot be verified from the resolved key. Phind also does not send that key. Use ordinary blocking chat only if those existing transport constraints are acceptable. This restriction applies to these adapters, not to the same models served through other gateways.

**Example:** OpenAI with a local Ollama fallback. Install the local model first. Check that both destinations are authorized to receive the conversation.

```yaml
llms:
  primary:
    provider: openai
    model: gpt-6.1-terra
    protocol: responses
    reasoning_effort: low

  fallback:
    provider: ollama
    model: llama3.1

llm:
  default: primary

error_recovery:
  default:
    max_retries: 3
    backoff:
      type: exponential
      initial_ms: 500
      max_ms: 5000
  llm:
    on_failure:
      action: fallback_llm
      fallback_llm: fallback
    on_context_overflow:
      action: summarize
      summarizer_llm: fallback
      keep_recent: 5
```

### Recovery actions

| Scenario | Actions |
| --- | --- |
| `on_failure` | `error` (default), `fallback_llm` (switch to another named LLM), `fallback_response` (return a static message) |
| `on_context_overflow` | `error` (default), `truncate` (drop oldest messages), `summarize` (compress history with an LLM) |

The compatibility `llm.on_rate_limit` field is parsed but does not currently add a separate runtime action. Configure `error_recovery.default.retry_on` to include `rate_limit`, then use `llm.on_failure` for the outcome when the primary retry policy ends in failure.

---

## Tuning Parameters

Use these fields in the `llm:` or `llms:` block. The selected backend determines which fields reach the service.

```yaml
llm:
  provider: openai
  model: gpt-6-luna
  reasoning_effort: none   # Chat sampling requires non-reasoning mode on Luna
  temperature: 0.7        # Adjust sampling only on models that accept it
  max_tokens: 4096         # Max tokens in the response
  top_p: 0.9               # Nucleus sampling threshold
  timeout_seconds: 120     # Request timeout in seconds
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `temperature` | `f32` | omitted for OpenAI, explicit Messages, Messages-compatible and Ollama Cloud, `0.7` for default Anthropic and existing compatible/legacy paths | Sampling temperature |
| `max_tokens` | `u32` | required for Anthropic and Messages-compatible, otherwise omitted unless configured | Maximum response tokens |
| `top_p` | `f32` | - | Nucleus sampling threshold |
| `timeout_seconds` | `u64` | - | Request timeout in seconds |

---

## Reasoning Parameters

For OpenAI Responses, set only `reasoning_effort` from the three reasoning fields below. The adapter sends it as `reasoning.effort`. `reasoning: true` and `reasoning_budget_tokens` are not Responses settings.

```yaml
llm:
  provider: openai
  model: gpt-6.1-terra
  protocol: responses
  reasoning_effort: medium
  timeout_seconds: 120
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `reasoning` | `bool` | - | Enable extended thinking / reasoning mode |
| `reasoning_effort` | `string` | - | Model-specific effort string on the first-party Chat path; legacy adapters can restrict values |
| `reasoning_budget_tokens` | `u32` | - | Maximum token budget for reasoning |

Check the selected adapter before setting these fields: a model that supports reasoning does not necessarily receive every option. For example, [OpenRouter](#openrouter) requires `provider_options.reasoning.effort` to send effort explicitly. Allow enough time with `timeout_seconds`.

---

## Extra Parameters

Any YAML field not recognized as a named parameter is captured as a provider-specific extra. Providers decide which extras they support. The first-party Google adapter accepts a restricted `extra_body`: framework-owned `contents`, `systemInstruction`, `tools`, and `toolConfig` cannot be overridden, while unsupported top-level fields fail configuration instead of being forwarded silently. Tool definitions use Google's `parametersJsonSchema`, preserving supported JSON Schema constraints.

### Transport-Level Resilience

A direct Rust `ChatClient` call makes a single attempt. When the framework uses OpenAI or OpenAI-compatible Chat, the framework adapter applies the configured transport retry policy around the SDK call. A raw client returned by `build_llm()` uses its upstream backend's HTTP and retry policy.

For OpenAI and OpenAI-compatible Chat, `resilient: true` enables retries at the configured endpoint for transport failures and HTTP 408, 429, 500, 502, 503, or 504. A successful stream opening ends retry admission. Redirects and invalid requests end the attempt immediately. For a hard-priced multi-attempt contract the framework keeps the full reservation, even when the last attempt reports complete usage. A single-attempt Chat contract can settle the difference only with a complete receipt for the declared model. The first-party Google adapter supports agent-level `error_recovery`. Local native-history and protocol integrity errors are terminal.

```yaml
llm:
  provider: openai
  model: gpt-6-luna
  reasoning_effort: none
  resilient: true
  resilient_attempts: 3
  resilient_base_delay_ms: 1000
  resilient_max_delay_ms: 30000
  resilient_jitter: true
```

| Parameter | Type | Description |
| --- | --- | --- |
| `resilient` | `bool` | Enable transport-level retry |
| `resilient_attempts` | `u64` | Total attempts including the first request |
| `resilient_base_delay_ms` | `u64` | Base delay for exponential backoff |
| `resilient_max_delay_ms` | `u64` | Maximum backoff delay |
| `resilient_jitter` | `bool` | Add randomness to backoff timing |

> **Note:** If you also have an `error_recovery:` section in your agent spec, main-response provider retries can multiply transport-level attempts. `error_recovery.default.max_retries` counts retries after the initial provider attempt. Record actual calls rather than estimating them from one product formula because transport adapters may apply their own attempt semantics.

For ordinary Chat, existing `reasoning` and `reasoning_budget_tokens` settings keep their historical wire behavior. The budget still participates in declared pricing checks. For Chat requests previously using the upstream transport, legacy `reasoning_effort` accepts low, medium and high and sends the canonical lowercase value. Other native Chat requests accept the selected endpoint's effort values. Framework Chat accepts the legacy Rust penalty and stop settings and omits them from the request. Use an explicit supported body option to send these fields. Raw structured streams retain the upstream `normalize_response` setting. For a compatible server with no configured key, framework Chat omits the Authorization header. To send a token, explicitly configure credentials for that endpoint.

### Azure OpenAI

For ordinary Chat, the provider appends `chat/completions` to the configured base URL. For a v1-shaped endpoint, set the full API base ending in `/openai/v1/` and use the deployment name as `model`. The legacy fields `api_version` and `deployment_id` preserve the historical request to the configured base. Versioned deployment URLs and Azure-specific authentication have their own compatibility requirements.

### OpenAI provider-native web search

Provider-native search runs on the service. The separately granted `web_search` tool runs through `WebSearchProvider`, framework tool policy, HITL and tool-execution evidence. [Built-in Tools](@/docs/built-in-tools.md#web-search-versus-web-fetch)

The legacy `openai_enable_web_search` and context settings preserve ordinary Chat behavior, which uses plain Chat Completions. The upstream Rust client exposes a separate `chat_with_web_search` operation.

### xAI provider-native search

The current upstream xAI backend sends search parameters on blocking chat and omits them from streaming requests:

```yaml
llm:
  provider: xai
  model: grok-3
  xai_search_mode: auto
  xai_max_search_results: 10
```

### `extra_body` (Escape Hatch)

On backends that support `extra_body`, use it for additional request fields. For example, the Chat adapter accepts the following options:

```yaml
llm:
  provider: openai
  model: gpt-6-luna
  reasoning_effort: none
  extra_body:
    logprobs: true
    top_logprobs: 5
```

---

## Next Steps

- **[Getting Started](@/docs/getting-started.md)** - install and run your first agent
- **[CLI Guide](@/docs/cli.md)** - all commands, flags, and REPL features
- **[Rust API](@/docs/rust-api.md)** - embed agents in your Rust application
- **[YAML Reference](@/docs/yaml-reference.md)** - the complete agent specification
