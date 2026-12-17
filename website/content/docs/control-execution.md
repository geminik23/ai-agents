+++
title = "Control Execution"
weight = 21
template = "docs.html"
description = "Make tool access explicit, add approval, and inspect what actually executed."

[extra]
group = "build"
+++

Tool access is an execution decision. The prompt explains the agent's task, while tool declarations, policy, and human approval determine which operations may proceed. Start with the smallest set of tools needed for the task.

## Check a calculator grant

**Did the calculator run, or did the model just say 408?** Switch from the first chat to the [Tools recipe](@/examples/recipe-use-tools.md). You need a [source checkout](@/docs/getting-started.md#option-3-from-source) and Cargo. The test supplies model responses, not calculator results. It needs no provider key.

**Terminal · repository root (POSIX shell).** Start with a new directory name so you can distinguish all three reports. Copy the agent, not the test. The `--agent` argument selects your copy instead of the suite’s default agent.

```sh
mkdir calculator-lab
cp examples/yaml/basic/simple_tools.yaml calculator-lab/agent.yaml
cargo run -p ai-agents-cli -- eval --agent calculator-lab/agent.yaml \
  --scenarios examples/eval/mocked/basic/simple_tools_mocked.yaml \
  --output calculator-lab/allowed
```

**Observe:** expect one passing scenario. The [suite](https://github.com/geminik23/ai-agents/blob/main/examples/eval/mocked/basic/simple_tools_mocked.yaml) requires one successful calculator execution, the expression `24 * 17`, the result `408.0` and no clock or echo call.

**Change one grant.** In `calculator-lab/agent.yaml`, remove only `- name: calculator` under `tools:`. Leave `datetime`, `echo`, the prompt and the suite untouched. Predict which assertion will fail, then repeat the test:

```sh
cargo run -p ai-agents-cli -- eval --agent calculator-lab/agent.yaml \
  --scenarios examples/eval/mocked/basic/simple_tools_mocked.yaml \
  --output calculator-lab/removed
```

**Expected failure:** open `calculator-lab/removed/failures.md`. Look for a failed `tool_called` assertion with **0 matching successful executions** instead of 1. A file error, invalid configuration or zero scenarios is not this result. If it still passes, check that `--agent` points to the file you edited.

**Restore and check.** Put the calculator entry back at its original indentation. Run the same check with a fresh destination:

```sh
cargo run -p ai-agents-cli -- eval --agent calculator-lab/agent.yaml \
  --scenarios examples/eval/mocked/basic/simple_tools_mocked.yaml \
  --output calculator-lab/restored
```

Expect one pass again. Compare the three [reports](@/docs/test-and-observe.md#read-the-reports). A grant lets a live model request a tool; it does not force the model to use it. A correct answer alone cannot establish execution.

## Declare access before adding approval

Omitting top-level `tools`, or using `tools: []`, grants no ordinary tools. A registered implementation is not automatically available to every agent. Runtime and state scopes can narrow the allowed set further.

The [approval example](@/examples/recipe-approve-tools.md) allows `http` and asks for approval before each request. This excerpt belongs inside its agent definition:

```yaml
# Permit HTTP requests and require a human decision before execution.
tools:
  - http

hitl:
  default_timeout_seconds: 120 # Seconds to wait; the default is 300.
  on_timeout: reject          # Reject unanswered requests; also the default.
  tools:
    http:
      require_approval: true  # Pause before this tool; the default is false.
      approval_context: [method, url]
      approval_message: "Approve {{ method }} request to {{ url }}?"
```

Run the complete example from its recipe. With the CLI's interactive approval handler, try approving one request and rejecting another. Approved requests make real HTTP calls; the mocked evaluation on the recipe replaces both the model and tool for a deterministic test.

## Understand the execution boundary

An operator approves an HTTP request. While the prompt is open, the host changes its policy to disallow the destination. Can the request still go out on the strength of that approval? No. The [shared runtime](@/docs/concepts.md#architecture) checks the call again before invoking the tool.

<figure class="docs-flow">
  <picture>
    <source media="(max-width: 659px)" srcset="/img/diagrams/tool-execution-narrow.svg" width="320" height="568">
    <img src="/img/diagrams/tool-execution.svg" width="660" height="508" alt="The executor checks scope, schema and policy before any required approval. It rechecks final inputs and acquires resource locks for final admission. Automatic denial, human rejection or a failed recheck prevents invocation.">
  </picture>
  <figcaption>The dashed paths end before the tool runs. Human approval cannot override an automatic denial, and approval alone is not evidence of execution.</figcaption>
</figure>

The runtime validates tool arguments against the registered implementation's JSON Schema before approval and checks the final arguments against the live implementation before invocation. Custom tools and MCP tools should publish self-contained input schemas. Local definitions and references are supported. An unresolved reference makes the tool unavailable.

A security rule and an explicit tool rule can both ask about the same call. Approving the first does not approve the second. If the first expires while you review the second, the tool cannot start. An interactive terminal may still wait for input; a late `yes` has no authority. At a retained task prompt, use `stop` or `cancel` to end the wait. See [approval deadlines and timeout policy](@/docs/yaml-reference.md#hitl-human-in-the-loop).

Approval is bound to the reviewed operation. If a reviewer edits the arguments, the final values must pass the checks again. The executor holds the necessary resource locks while checking that the runtime, policy and state are still current. An [additional task turn](@/docs/task-autonomy.md#from-an-objective-to-verified-work) does not grant permission to repeat a call.

A tool also needs its host implementation. Tools such as `command`, `diagnostics`, and `web_search` require explicit host support; registering their names in YAML cannot supply that support. The [built-in tool reference](@/docs/built-in-tools.md) describes each tool's requirements.

## Treat mutation as an explicit capability

Filesystem mutation tools execute when `dry_run` is omitted. Set `dry_run: true` to request a supported preview or validation path. Actual mutation still requires applicable write policy and approval or an explicit trusted-policy exemption.

For a file-editing application, define the permitted workspace and paths, choose which changes need approval, and test both allowed and denied operations. A successful model response is not evidence that a write occurred. Inspect the tool result's mutation fields and execution record.

These are framework execution controls. Applications remain responsible for their process permissions and deployment isolation.

## Verify denial as well as success

The [test and observe guide](@/docs/test-and-observe.md) shows how to read execution evidence. In a suite, pair approval assertions with `tool_called.executed` to distinguish an accepted request from an implementation that actually ran. Test rejection and timeout paths, including the visible response after cancellation.

For provider failures, configure [error recovery](@/docs/yaml-reference.md#error-recovery) intentionally. Model-role inheritance selects a configured alias; it is not a retry or provider-failure fallback strategy.

Continue with [tool security](@/docs/yaml-reference.md#tool-security), [HITL](@/docs/yaml-reference.md#hitl-human-in-the-loop), and the [Rust host integration guide](@/docs/rust-api.md#custom-tools).
