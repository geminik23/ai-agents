+++
title = "Your first autonomous task"
weight = 11
template = "docs.html"
description = "Build a tutor that asks who the reader is before explaining database checkpoints. Run it from the CLI and see what counts as finished."

[extra]
group = "start"
lookup = [
  { anchor = "should-the-agent-keep-working", terms = "ask_user|tutor|first task", note = "First task: require a successful question and a graded explanation.", priority = 2 },
]
+++

## Should the agent keep working?

A beginner and a database operator ask the same question: “What is a database checkpoint?” A beginner might need an analogy. An operator might want to know how much work the database must redo after a crash. Before the agent writes an explanation, you want it to ask who will read it.

An ordinary chat can ask that question. A **task** lets you make the question part of the completion rule. Even a well-written explanation cannot finish this task if the agent skipped the question tool.

You’ll use the [1.2 CLI](@/docs/getting-started.md#option-1-cli-only-fastest), one YAML file and a terminal. Start in an empty directory. You don’t need a database or a source checkout.

**Two checks, one goal.** The question tool must succeed **and** the explanation must pass a model review. This is a different file from the homepage’s chat-only Tutor.

<figure class="docs-flow tutor-flow">
  <img src="/img/diagrams/first-task.svg" width="660" height="410" alt="The runtime asks the reader, then returns an answer and tool record. The runner evaluates the answer against criteria and checks both conditions within the task limits.">
  <ol>
    <li><strong>Reader:</strong> request an explanation and answer the question.</li>
    <li><strong>Runtime:</strong> record the tool result and produce a reply.</li>
    <li><strong>Judge:</strong> grade the proposed reply against the criteria.</li>
    <li><strong>Runner:</strong> check both conditions and the remaining limits.</li>
  </ol>
  <figcaption>One possible path, not terminal output. Solid arrows request work; dashed arrows return results. The judge sees the objective, proposed answer and criteria, not a separate copy of your selection.</figcaption>
</figure>

## Save the agent

Save this complete file as `agent.yaml`. The only tool it grants is `ask_user`.

```yaml
name: CheckpointTutor
system_prompt: |
  Before explaining the topic, call ask_user once to ask who the reader is.
  Offer two options in order: Beginner, Database operator.
  Use the answer to choose the level of detail. Start with Audience: followed
  by the chosen audience. Explain the topic with one example in under 150 words.
  If you need to revise, reuse the answer instead of asking again.
llms:
  main: {provider: openai, model: gpt-6.1-terra, protocol: responses, reasoning_effort: medium, tool_choice: auto, max_tokens: 4096}
  judge: {provider: openai, model: gpt-6.1-terra, protocol: responses, reasoning_effort: medium, max_tokens: 4096}
llm: {default: main}
tools: [ask_user]
autonomy:
  enabled: true
  max_turns: 3
  max_llm_calls: 8
  hitl: {on_user_question: pause_run}
  validation:
    checks:
      - id: explanation
        adapter: builtin.judge
        schedule: completion
        config:
          llm: judge
          pass_threshold: 0.8
          criteria:
            - The answer names its audience and explains database checkpoints at that level.
            - The answer includes a concrete example of how a checkpoint helps recovery.
  completion:
    all:
      - tool_called: {id: ask_user, count_gte: 1, executed: true, success: true}
      - validator_passed: explanation
  premature_finish: {action: continue}
```

Check the file from the same directory:

```sh
ai-agents-cli validate agent.yaml
```

Look for `Valid agent spec: CheckpointTutor`. Validation checks the configuration. It doesn’t run the task or check your model access.

## Set limits before a live run

This example uses OpenAI for both writing and grading. Set `OPENAI_API_KEY` in your terminal environment, not in the file. The objective, your reply and generated content may be sent to OpenAI. Both roles can incur charges. Use sample information only.

The file allows **three work turns** and **eight managed model attempts** for the whole task, including grading. A turn can include a question, an answer and several model calls. Answering a question doesn’t reset the limits. The `max_tokens` setting bounds each individual output, not the total bill.

Keep explicit limits when adapting the example. Without configured limits or host ceilings, cumulative turns, model calls and active time are unbounded. See [profile fields and defaults](@/docs/yaml-reference.md#profile-fields-defaults-and-merging) for tool limits and the host requirements for a monetary ceiling.

## Run the task and answer the question

In the same terminal, supply the objective after the filename:

```sh
ai-agents-cli task run agent.yaml "Explain database checkpoints"
```

Wait for `Reply >` among the task events. The CLI can display the question as an ordinary tool prompt or as a task prompt labeled `Question:`. For example:

```text
[ordinary question] Who is the reader? Choose one: Beginner, Database operator.
Options: ["Beginner", "Database operator"]
Reply >
```

Choose **Beginner**. Enter `1` if it appears first. Follow the displayed order if it differs. The model chooses the wording and can also ask for free text. The CLI passes your reply back to the waiting task in the same process. You don’t need to repeat the objective or run a resume command.

Look near the end for a line starting with `Task` that includes a run ID, revision and status. On `Completed`, read the explanation below it. Does it name the beginner audience and explain recovery without assuming the reader already knows database terminology?

## What made the task finish?

The two entries under `completion.all` must both pass:

1. **Did the tool run?** `tool_called` requires at least one successful execution of `ask_user`. Printing a question as ordinary text doesn’t count.
2. **Does the answer meet the criteria?** `validator_passed: explanation` refers to the check named `explanation`. The built-in judge grades the proposed answer against the two criteria. A score of at least `0.8` passes.

**Read the events, not just the reply.** Look for `ToolCompleted` with `executed: true` and `success: true`, and `ValidationCompleted` with `outcome: pass` in this single-tool, single-check example. The public events protect identifiers and do not print the judge’s numeric score. `0.8` is the configured threshold. The [JSON result](@/docs/cli.md#output-cancellation-and-exit) gives status and counters rather than the full explanation.

| If you observe… | How to interpret it |
| --- | --- |
| A question in the text but no successful tool execution | The question condition is unmet, even if the explanation passes. |
| A successful question but a valid grade below the threshold | Another work turn is possible within the limits. |
| An invalid judge result | This is not a low grade. Inspect the failure reason before retrying. |

**Check the audience yourself.** Compare the stated audience with what you actually chose. `Completed` means the configured checks passed, not that every fact or the audience choice was independently verified.

If the agent tries to finish too early, [`premature_finish.action: continue`](@/docs/yaml-reference.md#profile-fields-defaults-and-merging) lets the runner start another work turn toward the same objective. It doesn’t grant new permissions. A first answer can pass immediately; a question and reply alone don’t imply a second work turn.

## Change only the audience

Run the same command again and choose **Database operator** this time. This starts a new task with its own limits and may incur another charge. Compare the two explanations. Does the second one discuss recovery work or log replay rather than simply changing the heading?

If the CLI is still waiting at `Reply >`, answer the pending question. If it finishes with `LimitReached`, look at the turn and attempt counts before raising any limit. A missing tool call can keep the task open even if the judge likes the answer. See [task outcomes and exit codes](@/docs/cli.md#output-cancellation-and-exit) for other results.

## Next on Linux: repair a failing test

With the tutor, you started a task explicitly with `task run`. The [repository repair walkthrough](@/docs/verified-workflows.md#repair-a-repository-in-the-linux-cli) starts a conversation with `run` instead. The active `repository` state turns your request into a task. You review the proposed edit and test command yourself, then check the changed source.

There are two different uses of `ask_user` here. The tutor calls a **tool** to learn who the reader is. The repair agent’s `premature_finish.action` is a **policy**: if the agent tries to finish without proving the repair, should the runner ask you for guidance or give it another work turn? Neither choice approves a file change.

For tasks outside a repository, see [Build, host and evaluate a task](@/docs/task-autonomy.md) to supply your own checks.
