+++
title = "AI Agents v1.2: When One Turn Isn’t Enough"
date = 2026-12-12
description = "Follow a code repair, a support ticket, and a shop order to see when the Autonomy Runner should carry a task forward and when the next move belongs to the user."
template = "blog-page.html"
[taxonomies]
tags = ["release", "design"]
[extra]
practice = "repair-a-repository-in-the-linux-cli"
+++

AI Agents v1.2 introduces the [Autonomy Runner](@/docs/task-autonomy.md) for tasks that outlast a single conversation turn.

An agent can call several tools, write a clear summary, and still not be done. Ask a coding agent to fix a bug and run the regression test. Suppose it reproduces the failure, identifies the cause, and explains exactly what needs to change.

The answer may be entirely accurate. The bug is still there.

You can ask the model to keep working. You can also write a loop around the agent and call it again whenever a check fails. But that loop soon has decisions of its own. What counts as a successful repair? When should it ask for help? If the user answers later, how much of the original budget is left?

The [v1.0 runtime](@/blog/announcing-v1.md#what-comes-after-v1-0) could already plan and call multiple tools within one turn. With v1.2, you can tell the runner in YAML which checks must pass and what to do if the agent tries to finish early. The runner keeps the same objective across work turns and pauses.

You define what completion means for your application. The framework manages the loop.

## One repair, more than one turn

In the Linux CLI walkthrough, the request is to check a regression and repair the failure. The first test fails. The agent reports the failure and tries to finish.

Two lines from the repository agent’s YAML separate the decisions:

```yaml
completion: {validator_passed: work}
premature_finish: {action: ask_user, on_unavailable: stop}
```

The first line names the check that must pass. The repository host supplies `repository.receipts`, the validator behind `work`. For this repair, it checks that an edit was applied and that the requested test passed on the current source.

Suppose the test passes and the agent makes one more edit. The earlier result is still true. It’s just true of a different version of the code.

The second line tells the runner what to do if the check hasn’t passed when the agent tries to finish. The walkthrough runs the same request twice, changing just one value in the YAML: `action`.

With `ask_user`, the CLI asked for guidance after the failed test. The operator stopped there. No files were edited.

With `continue`, the agent proposed a fix. The operator approved the edit and separately approved another test run. One edit was applied, and the test passed.

The model replies were scripted so you can [reproduce both runs without a model key](@/docs/verified-workflows.md#coding-what-happens-after-a-test-fails). The edits and test runs were real.

<figure style="max-width: 876px; margin: 1.5rem auto">
  <picture>
    <source media="(max-width: 840px)" srcset="task-completion-narrow.svg" width="420" height="510">
    <img src="task-completion.svg" width="876" height="266" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0 auto .5rem" alt="The repository host checks the model reply against edit and test records for the current source. The Autonomy Runner uses the work check result to finish, ask for guidance, or start another work turn.">
  </picture>
  <figcaption>The dashed arrow shows where <code>continue</code> leads: back to a work turn. It doesn’t approve the next edit or test run. Both requests still go through the shared tool executor.</figcaption>
</figure>

## A pause is still part of the task

Sometimes the agent can’t make progress until someone answers a question. In the offline support example, the agent records a ticket reference before asking for more information.

When the answer arrives, the runner resumes the same task. The ticket reference is still available, so the agent doesn’t have to look it up again. The original limits still apply, and model calls made before the pause still count.

The repository host checked an edit and a test run. The support host checks whether the ticket was resolved or an escalation was recorded. Both use the same runner.

## An order can stay a conversation

The Order Resolution Agent also works in several steps, but it doesn’t use the Autonomy Runner. A customer can place an order, replace one item, and later cancel. Cancelling isn’t unfinished work left over from the purchase. It’s a decision the customer hasn’t made yet.

In the recorded conversation, a live model placed an $8.50 order through a local demo shop’s HTTP API. A replacement brought the total to $10.00. Each change, including the eventual cancellation, required separate approval. On the customer’s final status question, the agent read the same order back from the API and reported `Cancelled`. The shop kept inventory in memory. No payment or shipment took place.

After a confirmed purchase, the right next step is to wait for the customer. After the first failed test, the developer still wants the same repair.

The number of tool calls won’t tell you whether you need an autonomous task. Ask a simpler question: when the agent finishes its turn, has it finished the work?

Upgrading a Rust application from 1.1.x? Check the [migration guide](@/docs/migrating-from-1-1-2.md) for source-breaking changes and the new Rust 1.94 minimum.

If you want to try it:

- [Run your first autonomous task](@/docs/configure-autonomy-task.md) - choose an audience and check the tutor’s explanation using the CLI and OpenAI.
- [Repair a repository with your model](@/docs/verified-workflows.md#repair-a-repository-in-the-linux-cli) - review each proposed change and check the result yourself on Linux.
- [Follow a task across a pause](@/docs/task-autonomy.md#3-run-a-real-domain-round-trip-offline) - run the offline support example to see how a pending question and its answer belong to the same task.
- [Manage an order in conversation](@/docs/verified-workflows.md#manage-an-order) - place an order in the demo shop, change it, and ask the agent to read it back.
