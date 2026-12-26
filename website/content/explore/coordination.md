+++
title = "Which agent produces the answer?"
description = "Compare one selected specialist, sequential stages, independent analyses and a discussion on a shared thread."
template = "compare.html"
weight = 4
[extra]
question = "Should one agent answer, or should the team work together?"
control = "Choose a coordination pattern"

[[extra.views]]
label = "Router"
source = "examples/yaml/orchestration/customer_support_router.yaml"
title = "Choose one recipient"
steps = ["customer question", "routing", "billing or technical", "parent reply"]
meaning = "The parent evaluates transitions. A delegate state names one registered child; this is not a broadcast. Both children can exist without both receiving this request."
input = "The selected child receives the current message by default. Parent conversation history needs a separate context choice."
output = "The parent returns the delegated response. A missing child binding is not an invitation to use another specialist."
check = "Compare the selected state, delegate ID and child response. A billing state alone does not prove a billing operation occurred."

[[extra.views]]
label = "Pipeline"
source = "examples/yaml/orchestration/content_pipeline.yaml"
title = "Pass work from one stage to the next"
steps = ["request", "writer", "reviewer", "editor"]
meaning = "One request starts a sequence. The reviewer reads the draft. The editor needs both the draft and the feedback, not just the previous output."
input = "The editor’s template names stages.writer and stages.reviewer alongside original_input. The writer does not receive the reviewer’s later comments."
output = "The editor produces the last stage output. The timeout covers the whole pipeline, not each stage separately."
check = "Inspect stage outputs in order. Compare the writer’s draft with the editor’s input before judging the final revision."

[[extra.views]]
label = "Concurrent"
source = "examples/yaml/orchestration/stock_analysis_concurrent.yaml"
title = "Combine independent answers"
steps = ["one request", "three parallel analyses", "synthesis"]
meaning = "Three analysts work on the same framed input. Their declaration order is not a timeline. This example does not fetch or verify live market data."
input = "Each child gets the same request with a specialty instruction, not the other analysts’ replies. Each has its own timeout."
output = "The configured synthesizer combines available results. With the example’s defaults a partial result can proceed, but zero successful analyses cannot."
check = "Check each child’s status and response before reading the synthesis. A fluent summary does not establish that all three answered."

[[extra.views]]
label = "Group chat"
source = "examples/yaml/orchestration/code_review_group_chat.yaml"
title = "Discuss a shared thread"
steps = ["review topic", "round-robin discussion", "agreement or limit"]
meaning = "The architect, security reviewer and performance reviewer take turns. Unlike independent analyses, later participants can react to earlier comments."
input = "The initial topic and accumulating discussion inform each speaker. Use only synthetic code in a live example."
output = "This consensus example returns a formatted discussion, not a guaranteed agreement. Consensus checks, lack of progress or the round limit can end it."
check = "Inspect transcript, round count and termination reason together. Stopping at the limit is not consensus."
+++

## Trace a real request

[Compare the runnable patterns](@/examples/_index.md#yaml-orchestration) in a source checkout with the adjacent child definitions. Live examples send data to model providers and can incur multiple charges. To check a configuration without running it, use [CLI validation](@/docs/cli.md#explain-llms).

[Inspect results](@/docs/multi-agent-patterns.md#inspect-the-combined-result) · [Try a support router](@/examples/recipe-delegate-support.md) · [Compare state changes](@/explore/support.md)
