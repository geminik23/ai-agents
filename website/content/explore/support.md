+++
title = "Who answers a support question?"
description = "Follow the same sign-in problem through a change of instructions or delegation to a registered specialist."
template = "compare.html"
weight = 2
[extra]
question = "I can’t sign in."
control = "Choose a state or a specialist"

[[extra.views]]
label = "Greeting"
source = "examples/yaml/state-machine/support_state_machine.yaml"
state = "greeting"
title = "One agent chooses its next instructions"
steps = ["CustomerSupportAgent", "greeting", "possible branches"]
meaning = "This conversation starts in greeting. The YAML lists possible destinations, but a model evaluates the language in each condition. A sign-in message is not a guaranteed transition."
check = "Look at the current state in the CLI. A helpful answer alone does not tell you which branch was taken."

[[extra.views]]
label = "Technical issue"
source = "examples/yaml/state-machine/support_state_machine.yaml"
state = "technical_support"
title = "The same agent asks for details"
steps = ["greeting", "technical_support", "gathering_info"]
meaning = "If the technical condition matches, the parent state names its initial child. Entering gathering_info is structural, not a second classification or a call to a different agent."
check = "Find technical_support.gathering_info in the state trace. Compare the parent instructions with the question the nested state should ask."

[[extra.views]]
label = "Solution"
source = "examples/yaml/state-machine/support_state_machine.yaml"
state = "technical_support"
child = "proposing_solution"
title = "A failed solution can lead back to a question"
steps = ["gathering_info", "proposing_solution", "gathering_info or exit"]
meaning = "The agent can propose a fix when it has enough information. A sibling transition stays inside technical_support; a caret targets a root state."
check = "Compare a failed fix with a confirmed resolution. Check the transition target, not just the tone of the reply."

[[extra.views]]
label = "Escalation"
source = "examples/yaml/state-machine/support_state_machine.yaml"
state = "escalation"
title = "A global condition can change the active state"
steps = ["any state", "global condition", "escalation"]
meaning = "The global rule can apply outside technical support. The new prompt asks for a summary; it does not connect a human or open a ticket."
check = "Check the state change. A real transfer would require a separate integration and evidence from that system."

[[extra.views]]
label = "Clarification"
source = "examples/yaml/state-machine/support_state_machine.yaml"
state = "confused"
title = "Repeated routing misses trigger clarification"
steps = ["no transition", "miss limit", "confused"]
meaning = "This example counts consecutive misses, not all messages. The fallback asks for clarification and can route the answer again."
check = "Compare the configured limit with the transition history. A model may find a match before the limit is reached."

[[extra.views]]
label = "Specialist"
source = "examples/yaml/orchestration/customer_support_router.yaml"
state = "technical_help"
title = "A registered child handles the message"
steps = ["routing", "technical_help", "technical"]
meaning = "Switch to the router example. The parent owns technical_help, but delegate names a child registered at startup. By default the child receives the current input, not a copy of the full parent conversation."
check = "Match the delegate ID to its child file. Then look for a delegate call and its response; entering the parent state is not proof of child execution."

[[extra.views]]
label = "Billing"
source = "examples/yaml/orchestration/customer_support_router.yaml"
state = "billing_help"
title = "Another branch selects a different child"
steps = ["routing", "billing_help", "billing"]
meaning = "An invoice question can lead to billing_help instead. Only the selected specialist handles delegated input. The parent can return to routing for a new question."
check = "Compare the billing and technical child definitions. The registration name, not the state label, identifies the recipient."
+++

## Try both definitions

Compare the [single-agent support example](@/examples/recipe-support-states.md) with the [specialist router](@/examples/recipe-delegate-support.md). Keep the router’s child files beside it. Use the fixed checks first; an interactive run sends messages to a provider and may cost money.

[State transitions](@/docs/build-behavior.md#separate-a-conversation-into-states) · [Delegation](@/docs/multi-agent-patterns.md#start-with-a-support-router) · [Other team patterns](@/explore/coordination.md)
