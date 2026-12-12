+++
title = "Documentation"
description = "Learn to build AI agents with YAML and Rust. Find getting-started guides, configuration and API references, tool policies, and evaluation workflows."
sort_by = "weight"
template = "docs-index.html"
transparent = false

[extra]
seo_title = "Rust AI Agent Framework Documentation"
[[extra.starts]]
title = "Run with the CLI"
label = "YAML first"
description = "Install the CLI, configure a provider, and start a conversation."
path = "docs/getting-started.md"
anchor = "your-first-agent-cli"
[[extra.starts]]
title = "Embed in Rust"
label = "Your application"
description = "Load the same YAML in a Rust host and extend the runtime with traits."
path = "docs/getting-started.md"
anchor = "your-first-agent-rust"
[[extra.starts]]
title = "Use a local model"
label = "Ollama"
description = "Run a downloaded model locally without a hosted provider API key."
path = "docs/getting-started.md"
anchor = "start-with-a-local-model"
[[extra.starts]]
title = "Run your first evaluation"
label = "No API key"
description = "Exercise the runtime with fixed model responses and inspect the reports."
path = "docs/getting-started.md"
anchor = "start-with-a-mocked-evaluation"
[[extra.starts]]
title = "Your first autonomous task"
label = "CLI with OpenAI"
description = "Answer a tutor’s question and see how the runner checks the explanation before finishing."
path = "docs/configure-autonomy-task.md"
anchor = "should-the-agent-keep-working"
[[extra.starts]]
title = "Build, host and evaluate a task"
label = "Task execution"
description = "Connect your own checks in Rust, handle a pause and evaluate the same task host."
path = "docs/task-autonomy.md"
anchor = "from-an-objective-to-verified-work"
+++

Start with a conversation or [see how the runtime fits together](@/docs/concepts.md#architecture). For a hands-on example, [repair a repository with your model on Linux](@/docs/verified-workflows.md#repair-a-repository-in-the-linux-cli). To check the two repair policies without a provider key, [reproduce the scripted comparison](@/docs/verified-workflows.md#coding-what-happens-after-a-test-fails).

**Upgrading from 1.1.x?** Building 1.2 requires Rust 1.94 or newer. Check the [migration guide](@/docs/migrating-from-1-1-2.md) for model defaults, Rust source-breaking changes and report formats before updating dependencies.
