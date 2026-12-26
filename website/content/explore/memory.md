+++
title = "What survives the next turn?"
description = "Separate recent messages, saved conversations, actor facts and image originals. A saved picture is not permission to send it."
template = "compare.html"
weight = 3
[extra]
question = "Can we look at the second picture again?"
control = "Choose what happens next"

[[extra.views]]
label = "Next turn"
source = "examples/yaml/session/pictures.yaml"
title = "Mentioning a picture does not attach it"
steps = ["previous reply", "select an original", "review sharing"]
meaning = "Compare three retention choices for two submitted pictures. The example uses persistent. A new text turn does not automatically include either original; retries or tool follow-ups within the same turn can resend bytes."
history = "A description may remain in recent messages. It cannot restore the image bytes."
snapshot = "No save is required to continue this running chat."
facts = "The pictures example does not enable actor facts."
images = "With turn, attach again. With session or persistent, select a valid original explicitly. Check its number with /images before using /reuse 2."
check = "Inspect the new draft and the destination before submission. Selecting an image and sending it are separate actions."

[[extra.views]]
label = "Save"
source = "examples/yaml/session/pictures.yaml"
title = "Decide whether the save includes originals"
steps = ["/save review", "inspect scope", "originals or text"]
meaning = "In the persistent example, review the count, storage location and replacement impact. Confirm originals or text with the displayed code. Saving is not a model request."
history = "A conversation can contain sensitive descriptions even without attached originals."
snapshot = "A confirmed save writes to the example’s private SQLite database. Text-only replacement unlinks originals from that save."
facts = "Saving conversation history is not the same as extracting facts."
images = "Only persistent retention supports an original-inclusive save. The session store here means SQLite storage, not session retention."
check = "Confirm the saved scope and count. A text-only save cannot supply a missing original after restart."

[[extra.views]]
label = "Restart"
source = "examples/yaml/session/pictures.yaml"
title = "Restore the catalog, then choose again"
steps = ["/load review", "/images", "/reuse 2", "new turn"]
meaning = "Reopen the same private database. Loading the catalog does not read or send the original. If the second image is still listed and usable, select its current number and review the destination for the new question."
history = "A fresh process starts without the previous in-memory window. A restored description can outlive its picture."
snapshot = "Load the saved conversation explicitly. A new empty database cannot supply it."
facts = "A restored transcript alone is not proof of actor-specific recall."
images = "Turn and session copies are gone. A persistent original must have been saved and must still be valid. The first save starts its clock; saving again does not renew it."
check = "If the save was text-only or the original expired, reattach it or cancel. Otherwise verify that only the chosen image is in the sharing prompt."

[[extra.views]]
label = "Switch players"
source = "examples/yaml/session/multi_actor.yaml"
title = "A new player changes the facts, not the conversation"
steps = ["Harbor guard", "change player.id", "select that player’s facts"]
meaning = "This is a different example. A host gives the same guard a new player identity between turns. Changing the display name alone does not switch the fact store."
history = "Messages and a compacted summary can still describe the previous player."
snapshot = "Changing actors neither resets this runtime nor loads a separate conversation."
facts = "The guard uses the current player.id with the agent identity. Use distinct, trusted IDs rather than a shared placeholder."
images = "This example has no image policy. An actor ID does not grant access to another person’s attachments."
check = "Use synthetic players and compare /facts separately from visible chat. Independent customers need separate runtimes and authorized storage scopes."
+++

## Check the boundary

[Save and reselect pictures](@/docs/cli.md#saved-images) or [compare two players](@/examples/_index.md#yaml-session). Use disposable data and a private directory. The examples write SQLite files. Live requests can disclose messages or approved images to OpenAI and incur charges.

[Memory and identity](@/docs/memory-and-identity.md#choose-what-to-remember) · [Image policy](@/docs/yaml-reference.md#image-policy) · [One running conversation](@/examples/recipe-conversation-memory.md)
