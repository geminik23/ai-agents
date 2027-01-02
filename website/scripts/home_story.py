"""Build the four public Assistant files and check them against deterministic fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import tomllib

SITE = Path(__file__).resolve().parents[1]
CATALOG = SITE / "catalog"
AGENTS = SITE / "static/agents"
CHECKS = CATALOG / "home-story-checks.json"
STEPS = ("chat", "tools", "memory", "states")


def definitions():
    steps = tomllib.loads((CATALOG / "home-story.toml").read_text())["steps"]
    if tuple(step["key"] for step in steps) != STEPS:
        raise ValueError("Unexpected Assistant steps")
    text = ""
    for step in steps:
        key = step["key"]
        name = "assistant.yaml" if key == "chat" else f"assistant-{key}.yaml"
        block = step.get("block") if key != "chat" else (AGENTS / name).read_text()
        lines = block.splitlines()
        if not block.endswith("\n") or lines.count(step["focus"]) != 1:
            raise ValueError(f"Missing newline or ambiguous focus in {name}")
        if key != "chat" and [s for s in lines if not s.startswith(" ")] != [key + ":"]:
            raise ValueError(f"Expected one new root key in {name}")
        start = text.count("\n") + 1
        text += block
        step.update(file=name, start=start, line=start + lines.index(step["focus"]),
                    lines=lines, yaml=text)
    return steps


def turn(question, reply, *checks):
    return {"input": question, "assert": {"all": [
        {"response_contains": reply}, *checks,
        {"tool_not_called": "datetime"}, {"tool_not_called": "echo"},
    ]}}


def cases():
    """Pair each displayed example with executable assertions, not report text."""
    chat = json.loads((CATALOG / "home-conversations.json").read_text())["agents"][0]
    no_calc = {"tool_not_called": "calculator"}
    calc = {"tool": "calculator", "arguments": {"expression": "24 * 17"}}
    answer = "408.0"
    request = "What is 24 * 17?"
    name, ack, ask, recall = "My name is Mira.", "Hi, Mira.", "What is my name?", "Your name is Mira."
    issue, support = "I cannot log in.", "Which error message do you see?"
    hello = "How can I help?"
    return {
        "chat": ([chat["response"]], [turn(chat["input"], chat["response"], no_calc)]),
        "tools": ([json.dumps(calc), answer], [turn(request, answer,
            {"tool_called": {"id": "calculator", "count": 1}},
            {"tool_called": {"id": "calculator", "executed": True, "success": True,
                             "count": 1, "source_in": ["llm"],
                             "args_executed": {"path": "expression", "eq": calc["arguments"]["expression"]},
                             "result_path": {"path": "result", "eq": 408.0}}})]),
        "memory": ([ack, recall], [turn(name, ack, no_calc), turn(ask, recall, no_calc,
            {"llm_request": {"user_contains": [name, ask], "assistant_contains": ack,
                             "same_request": True, "count": 1}})]),
        "states": ([hello, "1", support], [turn(issue, support, no_calc,
            {"state": "technical_support"}, {"state_history_contains": "technical_support"},
            {"response_not_contains": hello})]),
        "stay": ([hello, "0"], [turn("Hello!", hello, no_calc, {"state": "greeting"})]),
    }


def suite(name, case, responses, turns):
    return {"name": case, "agent": name, "settings": {"retries": 0, "isolation": "scenario"},
            "fixtures": {"llm": {"mode": "mock", "responses": responses}},
            "scenarios": [{"id": case, "turns": turns}]}


def checks(steps):
    examples = cases()
    for step in steps:
        key = step["key"]
        names = [key] if key != "states" else ["states", "stay", "tools", "memory"]
        for name in names:
            replies, turns = examples[name]
            if key == "states" and name in ("tools", "memory"):
                # The same single-model agent evaluates the greeting condition after each turn.
                replies = [replies[0], "0", replies[1]] if name == "tools" else [replies[0], "0", replies[1], "0"]
            case = name if key == name else f"{key}-{name}"
            yield step, suite(step["file"], case, replies, turns)


def manifest(steps):
    """Bind the expected results to exact public inputs, never to private report data."""
    inputs = {}
    for step, data in checks(steps):
        payload = step["yaml"] + json.dumps(data, sort_keys=True)
        inputs[data["name"]] = hashlib.sha256(payload.encode()).hexdigest()
    return inputs


def build(steps):
    checked = json.loads(CHECKS.read_text())
    if checked["mode"] != "mock" or manifest(steps) != checked["inputs"]:
        raise ValueError("Assistant walkthrough inputs changed. Verify with --verify before publishing.")
    for step in steps[1:]:
        (AGENTS / step["file"]).write_bytes(step["yaml"].encode())
    examples = cases()
    for step in steps:
        _, turns = examples[step["key"]]
        # Render the checked operation, never a second set of numbers in the template.
        assertions = turns[0]["assert"]["all"]
        if step["key"] == "tools":
            call = next(a["tool_called"] for a in assertions if a.get("tool_called", {}).get("executed"))
            step.update(tool=call["id"], expression=call["args_executed"]["eq"],
                        result=str(call["result_path"]["eq"]))
        if step["key"] == "states":
            initial = next(line.split(": ", 1)[1] for line in step["lines"] if line.startswith("  initial: "))
            step.update(initial=initial, destination=next(a["state"] for a in assertions if "state" in a))
        step["exchanges"] = [{"input": t["input"], "reply": t["assert"]["all"][0]["response_contains"]}
                             for t in turns]
    (CATALOG / "home-story.generated.json").write_text(json.dumps(steps, indent=2) + "\n")


def verify(cli, steps):
    """Exercise only fixed public inputs in a disposable directory without provider keys."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for step in steps:
            (folder / step["file"]).write_text(step["yaml"], encoding="utf-8")
            subprocess.run([cli, "validate", step["file"]], cwd=folder, env={}, check=True)
        for step, data in checks(steps):
            case = data["name"]
            path = folder / f"{case}.yaml"
            path.write_text(json.dumps(data))
            subprocess.run([cli, "eval", "--scenarios", str(path), "--output", case],
                           cwd=folder, env={}, check=True)
            report = json.loads((folder / case / "summary.json").read_text())
            scenario, = report["scenarios"]
            attempt, = scenario["attempts"]
            if (Path(report["agent"]).resolve() != (folder / step["file"]).resolve()
                    or report["passed"] != 1 or report["skipped"] or report["failed"]
                    or scenario["id"] != case or scenario["status"] != "passed"
                    or len(attempt["turns"]) != len(data["scenarios"][0]["turns"])
                    or not all(t["response_present"] and t["assertion_results"]
                               and all(a["passed"] for a in t["assertion_results"])
                               for t in attempt["turns"])):
                raise ValueError(f"Missing evidence for {case}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Check all public files with a local CLI and fixed fixtures")
    args = parser.parse_args()
    steps = definitions()
    if args.verify:
        verify(args.verify.resolve(), steps)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SITE, text=True).strip()
        CHECKS.write_text(json.dumps({"mode": "mock", "runtime_revision": revision,
                                      "inputs": manifest(steps)}, indent=2) + "\n")
    build(steps)
