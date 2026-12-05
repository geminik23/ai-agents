"""Run a no-key goal review through the development CLI. Expiry waits for the real review deadline."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import termios
import time
from unittest.mock import patch

import test_session as fixture


def tui(cli, root, yaml, directory, decision, delay):
    # Use the same terminal emulator and restoration check as the standard CLI PTY tests.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/ai-agents-cli/tests"))
    from tui_pty import Screen, assert_terminal_restored, terminal_session

    with terminal_session() as (master, slave, child):
        original = termios.tcgetattr(slave)
        screen = Screen()
        started = stopping = False
        answered = set()
        process = subprocess.Popen(
            [cli, "run", str(yaml), "--share-workspace", "--results", str(directory / "results")],
            cwd=root, stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
        )
        try:
            limit = time.monotonic() + 40
            while process.poll() is None and time.monotonic() < limit:
                if select.select([master], [], [], 0.1)[0]:
                    data = os.read(master, 65536)
                    if b"\x1b[6n" in data:
                        os.write(master, b"\x1b[1;1R")
                    screen.feed(data)
                display = screen.text()
                if not started and "Type a message" in display:
                    os.write(master, b"Run the tests.\r")
                    started = True
                match = re.search(r"DECISION (\d+)", display)
                if match and match[1] not in answered and not stopping:
                    number = len(answered)
                    answered.add(match[1])
                    if number == 0:
                        reply = "Explain instead."
                    elif number == 1:
                        begin = time.monotonic()
                        reply = delay()
                        limit += time.monotonic() - begin
                    elif decision == "confirm":
                        reply = "continue"
                    else:
                        os.write(master, b"\x03")
                        stopping = True
                        continue
                    os.write(master, reply.encode() + b"\r")
                if not stopping and "Here is the explanation." in display and not match:
                    os.write(master, b"\x03")
                    stopping = True
            assert process.poll() == 0, screen.text()
            assert_terminal_restored(original, slave)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def verify(mode, decision):
    cli = os.environ["AI_AGENTS_CLI_BIN"]
    case = fixture.RepositorySession("test_context")
    case.setUp()
    try:
        directory = case.work / f"{mode}-{decision}"
        directory.mkdir()
        yaml = directory / "agent.yaml"
        yaml.write_text(fixture.YAML.read_text().replace(
            "provider: openai,", f"provider: openai-compatible, function_calling: true, base_url: {case.url},"
        ))
        case.steering.append(True)
        case.requirements.extend([1, 0])
        case.test_requirements.append(1)
        case.replies.extend(["No receipt.", "Here is the explanation."])
        journal = directory / "results/events.jsonl"

        def reply():
            if decision == "expire":
                prompts = [json.loads(line) for line in journal.read_text().splitlines()]
                expires = next(e["expires_at"] for e in prompts
                               if e["event"] == "interaction" and e["kind"] == "objective_review")
                time.sleep(max(0, datetime.datetime.fromisoformat(expires).timestamp() - time.time()) + 0.1)
            return "no" if decision == "reject" else "yes"

        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-fixture", "TERM": "xterm-256color"}):
            if mode == "plain":
                steps = [("You > ", "Run the tests."), ("Question: Completion is not proven", "Explain instead."),
                         ("Replace the current objective", reply)]
                if decision == "expire":
                    steps.append(("[control rejected]", "stop"))
                elif decision == "confirm":
                    steps.append(("Host continuation:", "continue"))
                else:
                    steps.append(("Question: Completion is not proven", "stop"))
                fixture.drive([cli, "run", str(yaml), "--plain", "--share-workspace", "--results", str(journal.parent)],
                              directory, steps + [("You > ", "/quit")], cwd=case.root)
            else:
                tui(cli, case.root, yaml, directory, decision, reply)

        events = [json.loads(line) for line in journal.read_text().splitlines()]
        proposal = next(e for e in events if e["event"] == "interaction" and e["kind"] == "objective_review")
        assert proposal["prompt"] == "Explain instead." and proposal["expires_at"]
        related = [e for e in events if e.get("request_id") == proposal["request_id"]]
        assert related[1]["decision"] == ("reject" if decision == "reject" else "confirm")
        outcome = related[2]
        if decision == "expire":
            assert outcome["outcome"] == "expired" and "proposal_applied" not in outcome, outcome
        else:
            assert outcome["outcome"] == "acknowledged"
            assert outcome["proposal_applied"] == (decision == "confirm")
            assert outcome["objective_revision"] == proposal["objective_revision"] + int(decision == "confirm")
        last = next(e["task"] for e in reversed(events) if e["event"] == "answer")
        assert last["objective"] == ("Explain instead." if decision == "confirm" else "Run the tests.")
        assert not any(e["event"] in ("mutation", "test") for e in events)
        report = subprocess.check_output([sys.executable, str(fixture.HERE / "report.py"), str(journal.parent)], text=True)
        for value in ("Presented prompt", "Submitted reply", "Runtime outcome", proposal["request_id"], outcome["outcome"]):
            assert value in report
        (directory / "session.md").write_text(report)
        print(mode, decision, outcome["outcome"], directory if os.getenv("REPOSITORY_TEST_RESULTS") else "")
    finally:
        case.doCleanups()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plain", "tui"])
    parser.add_argument("decision", choices=["confirm", "reject", "expire"])
    args = parser.parse_args()
    verify(args.mode, args.decision)
