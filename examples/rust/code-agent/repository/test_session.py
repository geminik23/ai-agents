"""Exercise the real foreground host against a synthetic local Chat Completions server."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import threading
import time
import unittest


@contextlib.contextmanager
def local_model(replies, requests, judgments):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            judging = "Evaluate the supplied data" in json.dumps(
                request["messages"][0].get("content")
            )
            if not judging and not replies:
                self.send_error(400, "unexpected extra request")
                return
            reply = (
                json.dumps({"overall_score": judgments.pop(0) if judgments else 1.0})
                if judging
                else replies.pop(0)
            )
            if callable(reply):
                reply = reply(request)
            message = {"role": "assistant", "content": reply}
            if isinstance(reply, tuple):
                name, arguments = reply
                assert name in {t["function"]["name"] for t in request["tools"]}
                message.update(
                    content=None,
                    tool_calls=[
                        {
                            "id": f"call_{len(replies)}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                )
            result = {
                "id": "chat-fixture",
                "object": "chat.completion",
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": (
                            "stop" if isinstance(reply, str) else "tool_calls"
                        ),
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()


def drive(cmd, folder, steps):
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    ) as proc, (folder / "terminal.txt").open("wb") as log:
        try:
            pending = b""
            for prompt, answer in steps:
                limit = time.monotonic() + 90
                while prompt.encode() not in pending:
                    if not select.select(
                        [proc.stdout], [], [], max(0, limit - time.monotonic())
                    )[0]:
                        raise AssertionError(f"missing {prompt!r}: {pending[-1300:]!r}")
                    chunk = os.read(proc.stdout.fileno(), 8192)
                    if not chunk:
                        raise AssertionError(f"host exited: {pending[-2000:]!r}")
                    pending += chunk
                    log.write(chunk)
                    log.flush()
                pending = pending.split(prompt.encode(), 1)[1]
                if callable(answer):
                    answer = answer()
                data = (answer + "\n").encode()
                log.write(data)
                proc.stdin.write(data)
            data, _ = proc.communicate(timeout=60)
            log.write(data)
            assert proc.returncode == 0, data[-2000:]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


HERE = Path(__file__).resolve().parent
YAML = HERE.parents[2] / "yaml/code-agent/repository.yaml"
FIXTURE = HERE.parent / "repair-eval/fixture"


class RepositorySession(unittest.TestCase):
    def setUp(self):
        parent = os.environ.get("REPOSITORY_TEST_RESULTS")
        if parent:
            self.work = Path(
                tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=parent)
            )
        else:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            self.work = Path(tmp.name)
        self.replies = []
        self.requests = []
        self.judgments = []
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.url = stack.enter_context(
            local_model(self.replies, self.requests, self.judgments)
        )
        self.root = self.work / "project"
        shutil.copytree(FIXTURE, self.root)
        self.lib = self.root / "src/lib.rs"
        self.read = ("file_read", {"path": str(self.lib)})
        self.edit = (
            "file_edit",
            {
                "path": str(self.lib),
                "old_text": "last.1 = end;",
                "new_text": "last.1 = last.1.max(end);",
            },
        )
        self.command = (
            "command",
            {
                "command": "cargo test --locked --offline --test acceptance",
                "cwd": str(self.root),
                "expected_test": "contained_then_overlapping",
            },
        )

    def session(self, replies, steps, action="ask_user", label="session"):
        self.replies.extend(replies)
        begin = len(self.requests)
        directory = self.work / label
        directory.mkdir()
        spec = YAML.read_text().replace(
            "provider: openai,",
            f"provider: openai-compatible, function_calling: true, base_url: {self.url},",
        )
        if action != "ask_user":
            self.assertEqual(spec.count("action: ask_user"), 1)
            spec = spec.replace("action: ask_user", "action: " + action)
        (directory / "agent.yaml").write_text(spec)
        cmd = [
            os.environ["CODE_AGENT_BIN"],
            "repository",
            str(self.root),
            "--agent",
            str(directory / "agent.yaml"),
            "--share-workspace",
            "--results",
            str(directory / "results"),
        ]
        # A loopback server accepts a synthetic credential only.
        from unittest.mock import patch

        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}):
            drive(cmd, directory, steps + [("You > ", "/quit")])
        self.assertFalse(self.replies)
        events = [
            json.loads(line)
            for line in (directory / "results/events.jsonl").read_text().splitlines()
        ]
        return events, self.requests[begin:]

    def test_context(self):
        (self.root / "PLAN.md").write_text("Unrelated operator notes.")
        options = "First option: discard a contained span. Second option: keep the greater endpoint."
        replies = [
            self.read,
            options,
            "It preserves nested spans.",
            self.read,
            self.edit,
            "Changed the assignment.",
            self.command,
            "The named case passed.",
        ]
        events, requests = self.session(
            replies,
            [
                ("You > ", "Compare two ways to address the range issue."),
                (
                    "You > ",
                    "Explain that second option without additional investigation.",
                ),
                ("You > ", "Implement the second option."),
                ("Reply > ", "yes"),
                ("You > ", "Now run the relevant regression for that change."),
                ("Reply > ", "yes"),
            ],
        )
        history = [
            r
            for r in requests
            if any(
                options in json.dumps(m.get("content")) and m.get("role") == "assistant"
                for m in r["messages"]
            )
        ]
        self.assertTrue(history, "prior answer must reach the actual model request")
        self.assertIn("last.1.max(end)", self.lib.read_text())
        self.assertEqual(
            (self.root / "PLAN.md").read_text(), "Unrelated operator notes."
        )
        self.assertEqual([e["success"] for e in events if e["event"] == "test"], [True])
        self.assertEqual(len([e for e in events if e["event"] == "mutation"]), 1)
        answers = [e["task"] for e in events if e["event"] == "answer"]
        self.assertEqual([a["status"] for a in answers], ["completed"] * 4)
        self.assertEqual(len({a["run_id"] for a in answers}), 4)
        starts = [
            idx for idx, event in enumerate(events) if event["event"] == "request"
        ]
        self.assertFalse(
            any(e["event"] == "tool" for e in events[starts[1] : starts[2]])
        )

    def test_review_and_changed_approval(self):
        original = self.lib.read_bytes()
        actions = [self.read, self.edit]
        events, _ = self.session(
            actions, [("You > ", "Review only. Do not edit."), ("Reply > ", "no")]
        )
        self.assertFalse(any(e["event"] in ("test", "mutation") for e in events))
        self.assertEqual(self.lib.read_bytes(), original)

        def external_edit():
            self.lib.write_bytes(original + b"\n")
            self.lib.write_bytes(original)
            return "yes"

        events, _ = self.session(
            [self.command, "The requested check did not run."],
            [("You > ", "Check the current source."), ("Reply > ", external_edit)],
            label="stale",
        )
        self.assertFalse(any(e["event"] == "test" for e in events))
        self.assertEqual(events[-1]["task"]["status"], "failed")

    def test_requested_document_and_second_repository(self):
        first = (
            "command",
            dict(
                self.command[1],
                command="cargo test --locked --offline --test acceptance empty_and_single",
                expected_test="empty_and_single",
            ),
        )
        self.session(
            [first, "The selected case passed."],
            [("You > ", "Check a basic boundary."), ("Reply > ", "yes")],
            label="first",
        )
        self.root = self.work / "second-project"
        shutil.copytree(FIXTURE, self.root)
        self.lib = self.root / "src/lib.rs"
        module = self.root / "src/interval.rs"
        self.lib.rename(module)
        self.lib.write_text("mod interval;\npub use interval::merge_ranges;\n")
        test = self.root / "tests/boundaries.rs"
        (self.root / "tests/acceptance.rs").rename(test)
        test.write_text(
            test.read_text().replace("contained_then_overlapping", "nested_edges")
        )
        notes = self.root / "design-notes.md"
        read = lambda p: ("file_read", {"path": str(p)})

        def edit(path, old, new):
            return ("file_edit", {"path": str(path), "old_text": old, "new_text": new})

        def revise():
            notes.write_text("Keep the larger right endpoint using max.\n")
            return "Use the version I just edited to implement and test the fix."

        readme = self.root / "README.md"
        readme.write_text("# Intervals\n")

        def from_operator_file(request):
            history = [
                str(m["content"]) for m in request["messages"] if m["role"] == "tool"
            ]
            self.assertTrue(any("using max" in text for text in history))
            return edit(module, "last.1 = end;", "last.1 = last.1.max(end);")

        replies = [
            (
                "file_write",
                {
                    "path": str(notes),
                    "content": "Use a conditional assignment to extend the endpoint.\n",
                },
            ),
            "Saved.",
            read(notes),
            read(module),
            from_operator_file,
            read(test),
            (
                "command",
                {
                    "command": "cargo test --locked --offline --test boundaries",
                    "cwd": str(self.root),
                    "expected_test": "nested_edges",
                },
            ),
            "Implemented and checked.",
            read(readme),
            edit(readme, "# Intervals", "# Interval union"),
            "Updated the existing README.",
        ]
        events, _ = self.session(
            replies,
            [
                ("You > ", "Save our decision in design-notes.md."),
                ("Reply > ", "yes"),
                ("You > ", revise),
                ("Reply > ", "yes"),
                ("Reply > ", "yes"),
                ("You > ", "Update the title of the existing README."),
                ("Reply > ", "yes"),
            ],
        )
        self.assertEqual(
            [e["path"] for e in events if e["event"] == "mutation"],
            ["design-notes.md", "src/interval.rs", "README.md"],
        )
        self.assertIn("last.1.max(end)", module.read_text())
        self.assertEqual([e["success"] for e in events if e["event"] == "test"], [True])
        self.assertFalse((self.root / "PLAN.md").exists())
        self.assertEqual(
            (self.work / "first/agent.yaml").read_bytes(),
            (self.work / "session/agent.yaml").read_bytes(),
        )

    def test_different_passing_case_cannot_replace_failed_test(self):
        other = (
            "command",
            dict(
                self.command[1],
                command="cargo test --locked --offline --test acceptance empty_and_single",
                expected_test="empty_and_single",
            ),
        )
        events, _ = self.session(
            [self.command, "Failed.", other, "I ran a different case."],
            [
                ("You > ", "Fix the failing regression."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "Try the other case first."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(
            [e["success"] for e in events if e["event"] == "test"], [False, True]
        )

    def test_argv_tests_with_same_name_in_different_targets(self):
        (self.root / "tests/other.rs").write_text(
            "#[test] fn contained_then_overlapping() {}"
        )

        def command(target):
            return (
                "command",
                {
                    "argv": [
                        "cargo",
                        "test",
                        "--locked",
                        "--offline",
                        "--test",
                        target,
                    ],
                    "cwd": str(self.root),
                    "expected_test": "contained_then_overlapping",
                },
            )

        events, _ = self.session(
            [
                command("acceptance"),
                "Failed.",
                command("other"),
                "Different test passed.",
            ],
            [
                ("You > ", "Test and repair the failing integration target."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "Investigate the other target."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(
            [e["success"] for e in events if e["event"] == "test"], [False, True]
        )
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_edit_invalidates_an_earlier_pass(self):
        original = self.lib.read_text()
        self.lib.write_text(
            original.replace("last.1 = end;", "last.1 = last.1.max(end);")
        )
        regress = (
            "file_edit",
            {
                "path": str(self.lib),
                "old_text": "last.1 = last.1.max(end);",
                "new_text": "last.1 = end;",
            },
        )
        replies = [self.command, self.read, regress, "The earlier check passed."]
        events, _ = self.session(
            replies,
            [
                (
                    "You > ",
                    "Check the current behavior and test any subsequent change.",
                ),
                ("Reply > ", "yes"),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual([e["success"] for e in events if e["event"] == "test"], [True])
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_judge_receives_only_current_test_evidence(self):
        self.judgments.extend([1.0, 0.0])
        passing = (
            "command",
            dict(
                self.command[1],
                command="cargo test --locked --offline --test acceptance empty_and_single",
                expected_test="empty_and_single",
            ),
        )
        events, requests = self.session(
            [passing, "Passed.", "Passed again."],
            [
                ("You > ", "Check one existing case."),
                ("Reply > ", "yes"),
                ("You > ", "Run that test again."),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        checks = [
            r
            for r in requests
            if "Evaluate the supplied data" in json.dumps(r["messages"][0])
        ]
        observations = [
            json.loads(json.loads(r["messages"][-1]["content"])["response"])[
                "current_task_receipts"
            ]
            for r in checks
        ]
        self.assertEqual(len(observations), 2)
        self.assertTrue(
            any(t.get("verified_on_current_files") for t in observations[0])
        )
        self.assertEqual(observations[1], [])
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_failure_policy(self):
        for action in ("ask_user", "continue"):
            with self.subTest(action=action):
                replies = [self.command, "The regression failed."]
                steps = [
                    ("You > ", "Check the regression and repair the failure."),
                    ("Reply > ", "yes"),
                ]
                if action == "ask_user":
                    steps.append(("Question: Completion is not proven", "stop"))
                else:
                    replies.extend(
                        [self.read, self.edit, self.command, "The fix passed."]
                    )
                    steps.extend([("Reply > ", "yes"), ("Reply > ", "yes")])
                events, _ = self.session(replies, steps, action, action)
                self.assertEqual(
                    [e["success"] for e in events if e["event"] == "test"],
                    [False] if action == "ask_user" else [False, True],
                )
                self.assertEqual(
                    len([e for e in events if e["event"] == "mutation"]),
                    int(action == "continue"),
                )
        base = (self.work / "ask_user/agent.yaml").read_text()
        changed = (self.work / "continue/agent.yaml").read_text()
        self.assertEqual(base.replace("action: ask_user", "action: continue"), changed)


if __name__ == "__main__":
    unittest.main()
