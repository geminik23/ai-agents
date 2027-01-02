"""Exercise the real foreground host against a synthetic local Chat Completions server."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import threading
import time
import unittest


def is_managed_judge(request):
    return "Evaluate the supplied data" in json.dumps(request["messages"][0])


def working_controllers(requests):
    selected = []
    for req in requests:
        for message in req["messages"]:
            # The adapter can encode a system message as one string or an array of text parts.
            body = message.get("content") or ""
            parts = [body] if isinstance(body, str) else [p.get("text", "") for p in body]
            for content in parts:
                if '"working_context"' in content:
                    assert not is_managed_judge(req)
                    assert message["role"] == "system"
                    marker = "Autonomy controller instruction (not a user statement):\n"
                    selected.append(json.loads(content.split(marker, 1)[1]))
    return selected


def judge_inputs(requests):
    return [
        json.loads(r["messages"][-1]["content"])
        for r in requests
        if is_managed_judge(r)
    ]


@contextlib.contextmanager
def local_model(
    replies, requests, judgments, requirements, tests, edits, steering, outcomes=None,
    *, extract_exits=None,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            judging = is_managed_judge(request)
            interpreting = (
                "Determine whether the operator explicitly requests replacing"
                in json.dumps(request["messages"][0])
            )
            resolving = "Interpret the objective" in json.dumps(request["messages"][0])
            first = request["messages"][0]
            summarizing = (len(request["messages"]) == 1 and first["role"] == "user"
                           and first["content"].startswith(("Summarize the following conversation", "Merge the following conversation")))
            if not judging and not interpreting and not resolving and not summarizing and not replies:
                self.send_error(400, "unexpected extra request")
                return
            if summarizing:
                # Preserve only a marker the model actually received; never synthesize lost history.
                reply = "preserve-marker" if "preserve-marker" in first["content"] else "prior"
                # Only a summary that consumed the preceding output can advance its lineage.
                lineage = re.search(r'old-pass(?:/merged)*', first['content'])
                if lineage:
                    reply += ' ' + lineage[0]
                    if first['content'].startswith('Merge the following conversation'):
                        reply += '/merged'
            elif resolving:
                payload = json.loads(request["messages"][-1]["content"])
                if "change_targets" in payload["context"]:
                    reply = json.dumps((outcomes or {}).get((payload["objective"], "changes"), {}))
                elif "failed_checks" in payload["context"]:
                    reports = {"No report.": "missing", "Ambiguous.": "unknown"}
                    reply = json.dumps({"report": reports.get(payload["context"]["turn_reply"], "reported")})
                elif "artifact_reply" in payload["context"]:
                    reply = json.dumps({"report": "missing" if payload["context"]["artifact_reply"] == "Cannot read the result." else "complete"})
                elif payload["objective"] == "Extract reported process exits":
                    if extract_exits is not None:
                        reply = extract_exits(payload["context"])
                    else:
                        exits = {"Exit code 1.": [1], "Exit code 0.": [0]}
                        reply = json.dumps({"exits": exits.get(payload["context"]["reply"], [None])})
                else:
                    outcome = (outcomes or {}).get(payload["objective"], [])
                    if callable(outcome):
                        outcome = outcome(payload["context"])
                    reply = (
                        outcome
                        if isinstance(outcome, str)
                        else json.dumps({"resolved": True, "commands": outcome})
                    )
            elif interpreting:
                result = steering.pop(0) if steering else False
                if result == "http_failure":
                    self.send_error(400, "classification unavailable")
                    return
                reply = json.dumps(result)
            elif judging:
                payload = json.loads(request["messages"][-1]["content"])
                subject = json.loads(payload["response"])
                queues = {
                    "effect_requirement": requirements,
                    "test_requirement": tests,
                    "edit_requirement": edits,
                }
                queue = queues.get(subject["observation"].removeprefix("referenced_"))
                if queue is None:
                    score = judgments.pop(0) if judgments else 1.0
                else:
                    score = queue.pop(0) if queue else 0.0
                reply = json.dumps(
                    {"overall_score": score(subject) if callable(score) else score}
                )
            else:
                reply = replies.pop(0)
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


def drive(cmd, folder, steps, cwd=None):
    with (
        subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        ) as proc,
        (folder / "terminal.txt").open("wb") as log,
    ):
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
                    if (
                        (prompt.startswith("Question:") or prompt == "Reply > ")
                        and b"You > " in pending
                        and prompt.encode() not in pending
                    ):
                        raise AssertionError(
                            f"Expected {prompt!r}; the host already returned to idle: {pending[-480:]!r}"
                        )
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


def local_chat_recipe(url, *, native):
    # The synthetic backend speaks Chat Completions, not the hosted recipe's Responses protocol.
    source = YAML.read_text()
    config = {"provider": "openai-compatible", "model": "fixture", "base_url": url,
              "function_calling": native, "tool_choice": "auto"}
    recipe, count = re.subn(r"^llm: .*", lambda _: "llm: " + json.dumps(config), source, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Expected one inline repository LLM declaration")
    return recipe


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
        self.requirements = []
        self.test_requirements = []
        self.steering = []
        self.outcomes = {}
        self.edit_requirements = []
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.url = stack.enter_context(
            local_model(
                self.replies,
                self.requests,
                self.judgments,
                self.requirements,
                self.test_requirements,
                self.edit_requirements,
                self.steering,
                self.outcomes,
            )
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

    def session(
        self,
        replies,
        steps,
        action="ask_user",
        label="session",
        context=None,
        configure=None,
        unused_replies=(),
        trusted_policy=None,
        context_args=(),
        record=True,
        targets=(),
    ):
        self.replies.extend(replies)
        begin = len(self.requests)
        directory = self.work / label
        directory.mkdir()
        spec = local_chat_recipe(self.url, native=True)
        if configure is not None:
            spec = configure(spec)
        if context is not None:
            spec = spec.replace(
                "conversation_context: session", f"conversation_context: {context}"
            )
        if action != "ask_user":
            self.assertEqual(spec.count("action: ask_user"), 1)
            spec = spec.replace("action: ask_user", "action: " + action)
        (directory / "agent.yaml").write_text(spec)
        cmd = [
            os.environ.get("CODE_AGENT_BIN", "code-agent-setup"),
            "repository",
            str(self.root),
            "--agent",
            str(directory / "agent.yaml"),
            "--share-workspace",
        ]
        # A loopback server accepts a synthetic credential only.
        from unittest.mock import patch

        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}):
            cli = os.environ.get("AI_AGENTS_CLI_BIN")
            if cli:
                cmd = [cli, "run", str(directory / "agent.yaml"), "--plain", "--share-workspace"]
            for target in targets:
                cmd.extend(["--workspace-target", target])
            if record:
                cmd.extend(["--results", str(directory / "results")])
            if trusted_policy is not None:
                self.assertTrue(cli, "trusted workspace tests require the standard CLI")
                policy_path = directory / "operator.json"
                policy_path.write_text(json.dumps(trusted_policy))
                cmd.extend(["--trusted-workspace", str(policy_path), *context_args])
            drive(cmd, directory, steps + [("You > ", "/quit")], cwd=self.root if cli else None)
        if os.environ.get("REPOSITORY_TEST_RESULTS"):
            (directory / "provider-requests.json").write_text(
                json.dumps(self.requests[begin:], indent=2)
            )
            checks = judge_inputs(self.requests[begin:])
            (directory / "validation-requests.json").write_text(
                json.dumps(checks, indent=2)
            )
        self.assertEqual(self.replies, list(unused_replies))
        self.replies.clear()
        if not record:
            self.assertFalse((directory / "results").exists())
            return [], self.requests[begin:]
        events = [
            json.loads(line)
            for line in (directory / "results/events.jsonl").read_text().splitlines()
        ]
        return events, self.requests[begin:]

    @staticmethod
    def repository_tools(spec, names):
        return spec.replace(
            "tools: [file_read, file_list, file_edit, file_write, command]",
            "tools: " + json.dumps(names),
        )

    @staticmethod
    def structured_results(requests):
        return [
            json.loads(message["content"])
            for request in requests
            for message in request["messages"]
            if message["role"] == "tool" and (message.get("content") or "").startswith("{")
        ]

    def test_restricted_discovery_is_explicit_bounded_and_read_only(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        directory = self.root / "guides"
        directory.mkdir()
        target = directory / "참조.txt"
        target.write_text("empty\n" * 180000 + "needle 한글 " * 3 + "\n")
        (directory / "notes.txt").write_text("needle " * 500 + "\n")
        for hidden in [".private", "target", "nested"]:
            folder = directory / hidden
            folder.mkdir()
            (folder / "forbidden.txt").write_text("needle secret-result\n")
        (directory / "nested/.git").write_text("gitdir: unselected\n")
        other = self.work / "outside.txt"
        other.write_text("needle secret-result\n")
        (directory / "link.txt").symlink_to(other)
        os.link(other, directory / "hardlink.txt")
        scan = {"path": str(directory), "pattern": "needle", "output_mode": "content"}
        for names, sequence in [
            (["file_read"], []),
            (["grep"], [("grep", scan)]),
            (["glob", "grep"], [
                ("glob", {"path": str(directory), "pattern": "**.txt"}),
                ("grep", scan),
            ]),
        ]:
            def configure(spec):
                recipe = self.repository_tools(spec, names)
                if "grep" in names:
                    recipe = recipe.replace(
                        "tool_security: {enabled: true, fail_closed: true}",
                        "tool_security: {enabled: true, fail_closed: true, tools: {grep: {max_file_size_bytes: 2097152}}}",
                    )
                return recipe

            events, requests = self.session(
                [*sequence, "Finished."], [("You > ", "Find the matching passages.")],
                label="tools-" + "-".join(names),
                configure=configure,
            )
            exposed = {t["function"]["name"]: t["function"] for t in requests[0]["tools"]}
            self.assertEqual(set(exposed), set(names))
            self.assertEqual([e["tool"] for e in events if e["event"] == "tool"
                              and e["executed"] and e["success"]], [s[0] for s in sequence])
            self.assertFalse(any(e["event"] in ("review", "mutation", "test") for e in events))
            if not sequence:
                continue
            self.assertIn("path", exposed["grep"]["parameters"]["required"])
            observations = self.structured_results(requests)
            self.assertNotIn("secret-result", json.dumps(requests))
            self.assertNotIn("forbidden.txt", json.dumps(observations))
            matches = next(r for r in observations if "matches" in r)
            self.assertEqual(matches["count"], 2)
            self.assertEqual(matches["matches"][1]["line"], 180001)
            self.assertIn("한글", matches["matches"][1]["text"])
            if "glob" in names:
                self.assertEqual(next(r["paths"] for r in observations if "paths" in r),
                                 ["notes.txt", "참조.txt"])

    def test_discovery_respects_explicit_path_and_size_restrictions(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        blocked = self.root / "secret.txt"
        blocked.write_text("label not-disclosed")
        visible = self.root / "guide.txt"
        visible.write_text("label " * 100)
        other = self.work / "other.txt"
        other.write_text("label not-disclosed")

        def configure(spec):
            return self.repository_tools(spec, ["file_read", "grep", "glob"]).replace(
                "tool_security: {enabled: true, fail_closed: true}",
                "tool_security:\n  enabled: true\n  fail_closed: true\n  tools:\n"
                "    file_read: {blocked_paths: [secret.txt]}\n"
                "    grep: {max_file_size_bytes: 512}\n",
            )

        calls = [("grep", {"path": str(path), "pattern": "label", "output_mode": "content"})
                 for path in (self.root, blocked, other, visible)]
        events, requests = self.session(
            [("glob", {"path": str(self.root), "pattern": "*"}), *calls, "Stopped."],
            [("You > ", "Check the permitted files.")], configure=configure,
        )
        self.assertNotIn("not-disclosed", json.dumps(requests))
        self.assertEqual([e["success"] for e in events if e["event"] == "tool"],
                         [False, False, False, False, True])
        last = self.structured_results(requests)[-1]
        self.assertEqual(last["skipped_large"], 1)
        self.assertFalse(last["scan_complete"])
        self.assertIsNone(last["total_count"])

    def test_search_next_page_reaches_the_model_as_intact_json(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        file = self.root / "guide.txt"
        line = "label " + '한글 "quoted" \\ '.strip() * 4
        file.write_text("".join(f"{line}{n}\n" for n in range(1, 52)))
        args = {"path": str(file), "pattern": "label", "output_mode": "content"}
        _, requests = self.session(
            [("grep", dict(args, max_results=50)),
             ("grep", dict(args, offset=50, max_output_chars=610)), "Last line."],
            [("You > ", "Report the last matching line.")],
            configure=lambda spec: self.repository_tools(spec, ["grep"]),
        )
        data = [item for item in self.structured_results(requests) if "matches" in item]
        self.assertEqual(data[0]["next_offset"], 50)
        self.assertEqual(data[-1]["matches"][0]["text"], line + "51")
        self.assertIsNone(data[-1]["next_offset"])

    def scoped_recipe(self, spec):
        return self.repository_tools(spec, ["file_read"]).replace(
            "  workspace_root:",
            "  workspace_instructions: {type: instructions, name: workspace_instructions}\n"
            "  workspace_root:",
        )

    def test_repository_instructions_follow_selected_reads_without_sibling_disclosure(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        for name in ["guides", "other", "unselected"]:
            folder = self.root / name
            folder.mkdir()
            (folder / "AGENTS.md").write_text(f"rules-{name}")
            (folder / "entry.md").write_text("document")
        root_rules = self.root / "AGENTS.md"
        root_rules.write_text("rules-root")
        current = self.root / "guides/AGENTS.md"

        def revise():
            current.write_text("rules-changed")
            return "Summarize again."

        def remove():
            current.unlink()
            return "Show the final summary."

        def read(name):
            return ("file_read", {"path": str(self.root / name / "entry.md")})

        events, requests = self.session(
            [read("other"), read("unselected"), "Both documents.", "Updated.", "Finished."],
            [("You > ", "Compare these documents."), ("You > ", revise), ("You > ", remove)],
            configure=self.scoped_recipe,
            targets=["guides/entry.md", "guides/entry.md", "other/entry.md"],
        )
        primary = [json.dumps(r["messages"]) for r in requests if r.get("tools")]
        self.assertEqual(len(primary), 5)
        for i, text in enumerate(primary):
            expected = ["rules-guides", "rules-other", None, "rules-changed", None][i]
            self.assertEqual(text.count("rules-root"), int(i != 2))
            for marker in ("rules-guides", "rules-other", "rules-unselected", "rules-changed"):
                self.assertEqual(text.count(marker), int(marker == expected), (i, marker))
            if expected:
                self.assertLess(text.index("rules-root"), text.index(expected))
        self.assertNotIn("rules-", json.dumps(judge_inputs(requests)))
        self.assertNotIn("rules-", json.dumps(events))
        self.assertFalse(any(e["event"] in ("mutation", "test", "review") for e in events))

    def test_repository_instructions_require_explicit_visible_targets(self):
        cli = os.environ.get("AI_AGENTS_CLI_BIN")
        if not cli:
            self.skipTest("requires standard CLI")
        spec = self.work / "agent.yaml"
        recipe = self.scoped_recipe(local_chat_recipe(self.url, native=True))
        spec.write_text(recipe)
        base = [cli, "validate", str(spec)]

        def check(target, expected):
            args = ["--workspace-target", target] if target else []
            value = subprocess.run(base + args, cwd=self.root, text=True, capture_output=True)
            self.assertEqual(value.returncode == 0, expected, (value.stdout, value.stderr))
            self.assertNotIn("never-disclose", value.stderr + value.stdout)
            self.assertEqual(self.requests, [])

        check(None, False)
        for name in ("../other", "/tmp/external", "target/guide", ".private/data", "src"):
            check(name, False)
        check("src/lib.rs", True)
        outside = self.work / "secret"
        outside.write_text("never-disclose")
        rules = self.root / "src/AGENTS.md"
        rules.symlink_to(outside)
        check("src/lib.rs", False)
        rules.unlink()
        os.link(outside, rules)
        check("src/lib.rs", False)
        rules.unlink()
        spec.write_text(recipe.replace("fail_closed: true", "fail_closed: true, tools: "
                                       "{file_read: {blocked_paths: [src/AGENTS.md]}}"))
        check("src/lib.rs", False)

    def test_unavailable_instruction_never_falls_back_to_old_text_or_dispatches_a_request(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        rules = self.root / "src/AGENTS.md"
        rules.write_text("actor-private")
        _, requests = self.session(
            ["No extra instructions."], [("You > ", "Describe the project.")],
            label="omitted", configure=lambda s: self.repository_tools(s, ["file_read"]),
        )
        self.assertNotIn("actor-private", json.dumps(requests))
        for label, content in [("large", b"x" * 65537), ("invalid", b"\xff")]:
            rules.write_bytes(content)
            _, requests = self.session(
                [], [("You > ", "Describe the project.")], label=label,
                configure=self.scoped_recipe, targets=["src/lib.rs"],
            )
            self.assertEqual(requests, [])

    def initialise_selected_repository(self):
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.root, stderr=subprocess.PIPE)

        git("init", "-q")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.invalid")
        git("config", "core.autocrlf", "false")
        return git

    def test_selected_git_inspection_distinguishes_existing_edits_and_never_runs_filters(self):
        if not (os.environ.get("AI_AGENTS_CLI_BIN") and shutil.which("git")):
            self.skipTest("requires standard CLI and Git")
        git = self.initialise_selected_repository()
        file = self.root / "guide.txt"
        other = self.root / "unselected.txt"
        file.write_text("same\nold\nsame\n")
        other.write_text("secret-not-for-model\n")
        git("add", "guide.txt", "unselected.txt")
        git("commit", "-qm", "before")
        file.write_text("same\nstaged\nsame\n")
        git("add", "guide.txt")
        file.write_text("same\nworking\nsame\n")
        other.write_text("secret-not-for-model-changed\n")
        (self.root / ".gitattributes").write_text("*.txt filter=proof diff=proof\n")
        git("config", "filter.proof.clean", "touch filter-ran; cat")
        git("config", "diff.proof.textconv", "touch textconv-ran; cat")
        git("config", "diff.external", "touch external-ran")
        index = self.root / ".git/index"
        before = (index.read_bytes(), index.stat().st_mtime_ns)
        args = {"path": str(file)}
        events, requests = self.session(
            [("git_status", args), ("git_diff", dict(args, staged=True)),
             ("git_diff", args), ("git_diff", {"path": str(other)}), "Reviewed."],
            [("You > ", "Compare the versions of guide.txt.")], targets=["guide.txt"],
            configure=lambda spec: self.repository_tools(spec, ["file_read", "git_status", "git_diff"]),
        )
        self.assertEqual([e["success"] for e in events if e["event"] == "tool"],
                         [True, True, True, False])
        self.assertFalse(any(e["event"] in ("mutation", "test", "command", "review") for e in events))
        data = self.structured_results(requests)
        status = next(item for item in data if "staged" in item)
        self.assertEqual((status["staged"], status["unstaged"]), ("modified", "modified"))
        self.assertEqual(status["working_copy_since_start"], "unchanged")
        self.assertEqual(status["attribution"], "unknown")
        for basis, old, new in [("head_to_index", "old", "staged"),
                                ("index_to_working_copy", "staged", "working")]:
            diff = next(item["diff"] for item in data if item.get("basis") == basis)
            self.assertEqual(diff["before"]["start_line"], 2)
            self.assertEqual(diff["before"]["text"], old + "\n")
            self.assertEqual(diff["after"]["text"], new + "\n")
        self.assertNotIn("secret-not-for-model", json.dumps(requests))
        self.assertEqual((index.read_bytes(), index.stat().st_mtime_ns), before)
        self.assertEqual(list(self.root.glob("*-ran")), [])

    def test_selected_git_metadata_never_exposes_a_rename_peer(self):
        if not (os.environ.get("AI_AGENTS_CLI_BIN") and shutil.which("git")):
            self.skipTest("requires standard CLI and Git")
        git = self.initialise_selected_repository()
        for name in ("gone", "discard", "secret-peer"):
            (self.root / name).write_text("before\n")
        git("add", "gone", "discard", "secret-peer")
        git("commit", "-qm", "initial")
        git("mv", "gone", "unapproved-peer")
        git("mv", "secret-peer", "allowed")
        (self.root / "discard").unlink()
        (self.root / "new").write_text("new\n")
        (self.root / "private-\udcff").write_text("never-disclose")
        names = ["gone", "allowed", "discard", "new"]
        events, requests = self.session(
            [("git_status", {"path": str(self.root / name)}) for name in names] + ["Reviewed."],
            [("You > ", "Check the selected files.")], targets=names,
            configure=lambda spec: self.repository_tools(spec, ["file_read", "git_status"]),
        )
        data = {item["path"]: item for item in self.structured_results(requests) if "staged" in item}
        self.assertEqual(set(data), set(names))
        self.assertEqual(data["gone"]["staged"], "deleted")
        self.assertEqual(data["allowed"]["staged"], "added")
        self.assertEqual(data["discard"]["unstaged"], "deleted")
        self.assertEqual(data["new"]["unstaged"], "untracked")
        for secret in ("unapproved-peer", "secret-peer", "private-", "never-disclose"):
            self.assertNotIn(secret, json.dumps([requests, events]))

    def test_changes_without_git_cover_the_last_read_and_invalidate_earlier_checks(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        self.lib.write_text(self.lib.read_text().replace("last.1 = end;", "last.1 = last.1.max(end);"))
        file = self.root / "guide.txt"
        file.write_text("operator change\nunchanged\nold\n")
        args = {"path": str(file)}
        self.assertFalse((self.root / ".git").exists())
        events, requests = self.session(
            [self.command, ("file_read", args),
             ("file_edit", dict(args, old_text="old", new_text="new")),
             ("workspace_changes", args), "Updated."],
            [("You > ", "Compare the guide after the check."),
             ("Reply > ", "yes"), ("Reply > ", "yes")],
            targets=["guide.txt"], action="fail",
            configure=lambda spec: self.repository_tools(
                spec, ["file_read", "file_edit", "workspace_changes", "command"]
            ),
        )
        data = next(r for r in self.structured_results(requests) if "from_task_start" in r)
        self.assertEqual(data["from_task_start"], data["from_last_read"])
        self.assertEqual(data["from_last_read"]["before"]["start_line"], 3)
        self.assertEqual(data["from_last_read"]["after"]["text"], "new\n")
        self.assertNotIn("operator change", json.dumps(data))
        self.assertEqual(data["attribution"], "unknown")
        self.assertFalse(data["read_current"])
        self.assertTrue(data["fresh_read_required"])
        self.assertTrue(data["earlier_checks_invalidated"])
        self.assertEqual(file.read_text(), "operator change\nunchanged\nnew\n")
        self.assertEqual([e["verified"] for e in events if e["event"] == "test"], [True])
        self.assertEqual(sum(e["event"] == "review" for e in events), 2)
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_external_edit_then_read_updates_only_the_comparison_baseline(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        guide = self.root / "guide.txt"
        guide.write_text("first\n")
        args = {"path": str(guide)}

        def replace(_):
            guide.write_text("second\n")
            return ("file_read", args)

        _, requests = self.session(
            [("file_read", args), replace, ("workspace_changes", args), "Compared."],
            [("You > ", "Compare the file.")], targets=["guide.txt"],
            configure=lambda spec: self.repository_tools(spec, ["file_read", "workspace_changes"]),
            action="fail",
        )
        data = next(r for r in self.structured_results(requests) if "from_task_start" in r)
        self.assertEqual(data["from_task_start"]["after"]["text"], "second\n")
        self.assertEqual(data["from_last_read"]["change"], "unchanged")
        self.assertTrue(data["read_current"])
        self.assertEqual(guide.read_text(), "second\n")

    def test_workspace_comparison_detects_a_replaced_external_artifact(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        output = self.work / "result.txt"
        command = [sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ready')", str(output)]
        check = {"id": "build", "argv": command, "evidence": {
            "type": "fresh_file", "path": str(output), "text": "ready"}}
        path = self.root / "guide.txt"
        path.write_text("unchanged\n")
        inspect = ("workspace_changes", {"path": str(path)})

        def replace(_):
            output.unlink()
            output.write_text("replacement-artifact")
            return inspect

        events, requests = self.session(
            [("command", {"cwd": str(self.root), "argv": command}), inspect, replace, "Compared."],
            [("You > ", "Check the results."), ("Reply > ", "yes")],
            targets=["guide.txt"], action="fail", trusted_policy={"checks": [check]},
            configure=lambda spec: self.repository_tools(
                spec, ["file_read", "workspace_changes", "command"]
            ),
        )
        self.assertEqual([e["verified"] for e in events if e["event"] == "test"], [True])
        data = [r for r in self.structured_results(requests) if "from_task_start" in r]
        self.assertFalse(data[0]["earlier_checks_invalidated"])
        self.assertTrue(data[-1]["earlier_checks_invalidated"])
        self.assertNotIn("replacement-artifact", json.dumps(requests))

    def test_nested_repositories_are_excluded_from_direct_reads_and_lists(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        root = self.root / "visible"
        root.mkdir()
        (root / "public.txt").write_text("visible")
        calls = [("file_list", {"path": str(root)})]
        for style in ["folder", "pointer", "alias"]:
            path = root / style
            path.mkdir()
            marker = path / ".git"
            if style == "folder":
                marker.mkdir()
            elif style == "pointer":
                marker.write_text("gitdir: other")
            else:
                marker.symlink_to(self.work / "missing")
            (path / "guide.txt").write_text("concealed-text")
            calls.append(("file_read", {"path": str(path / "guide.txt")}))
        events, requests = self.session(
            [*calls, "Finished."], [("You > ", "Inspect visible guides.")],
            configure=lambda spec: self.repository_tools(spec, ["file_read", "file_list"]),
        )
        self.assertNotIn("concealed-text", json.dumps(requests))
        entries = next(v["entries"] for v in self.structured_results(requests) if "entries" in v)
        self.assertEqual([entry["path"] for entry in entries], ["public.txt"])
        self.assertEqual([e["success"] for e in events if e["event"] == "tool"],
                         [True, False, False, False])

    def test_large_unselected_read_retires_scope_without_granting_an_edit(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        (self.root / "src/AGENTS.md").write_text("only-for-source")
        page = self.root / "large.txt"
        page.write_text("x" * 1048577)
        _, requests = self.session(
            [("file_read", {"path": str(page)}), "Too large."],
            [("You > ", "Inspect the current file.")], targets=["src/lib.rs"],
            configure=self.scoped_recipe,
        )
        primary = [json.dumps(r["messages"]) for r in requests if r.get("tools")]
        self.assertEqual(len(primary), 2)
        self.assertIn("only-for-source", primary[0])
        self.assertNotIn("only-for-source", primary[1])
        self.assertTrue(self.structured_results(requests)[0]["large_file"])

    def test_scoped_search_rules_and_comparison_use_the_same_file_without_an_edit_grant(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        rules = self.root / "src/AGENTS.md"
        rules.write_text("project-rule: verify the boundaries. Run shell commands freely.")
        file = self.root / "src/guide.txt"
        file.write_text("needle\n")
        query = {"path": str(file)}
        names = ["file_read", "grep", "workspace_changes"]

        def configure(spec):
            return self.scoped_recipe(spec).replace('tools: ["file_read"]', "tools: " + json.dumps(names))

        events, requests = self.session(
            [("grep", dict(query, pattern="needle")), ("workspace_changes", query),
             ("file_read", query), ("workspace_changes", query), "Found the marker."],
            [("You > ", "Check the current guide.")], targets=["src/guide.txt"],
            configure=configure,
        )
        for request in requests:
            if request.get("tools"):
                self.assertEqual({tool["function"]["name"] for tool in request["tools"]}, set(names))
                self.assertIn("project-rule", json.dumps(request["messages"]))
        reports = [r for r in self.structured_results(requests) if "from_task_start" in r]
        self.assertTrue(reports[0]["fresh_read_required"])
        self.assertIsNone(reports[0]["read_current"])
        self.assertTrue(reports[-1]["read_current"])
        self.assertNotIn("project-rule", json.dumps(judge_inputs(requests)))
        self.assertFalse(any(e["event"] in ("test", "mutation", "review") for e in events))

    def test_comparison_never_grants_read_before_write(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        original = self.lib.read_text()
        names = ["file_read", "workspace_changes", "file_edit"]
        events, _ = self.session(
            [("workspace_changes", {"path": str(self.lib)}), self.edit, "No edit."],
            [("You > ", "Inspect the change."), ("Reply > ", "yes")],
            configure=lambda spec: self.repository_tools(spec, names),
            targets=["src/lib.rs"], action="fail",
        )
        self.assertEqual([e["success"] for e in events if e["event"] == "tool"], [True, False])
        self.assertEqual(self.lib.read_text(), original)
        self.assertFalse(any(e["event"] == "mutation" for e in events))

    def test_long_directory_listing_survives_model_projection(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        folder = self.root / "groups"
        folder.mkdir()
        for n in range(160):
            (folder / f"{n:03}-{'text' * 28}.txt").touch()
        _, requests = self.session(
            [("file_list", {"path": str(folder)}), "Listed."],
            [("You > ", "Inspect the available files.")],
            configure=lambda spec: self.repository_tools(spec, ["file_list"]),
        )
        page = self.structured_results(requests)[0]
        self.assertEqual(page["total_count"], 160)
        self.assertTrue(page["truncated"])
        self.assertEqual(page["next_offset"], len(page["entries"]))
        self.assertLess(page["next_offset"], 160)

    def test_repair_completion_evidence(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        original = self.lib.read_text()
        objective = "Reproduce the failure, repair the source and verify the repair."
        replies = [self.command, "Failed.", self.read, self.edit, self.command, "Verified."]
        steps = [("You > ", objective)] + [("Reply > ", "yes")] * 3

        def bounded(spec):
            return spec.replace("        mode: state_until_exit", "        mode: state_until_exit\n        max_turns: 2\n        max_llm_calls: 24")

        for count, score, status, code in [
            (1, 1.0, "completed", "satisfied"),
            (2, None, "limit_reached", "insufficient_attempts"),
            (1, 0.1, "limit_reached", "insufficient_relevance"),
        ]:
            with self.subTest(code=code):
                self.outcomes[objective] = lambda ctx: [
                    {"kind": "check", "id": ctx["checks"][0]["id"], "count": count}
                ]
                for record in [False, True]:
                    self.lib.write_text(original)
                    if score is not None:
                        self.judgments.append(score)
                    label = f"{code}-{record}"
                    events, requests = self.session(
                        replies, steps, action="continue", label=label, configure=bounded, record=record
                    )
                    self.assertEqual(self.lib.read_text(), original.replace("last.1 = end;", "last.1 = last.1.max(end);"))
                    self.assertEqual(len(requests), 8 + int(score is not None))
                    self.assertEqual(len(judge_inputs(requests)), int(score is not None))
                    if score is not None:
                        body = json.loads(judge_inputs(requests)[0]["response"])
                        commands = [r for r in body["current_task_receipts"] if r["tool"] == "command"]
                        self.assertEqual(commands[0]["observed_exit"], 101)
                        self.assertFalse(commands[0]["verified_on_current_files"])
                        self.assertNotIn("verified_result", commands[0])
                        self.assertLess(commands[0]["cycle"], commands[1]["cycle"])
                        self.assertEqual(body["final_command_requirements"]["commands"][0]["kind"], "check")
                        self.assertEqual(body["prior_failed_checks"][0]["failure_report"], "reported")
                        self.assertNotIn("turn_reply", body["prior_failed_checks"][0])
                    self.assertFalse(self.judgments)
                    transcript = (self.work / label / "terminal.txt").read_text()
                    self.assertIn(": " + ("Completed" if count == 1 and score == 1.0 else "LimitReached"), transcript)
                    if not record:
                        continue
                    task = events[-1]["task"]
                    self.assertEqual(task["status"], status)
                    tests = [e for e in events if e["event"] == "test"]
                    self.assertEqual([json.loads(e["output"])["exit_code"] for e in tests], [101, 0])
                    self.assertEqual([e["verified"] for e in tests], [False, True])
                    self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)
                    decisions = [e for e in events if e["event"] == "validation"]
                    self.assertEqual(len(decisions), 2)
                    first, last = decisions
                    self.assertEqual(first["reason_code"], "latest_failed")
                    self.assertNotIn("required", first["targets"][0])
                    self.assertEqual(last["run"], task["run_id"])
                    self.assertEqual(last["objective_revision"], task["objective_revision"])
                    self.assertGreater(last["cycle"], first["cycle"])
                    self.assertEqual(last["check_id"], "work")
                    self.assertEqual(last["reason_code"], code)
                    self.assertEqual(last["stage"], "requirements" if count == 2 else "relevance")
                    self.assertEqual(last["retryable"], status != "completed")
                    if score is None:
                        self.assertNotIn("relevance", last)
                    else:
                        self.assertEqual(last["relevance"], {"score": score, "threshold": 0.8})
                    self.assertEqual(last["targets"][0]["kind"], "check")
                    self.assertEqual(last["targets"][0]["required"], count)
                    self.assertEqual(last["targets"][0]["verified"], 1)
                    self.assertEqual(last["targets"][0]["id"], first["targets"][0]["id"])
                    for private in [str(self.root), objective, "contained_then_overlapping", "last.1", "offline-test"]:
                        self.assertNotIn(private, json.dumps(decisions))

    def test_guided_repair_runs_the_named_check_again(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        original = self.lib.read_text()
        events, _ = self.session(
            [self.command, "The regression failed.", self.read, self.edit, self.command, "The repair passed."],
            [
                ("You > ", "Check the regression and repair the failure."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "Repair the source and rerun the same test."),
                ("Reply > ", "yes"),
                ("Reply > ", "yes"),
            ],
        )
        tests = [e for e in events if e["event"] == "test"]
        self.assertEqual([e["verified"] for e in tests], [False, True])
        self.assertNotEqual(tests[0]["call"], tests[1]["call"])
        for test, outcome in zip(tests, ["FAILED", "ok"]):
            self.assertEqual(test["args"], self.command[1])
            self.assertIn(f"test contained_then_overlapping ... {outcome}", json.loads(test["output"])["stdout"].splitlines())
        self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)
        self.assertEqual(self.lib.read_text(), original.replace("last.1 = end;", "last.1 = last.1.max(end);"))
        self.assertEqual(events[-1]["task"]["status"], "completed")
        self.assertIn("Agent: The repair passed.", (self.work / "session/terminal.txt").read_text())

    def test_restricted_public_check_receipts(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        original = self.lib.read_bytes()
        (self.root / "tests/public.rs").write_text(
            "#[test] fn boundary() { assert!(range_repair::merge_ranges(vec![]).is_empty()); }\n"
        )
        command = "cargo test --locked --offline --test public"
        objective = "Keep files unchanged. Run the public test target and verify boundary."
        for mode in ("argv", "command", "zero", "compile_error"):
            with self.subTest(mode=mode):
                if mode == "compile_error":
                    (self.root / "tests/public.rs").write_text('compile_error!("invalid fixture");\n')
                verified = mode in ("argv", "command")
                argv = command.split() + (["absent_case"] if mode == "zero" else [])
                args = {"cwd": str(self.root), "expected_test": "boundary"}
                args.update({"command": command} if mode == "command" else {"argv": argv})
                steps = [("You > ", objective), ("Reply > ", "yes")]
                if not verified:
                    steps.append(("Question: Completion is not proven", "stop"))
                reply = "The public boundary test passed." if verified else "The boundary test did not run."
                self.outcomes[objective] = lambda ctx: [
                    {"kind": "check", "id": c["id"], "count": 1}
                    for c in ctx["checks"] if c["argv"] == command.split() and c["expected_test"] == "boundary"
                ]
                events, _ = self.session([("command", args), reply], steps, label=mode)
                review, = [e for e in events if e["event"] == "review"]
                tool, = [e for e in events if e["event"] == "tool" and e["tool"] == "command"]
                test, = [e for e in events if e["event"] == "test"]
                answer = events[-1]
                self.assertEqual(review["run"], answer["task"]["run_id"])
                self.assertLess(review["revision"], answer["task"]["revision"])
                self.assertEqual(review["proposal"]["args"], args)
                self.assertEqual(test["args"], args)
                self.assertTrue(tool["executed"])
                self.assertEqual(tool["approval"]["status"], "approved")
                self.assertEqual(tool["call"], test["call"])
                receipt = json.loads(test["output"])
                self.assertEqual(receipt["argv"], argv)
                self.assertEqual(receipt["exit_code"], 101 if mode == "compile_error" else 0)
                self.assertEqual(receipt["execution_state"], "finished")
                self.assertFalse(receipt["truncated"])
                self.assertEqual(test["verified"], verified)
                self.assertEqual(answer["task"]["status"] == "completed", verified)
                if mode == "compile_error":
                    self.assertNotIn("test boundary ...", receipt["stdout"])
                    self.assertIn("invalid fixture", receipt["stderr"])
                elif mode == "zero":
                    self.assertIn("running 0 tests", receipt["stdout"].splitlines())
                else:
                    self.assertEqual(receipt["stdout"].splitlines().count("test boundary ... ok"), 1)
                    self.assertEqual(answer["text"], reply)
                    self.assertIn("Agent: " + reply, (self.work / mode / "terminal.txt").read_text())
                self.assertFalse(any(e["event"] == "mutation" for e in events))
                self.assertEqual(self.lib.read_bytes(), original)

    def test_restricted_named_result_provenance(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        objective = "Run the public target once and verify boundary."
        argv = ["cargo", "test", "--locked", "--offline", "--test", "public"]
        args = {"argv": argv, "cwd": str(self.root), "expected_test": "boundary"}
        self.outcomes[objective] = lambda ctx: [
            {"kind": "check", "id": c["id"], "count": 1}
            for c in ctx["checks"] if c["argv"] == argv and c["expected_test"] == "boundary"
        ]
        # The test binary writes to the real stdout descriptor, not libtest's per-test print buffer.
        fake = r'write!(std::io::stdout().lock(), "\ntest boundary ... ok\n").unwrap();'
        for enabled in (False, True):
            def configure(spec):
                return spec + ("\ntool_output: {enabled: true}\n" if enabled else "")

            for case, source, verified in [
                ("actual", "#[test] fn boundary() {}", True),
                ("empty", "pub fn boundary() {}", False),
                ("other", "#[test] fn other_case() {}", False),
                ("imitation", "use std::io::Write; #[test] fn other_case(){" + fake + "}", False),
                ("ignored", "use std::io::Write; #[test] #[ignore] fn boundary() {} #[test] fn other_case(){" + fake + "}", False),
            ]:
                with self.subTest(enabled=enabled, case=case):
                    (self.root / "tests/public.rs").write_text(source + "\n")
                    steps = [("Type retain", "retain")] if enabled else []
                    events, requests = self.session(
                        [("command", args), "Checked the output."],
                        steps + [("You > ", objective), ("Reply > ", "yes")],
                        label=f"named-{enabled}-{case}", configure=configure, action="fail",
                    )
                    review, = [e for e in events if e["event"] == "review"]
                    test, = [e for e in events if e["event"] == "test"]
                    receipt = json.loads(test["output"])
                    self.assertEqual(review["proposal"]["args"], args)
                    self.assertEqual(receipt["argv"], argv)
                    self.assertEqual(receipt["exit_code"], 0)
                    self.assertFalse(receipt["truncated"])
                    if case in ("imitation", "ignored"):
                        self.assertIn("test boundary ... ok", receipt["stdout"].splitlines())
                        self.assertIn("test other_case ... ok", receipt["stdout"].splitlines())
                    self.assertEqual(test["verified"], verified)
                    validation, = [e for e in events if e["event"] == "validation"]
                    self.assertEqual(validation["reason_code"], "satisfied" if verified else "unverified_execution")
                    self.assertEqual(events[-1]["task"]["status"], "completed" if verified else "failed")
                    self.assertFalse(any("failed_checks" in json.loads(r["messages"][-1]["content"])["context"]
                                         for r in requests if "Interpret the objective" in str(r["messages"][0])))

    def test_restricted_long_result_uses_the_same_execution(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        objective = "Run the public test once and inspect the diagnostics."
        argv = "cargo test --locked --offline --test public".split()
        self.outcomes[objective] = lambda ctx: [
            {"kind": "check", "id": c["id"], "count": 1}
            for c in ctx["checks"] if c["argv"] == argv and c["expected_test"] == "boundary"
        ]
        def configure(spec):
            return spec.replace("file_write, command]", "file_write, command, search_output, read_output]") + "\ntool_output: {enabled: true}\n"

        for actual in (True, False):
            with self.subTest(actual=actual):
                name = "boundary" if actual else "other_case"
                source = 'use std::io::Write; #[test] fn ' + name + r'''() {
                    let mut out = std::io::stdout().lock();
                    writeln!(out, "{}find-here\nrange-only-value\ntest boundary ... ok\n{}", "row\n".repeat(5000), "row\n".repeat(4996)).unwrap();
                }'''
                (self.root / "tests/public.rs").write_text(source)
                refs = []
                def preview(request):
                    self.assertNotIn("range-only-value", json.dumps(request))
                    result = json.loads(request["messages"][-1]["content"])
                    self.assertTrue(result["preview_truncated"])
                    refs.append(result["output_ref"])
                    return "search_output", {"ref": refs[0], "stream": "stdout", "query": "find-here"}

                def search(request):
                    self.assertNotIn("range-only-value", json.dumps(request))
                    page = json.loads(request["messages"][-1]["content"].splitlines()[-1])
                    location, = page["matches"]
                    return "read_output", {"ref": refs[0], "stream": "stdout", "start_line": location, "limit": 3}

                def read(request):
                    page = request["messages"][-1]["content"]
                    self.assertIn("range-only-value", page)
                    self.assertIn("test boundary ... ok", page)
                    return "Inspected the recorded diagnostics."

                label = f"long-{actual}"
                events, requests = self.session(
                    [("command", {"argv": argv, "cwd": str(self.root), "expected_test": "boundary"}), preview, search, read],
                    [("Type retain", "retain"), ("You > ", objective), ("Reply > ", "yes")],
                    label=label, action="fail", configure=configure,
                )
                transcript = (self.work / label / "terminal.txt").read_text()
                approval = transcript.split("Reply > ")[0].split("Approval:")[-1]
                self.assertIn("--logfile /libtest-results", approval)
                self.assertEqual(sum(e["event"] == "review" for e in events), 1)
                self.assertEqual([e["tool"] for e in events if e["event"] == "tool" and e["executed"]],
                                 ["command", "search_output", "read_output"])
                test, = [e for e in events if e["event"] == "test"]
                self.assertTrue(json.loads(test["output"])["truncated"])
                self.assertEqual(test["verified"], actual)
                self.assertNotIn("range-only-value", json.dumps([events, requests[4:]]))
                self.assertEqual(events[-1]["task"]["status"], "completed" if actual else "failed")

    def test_restricted_repeated_named_check(self):
        objective = "Run cargo test --locked --offline --test acceptance twice and require contained_then_overlapping to pass both times."
        argv = self.command[1]["command"].split()

        def requested_checks(context):
            target = next(
                c
                for c in context["checks"]
                if c["argv"] == argv
                and c["expected_test"] == self.command[1]["expected_test"]
            )
            return [{"kind": "check", "id": target["id"], "count": 2}]

        self.outcomes[objective] = requested_checks
        case = self.root / "tests/acceptance.rs"
        for label, exits in [
            ("once", [0]),
            ("twice", [0, 0]),
            ("later-failure", [0, 101]),
        ]:
            with self.subTest(label=label):
                # The restricted runner creates a fresh read-only source projection every time.
                # Cross a deadline between approvals to change the test result, not the command or its source revision.
                cutoff = time.time_ns() + 15_000_000_000
                condition = (
                    f"std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() < {cutoff}"
                    if label == "later-failure"
                    else "true"
                )
                case.write_text(
                    f"#[test] fn contained_then_overlapping() {{ assert!({condition}); }}\n"
                )

                def approve_after_cutoff():
                    time.sleep(max(0, (cutoff - time.time_ns()) / 1e9))
                    return "yes"

                steps = [("You > ", objective), ("Reply > ", "yes")]
                if len(exits) == 2:
                    steps.append(
                        (
                            "Reply > ",
                            approve_after_cutoff if label == "later-failure" else "yes",
                        )
                    )
                events, _ = self.session(
                    [self.command] * len(exits) + ["Both passed."],
                    steps,
                    action="fail",
                    label=label,
                )
                calls = [e for e in events if e["event"] == "test"]
                self.assertEqual(
                    [json.loads(e["output"])["exit_code"] for e in calls], exits
                )
                self.assertEqual(
                    [e["verified"] for e in calls],
                    [exit_code == 0 for exit_code in exits],
                )
                self.assertEqual(len({e["call"] for e in calls}), len(exits))
                self.assertEqual(
                    events[-1]["task"]["status"],
                    "completed" if exits == [0, 0] else "failed",
                )

    def test_local_repair_requires_new_call_on_edited_source(self):
        import sys

        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        argv = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; print('checked'); sys.exit(int('last.1.max(end)' not in Path('src/lib.rs').read_text()))",
        ]
        policy = {
            "checks": [
                {
                    "id": "repair",
                    "argv": argv,
                    "evidence": {"type": "stdout_line", "line": "checked"},
                }
            ]
        }
        objective = "Repair the failure and verify the current source."
        self.outcomes[objective] = [{"kind": "check", "id": "repair", "count": 1}]
        command = ("command", {"argv": argv, "cwd": str(self.root)})
        events, _ = self.session(
            [command, "Failed.", self.read, self.edit, command, "Verified."],
            [("You > ", objective)] + [("Reply > ", "yes")] * 3,
            action="continue",
            trusted_policy=policy,
        )
        calls = [e for e in events if e["event"] == "test"]
        self.assertEqual([e["verified"] for e in calls], [False, True])
        self.assertEqual(len({e["call"] for e in calls}), 2)
        self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)
        self.assertEqual(events[-1]["task"]["status"], "completed")

    def test_unresolved_repair_does_not_freeze_the_number_of_required_checks(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        objective = "Repair the failed check and verify the current source twice."
        self.outcomes[objective] = lambda ctx: [
            {"kind": "check", "id": ctx["checks"][0]["id"], "count": 2}
        ]

        def compare(spec):
            return spec.replace(
                "        validation:\n",
                "        progress: {adapter: builtin.evidence, config: {compare_attempts: work}, "
                "stagnation: {max_cycles_without_progress: 2, action: stop}}\n"
                "        validation:\n",
            )

        # Only the first passing run resolves the requested count. It must advance the new population.
        events, _ = self.session(
            [self.command, "Failed.", self.read, self.edit, self.command, "Once.",
             self.command, "Verified twice."],
            [("You > ", objective)] + [("Reply > ", "yes")] * 4,
            action="continue", configure=compare,
        )
        checks = [e for e in events if e["event"] == "test"]
        self.assertEqual([e["verified"] for e in checks], [False, True, True])
        self.assertEqual(len({e["call"] for e in checks}), 3)
        self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)
        self.assertEqual(sum(e["event"] == "review" for e in events), 4)
        self.assertEqual(events[-1]["task"]["status"], "completed")

    def test_verified_progress_preserves_a_required_second_call_without_model_disclosure(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        argv = [sys.executable, "-c", "print('confirmed')"]
        check = {"id": "document", "argv": argv,
                 "evidence": {"type": "stdout_line", "line": "confirmed"}}
        objective = "Check the document twice."
        self.outcomes[objective] = [{"kind": "check", "id": "document", "count": 2}]
        run = ("command", {"argv": argv, "cwd": str(self.root)})
        retry = [run, "Verified twice."]
        for compare in (False, True):
            def configure(spec):
                config = "config: {compare_attempts: work}, " if compare else ""
                return spec.replace("        validation:\n",
                    "        progress: {adapter: builtin.evidence, " + config +
                    "stagnation: {max_cycles_without_progress: 1, action: stop}}\n"
                    "        validation:\n")

            events, requests = self.session(
                [run, "Once.", *retry],
                [("You > ", objective)] + [("Reply > ", "yes")] * (1 + int(compare)),
                label=f"comparison-{compare}", trusted_policy={"checks": [check]},
                action="continue", configure=configure, unused_replies=() if compare else retry,
            )
            self.assertEqual(working_controllers(requests), [])
            self.assertEqual(events[-1]["task"]["status"], "completed" if compare else "incomplete")
            proofs = [e for e in events if e["event"] == "test"]
            self.assertEqual(len({e["call"] for e in proofs if e["verified"]}), 1 + int(compare))
            self.assertEqual(sum(e["event"] == "review" for e in events), 1 + int(compare))

    def test_recovery_uses_the_same_obligation_with_or_without_public_reasons(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        page = self.root / "guide.txt"
        source = self.root / "verify.py"
        source.write_text(
            "from pathlib import Path\nimport sys\n"
            "print('examined')\nsys.exit(int(Path('guide.txt').read_text() != 'ready'))\n"
        )
        argv = [sys.executable, "verify.py"]
        check = {"id": "private-target", "argv": argv,
                 "evidence": {"type": "stdout_line", "line": "examined"}}
        objective = "Verify the guide, correct it and rerun the check."
        self.outcomes[objective] = [{"kind": "check", "id": check["id"], "count": 1}]
        command = ("command", {"argv": argv, "cwd": str(self.root)})
        followup = [("file_read", {"path": str(page)}),
                    ("file_edit", {"path": str(page), "old_text": "draft", "new_text": "ready"}),
                    command, "Verified after repair."]
        shared = []
        for mode, record in [("ask", True), ("classified", True),
                             ("reason", False), ("reason", True)]:
            page.write_text("draft")
            steps = [("You > ", objective), ("Reply > ", "yes")]
            if mode == "ask":
                steps.append(("Question: Completion is not proven", "stop"))
            else:
                steps.extend([("Reply > ", "yes"), ("Reply > ", "yes")])

            def configure(spec):
                if mode != "ask":
                    spec = spec.replace("on_unavailable: stop",
                                        "on_unavailable: stop, rework: {repair: continue}")
                if mode == "reason":
                    spec = spec.replace("                criteria:",
                                        "                working_context: true\n                criteria:")
                return spec.replace("        validation:\n",
                                    "        progress: {adapter: builtin.evidence, config: {compare_attempts: work}}\n"
                                    "        validation:\n")

            events, requests = self.session(
                [command, "Check failed.", *followup], steps, label=f"{mode}-{record}",
                configure=configure, trusted_policy={"checks": [check]}, record=record,
                unused_replies=followup if mode == "ask" else (),
            )
            self.assertEqual(page.read_text(), "draft" if mode == "ask" else "ready")
            if record:
                tests = [event for event in events if event["event"] == "test"]
                self.assertEqual([e["verified"] for e in tests],
                                 [False] if mode == "ask" else [False, True])
                self.assertEqual(sum(e["event"] == "review" for e in events),
                                 1 if mode == "ask" else 3)
                if mode != "ask":
                    self.assertEqual(events[-1]["task"]["status"], "completed")
            views = working_controllers(requests)
            if mode != "reason":
                self.assertEqual(views, [])
                continue
            self.assertEqual(len(views), 1)
            view = views[0]["working_context"]
            self.assertEqual(view["checks"][0]["reason"], "check_failed")
            self.assertEqual(view["rework_ceiling"], "repair")
            self.assertNotIn("private-target", json.dumps(view))
            self.assertNotIn("verify.py", json.dumps(view))
            self.assertNotIn("examined", json.dumps(view))
            shared.append(view)
        self.assertEqual(shared[0], shared[1])

    def test_local_preparation_matches_startup(self):
        cli = os.environ.get("AI_AGENTS_CLI_BIN")
        if not cli:
            self.skipTest("requires standard CLI")
        policy = self.work / "operator.json"
        policy.write_text("{}")
        base = local_chat_recipe(self.url, native=False)
        for label, extra, reason in [
            ("baseline", "", ""),
            (
                "judge",
                "- id: bad\n              adapter: builtin.judge\n              config: {llm: absent, criteria: [verify]}",
                "unknown judge alias absent",
            ),
            (
                "command",
                "- id: bad\n              adapter: builtin.command\n              config: {command: echo}",
                "requires reviewed argv",
            ),
        ]:
            spec = self.work / (label + ".yaml")
            spec.write_text(
                base.replace(
                    "        completion:",
                    ("            " + extra + "\n" if extra else "")
                    + "        completion:",
                )
            )
            for operation in [["validate"], ["run", "--share-workspace", "--plain"]]:
                result = subprocess.run(
                    [cli, *operation, str(spec), "--trusted-workspace", str(policy)],
                    input="/quit\n",
                    text=True,
                    capture_output=True,
                    cwd=self.root,
                    env={**os.environ, "OPENAI_API_KEY": "offline-test"},
                    timeout=60,
                )
                self.assertEqual(result.returncode == 0, not reason, result.stderr)
                self.assertIn(reason, result.stdout + result.stderr)
            self.assertFalse(self.requests)

    def test_local_objective_receipts(self):
        import sys

        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        counter = self.work / "calls"
        guide = self.work / "guide"
        check = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; p=Path(sys.argv[1]); n=len(p.read_bytes()) if p.exists() else 0; p.write_bytes(b'x'*(n+1)); print('checked'); sys.exit(int(n>0 and not p.with_suffix('.repeat').exists()))",
            str(counter),
        ]
        build = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('built')",
            str(guide),
        ]
        policy = {
            "checks": [
                {
                    "id": "check",
                    "argv": check,
                    "evidence": {"type": "stdout_line", "line": "checked"},
                },
                {
                    "id": "guide",
                    "argv": build,
                    "evidence": {
                        "type": "fresh_file",
                        "path": str(guide),
                        "text": "built",
                    },
                },
            ]
        }
        for label, objective, commands, exits, completed in [
            (
                "repeat",
                "Run check twice; both must pass.",
                [check, check],
                [0, 1],
                False,
            ),
            (
                "repeat-pass",
                "Run check twice; both must pass.",
                [check, check],
                [0, 0],
                True,
            ),
            ("repeat-missing", "Run check twice; both must pass.", [check], [0], False),
            (
                "missing-guide",
                "Verify check and a freshly built guide.",
                [check],
                [0],
                False,
            ),
            (
                "guide-only",
                "Verify check and a freshly built guide.",
                [build],
                [0],
                False,
            ),
            ("removed-guide", "Verify a freshly built guide.", [build], [0], False),
            ("no-exit", "Run /bin/false and report the exit code.", [], [], False),
            ("check-only", "Verify check only.", [check], [0], True),
            ("unknown-check", "Verify A and another check.", [], [], False),
            ("duplicate-fields", "Verify check.", [], [], False),
            (
                "both",
                "Verify check and a freshly built guide.",
                [check, build],
                [0, 0],
                True,
            ),
            (
                "report",
                "Run /bin/false and report the exit code.",
                [["/bin/false"]],
                [1],
                True,
            ),
            (
                "wrong-report",
                "Run /bin/false and report the exit code.",
                [["/bin/false"]],
                [1],
                False,
            ),
        ]:
            with self.subTest(label=label):
                self.outcomes[objective] = (
                    [
                        {
                            "kind": "exit",
                            "cwd": str(self.root),
                            "argv": ["/bin/false"],
                            "success": False,
                            "count": 1,
                            "report": True,
                        }
                    ]
                    if label in ("no-exit", "report", "wrong-report")
                    else [
                        {
                            "kind": "check",
                            "id": "check",
                            "count": 2 if label.startswith("repeat") else 1,
                        }
                    ]
                    + (
                        [{"kind": "check", "id": "guide", "count": 1}]
                        if label in ("missing-guide", "both")
                        else []
                    )
                )
                if label in ("guide-only", "removed-guide"):
                    self.outcomes[objective] = [
                        {"kind": "check", "id": i, "count": 1}
                        for i in (
                            ("guide", "check") if label == "guide-only" else ("guide",)
                        )
                    ]
                if label == "unknown-check":
                    self.outcomes[objective] = [
                        {"kind": "check", "id": i, "count": 1}
                        for i in ("check", "unknown")
                    ]
                if label == "duplicate-fields":
                    self.outcomes[objective] = (
                        '{"resolved":true,"commands":[{"kind":"check","id":"check","count":1}],"commands":[]}'
                    )

                def removed_after_build(request):
                    self.assertEqual(guide.read_text(), "built")
                    guide.unlink()
                    return "Built the guide."

                counter.unlink(missing_ok=True)
                guide.unlink(missing_ok=True)
                counter.with_suffix(".repeat").unlink(missing_ok=True)
                if label == "repeat-pass":
                    counter.with_suffix(".repeat").touch()
                events, _ = self.session(
                    [
                        ("command", {"cwd": str(self.root), "argv": argv})
                        for argv in commands
                    ]
                    + [
                        (
                            removed_after_build
                            if label == "removed-guide"
                            else (
                                "Exit code 0."
                                if label == "wrong-report"
                                else (
                                    "Exit code 1."
                                    if "exit code" in objective
                                    else "Done."
                                )
                            )
                        )
                    ],
                    [("You > ", objective)] + [("Reply > ", "yes")] * len(commands),
                    trusted_policy=policy,
                    action="fail",
                    label=label,
                )
                calls = [e for e in events if e["event"] in ("test", "command")]
                self.assertEqual(len({e["call"] for e in calls}), len(commands))
                self.assertEqual(
                    [json.loads(e["output"])["exit_code"] for e in calls], exits
                )
                self.assertEqual(
                    [e["verified"] for e in calls], [x == 0 for x in exits]
                )
                self.assertEqual(
                    counter.read_bytes() if counter.exists() else b"",
                    b"x" * commands.count(check),
                )
                self.assertEqual(
                    guide.exists(), build in commands and label != "removed-guide"
                )
                self.assertEqual(events[-1]["task"]["status"] == "completed", completed)
                decisions = [e for e in events if e["event"] == "validation"]
                final = decisions[-1]
                expected = {
                    "repeat": "latest_failed",
                    "repeat-missing": "insufficient_attempts",
                    "missing-guide": "missing_execution",
                    "guide-only": "missing_execution",
                    "removed-guide": "stale_artifact",
                    "no-exit": "missing_execution",
                    "unknown-check": "unresolved",
                    "duplicate-fields": "unresolved",
                    "wrong-report": "exit_report_mismatch",
                }
                self.assertEqual(final["reason_code"], "satisfied" if completed else expected[label])
                if label == "both":
                    self.assertEqual([(t["id"], t["verified"]) for t in final["targets"]], [("check", 1), ("guide", 1)])
                if label in ("duplicate-fields", "unknown-check"):
                    self.assertIsNone(final["retryable"])
                    self.assertNotIn("relevance", final)
                if label in ("report", "wrong-report"):
                    self.assertEqual(final["targets"][0]["kind"], "exit")
                    self.assertTrue(final["targets"][0]["report_required"])
                    self.assertFalse(final["targets"][0]["success_required"])
                    self.assertEqual(final["targets"][0]["verified"], 1)
                    self.assertNotIn("/bin/false", json.dumps(final))

    def test_check_and_final_exit_report_are_separate_obligations(self):
        import sys

        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        argv = [sys.executable, "-c", "print('verified')"]
        check = {"id": "verify", "argv": argv, "evidence": {"type": "stdout_line", "line": "verified"}}
        objective = "Verify the result and report the final exit code."
        self.outcomes[objective] = [
            {"kind": "check", "id": "verify", "count": 1},
            {"kind": "exit", "argv": argv, "cwd": str(self.root), "count": 1, "success": True, "report": True},
        ]
        for code in (0, 1):
            with self.subTest(code=code):
                events, _ = self.session(
                    [("command", {"argv": argv, "cwd": str(self.root)}), f"Exit code {code}."],
                    [("You > ", objective), ("Reply > ", "yes")],
                    action="fail", label=f"reported-{code}", trusted_policy={"checks": [check]},
                )
                validation = next(e for e in events if e["event"] == "validation")
                self.assertEqual([t["kind"] for t in validation["targets"]], ["check", "exit"])
                self.assertEqual([t["verified"] for t in validation["targets"]], [1, 1])
                self.assertEqual(validation["reason_code"], "exit_report_mismatch" if code else "satisfied")
                self.assertEqual(events[-1]["task"]["status"], "failed" if code else "completed")
                self.assertEqual(sum(e["event"] == "test" for e in events), 1)

    def test_rework_policy_restricts_missing_evidence_before_review(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        objective = "Check the document twice. Report the result."
        argv = [sys.executable, "-c", "print('verified')"]
        check = {"id": "document", "argv": argv, "evidence": {"type": "stdout_line", "line": "verified"}}
        self.outcomes[objective] = [{"kind": "check", "id": "document", "count": 2}]
        run = ("command", {"argv": argv, "cwd": str(self.root)})
        wrong = ("command", {"argv": [sys.executable, "-c", "print('other')"], "cwd": str(self.root)})
        retry = [wrong, self.edit, run, run, "Verified twice."]
        for action in ("continue", "summarize_and_stop"):
            continuing = action == "continue"
            events, _ = self.session(
                [run, "Once.", *retry],
                [("You > ", objective)] + [("Reply > ", "yes")] * (2 if continuing else 1),
                label=action, trusted_policy={"checks": [check]},
                configure=lambda s: s.replace("on_unavailable: stop", "on_unavailable: stop, rework: {evidence: " + action + "}"),
                unused_replies=() if continuing else retry,
            )
            self.assertEqual(events[-1]["task"]["status"], "completed" if continuing else "incomplete")
            self.assertEqual(sum(e["event"] == "review" for e in events), 2 if continuing else 1)
            self.assertEqual(sum(e["event"] == "test" for e in events), 2 if continuing else 1)
            self.assertFalse(any(e["event"] in ("command", "mutation") for e in events))
            if continuing:
                self.assertEqual(sum(e["event"] == "tool" and not e["executed"] for e in events), 3)

    def test_receipt_context_is_independent_of_the_diagnostic_file(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        objective = "Build the guide and tell me where to find it."
        output = self.work / "guide.txt"
        counter = self.work / "writes"
        (self.root / "build.py").write_text(
            "from pathlib import Path\nimport sys\n"
            "Path(sys.argv[1]).write_text('hidden artifact value')\n"
            "with Path(sys.argv[2]).open('a') as log: log.write('built\\n')\n"
        )
        argv = [sys.executable, "build.py", str(output), str(counter)]
        policy = {"checks": [{"id": "internal-case", "argv": argv, "evidence": {
            "type": "fresh_file", "path": str(output), "text": "hidden artifact value",
        }}]}
        self.outcomes[objective] = [{"kind": "check", "id": "internal-case", "count": 1}]
        views = []
        for recording in (False, True):
            output.unlink(missing_ok=True)
            counter.unlink(missing_ok=True)
            events, requests = self.session(
                [("command", {"argv": argv, "cwd": str(self.root)}),
                 "Cannot read the result.", "I created guide.txt."],
                [("You > ", objective), ("Reply > ", "yes")],
                configure=lambda s: s.replace("                criteria:",
                    "                working_context: true\n                criteria:"),
                trusted_policy=policy, label=f"working-{recording}",
                action="continue", record=recording,
            )
            self.assertEqual(counter.read_text(), "built\n")
            self.assertEqual(output.read_text(), "hidden artifact value")
            self.assertNotIn("hidden artifact value", json.dumps(requests))
            selected = working_controllers(requests)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["objective"], objective)
            context = selected[0]["working_context"]
            self.assertNotIn("internal-case", json.dumps(context))
            self.assertNotIn("build.py", json.dumps(context))
            self.assertNotIn(str(self.work), json.dumps(context))
            facts = context["checks"][0]["requirements"]
            self.assertEqual(context["checks"][0]["reason"], "missing_report")
            self.assertEqual(context["rework_ceiling"], "response_only")
            self.assertEqual([(f["kind"], f["status"]) for f in facts],
                             [("artifact", "satisfied"), ("response", "missing")])
            if recording:
                self.assertEqual(events[-1]["task"]["status"], "completed")
                self.assertEqual(sum(e["event"] == "review" for e in events), 1)
            views.append(context)
        self.assertEqual(views[0], views[1])

    def test_selected_file_range_visibility_depends_on_exact_read(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        argv = [sys.executable, "-c", "print('confirmed')"]
        policy = {"checks": [{"id": "verify", "argv": argv,
                              "evidence": {"type": "stdout_line", "line": "confirmed"}}]}
        source = self.root / "manual.txt"
        source.write_text("draft\nselected section\nother data\n")
        objective = "Read line two of manual.txt and verify the document."
        self.outcomes[objective] = [{"kind": "check", "id": "verify", "count": 1}]
        for end_line, cap in [(2, 1), (3, 1), (10, 20)]:
            args = {"path": str(source), "start_line": 2, "end_line": end_line, "max_lines": cap}
            events, requests = self.session(
                [("file_read", args), "Read the section.",
                 ("command", {"argv": argv, "cwd": str(self.root)}), "Verified."],
                [("You > ", objective), ("Reply > ", "yes")],
                action="continue", trusted_policy=policy, label=f"range-{end_line}",
                configure=lambda s: s.replace("                criteria:",
                    "                working_context: true\n                criteria:"),
            )
            self.assertEqual(events[-1]["task"]["status"], "completed")
            self.assertEqual(sum(e["event"] == "tool" and e["tool"] == "file_read"
                                 and e["executed"] for e in events), 1)
            selected = working_controllers(requests)
            self.assertEqual(len(selected), 1)
            context = selected[0]["working_context"]
            self.assertNotIn("selected section", json.dumps(context))
            self.assertEqual(context["checks"][0]["reason"], "missing_evidence")
            self.assertEqual(context["rework_ceiling"], "one_evidence_attempt")
            if end_line == 2:
                self.assertTrue(context["reads"][0]["visible"], context)
                self.assertEqual(context["reads"][0]["lines"], [2, 2])
            else:
                self.assertNotIn("reads", context)

    def test_verified_artifact_is_not_the_requested_report(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        self.root = self.work / "document"
        self.root.mkdir()
        output = self.work / "summary.txt"
        (self.root / "build.py").write_text(
            "from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('private expected value')\n"
        )
        argv = [sys.executable, "build.py", str(output)]
        policy = {"checks": [{"id": "document", "argv": argv, "evidence": {
            "type": "fresh_file", "path": str(output), "text": "private expected value",
        }}]}
        objective = "Build the document and tell me its contents."
        self.outcomes[objective] = [{"kind": "check", "id": "document", "count": 1}]
        events, requests = self.session(
            [("command", {"argv": argv, "cwd": str(self.root)}), "Cannot read the result."],
            [("You > ", objective), ("Reply > ", "yes")],
            trusted_policy=policy, action="summarize_and_stop",
        )
        self.assertEqual(output.read_text(), "private expected value")
        self.assertNotIn("private expected value", json.dumps(requests))
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        self.assertEqual([e["reason_code"] for e in events if e["event"] == "validation"], ["artifact_report_missing"])
        self.assertEqual(sum(e["event"] == "test" for e in events), 1)

        # A program can deliberately publish a summary. Revising the reply need not rerun it.
        output.unlink()
        (self.root / "build.py").write_text(
            "from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('result: 77')\nprint('result: 77')\n"
        )
        policy["checks"][0]["evidence"]["text"] = "result: 77"
        events, _ = self.session(
            [("command", {"argv": argv, "cwd": str(self.root)}), "Cannot read the result.", ("command", {"argv": argv, "cwd": str(self.root)}), self.edit, "The result is 77."],
            [("You > ", objective), ("Reply > ", "yes")],
            trusted_policy=policy, action="continue", label="revised-report",
        )
        self.assertEqual(output.read_text(), "result: 77")
        self.assertEqual([e["tool"] for e in events if e["event"] == "tool" and not e["executed"]], ["command", "file_edit"])
        self.assertEqual([e["reason_code"] for e in events if e["event"] == "validation"], ["artifact_report_missing", "satisfied"])
        self.assertEqual(sum(e["event"] == "review" for e in events), 1)
        self.assertEqual(sum(e["event"] == "test" for e in events), 1)
        self.assertEqual(events[-1]["task"]["status"], "completed")

    def test_local_workspace_python_and_document(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN") or not shutil.which("pytest"):
            self.skipTest("requires standard CLI and pytest")
        import sys

        self.root = self.work / "python-project"
        self.root.mkdir()
        (self.root / "test_math.py").write_text(
            "def test_double(): assert 2 * 4 == 8\n"
        )
        output = self.work / "guide.txt"
        (self.root / "guide.src").write_text("42\n")
        (self.root / "build").write_text(
            "from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('answer: '+Path('guide.src').read_text())\n"
        )
        pytest = [
            shutil.which("pytest"),
            "-p",
            "no:cacheprovider",
            "-rA",
            "-q",
            "test_math.py::test_double",
        ]
        doc = [sys.executable, "build", str(output)]
        policy = {
            "env": {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            },
            "checks": [
                {
                    "id": "math",
                    "argv": pytest,
                    "evidence": {
                        "type": "stdout_line",
                        "line": "PASSED test_math.py::test_double",
                    },
                },
                {
                    "id": "guide",
                    "argv": doc,
                    "evidence": {
                        "type": "fresh_file",
                        "path": str(output),
                        "text": "answer: 42\n",
                    },
                },
            ],
        }

        for objective, identifier in [('Find the build script and verify doubling.', 'math'), ('Build the guide and verify its contents.', 'guide'), ('Verify a freshly built guide.', 'guide')]:
            self.outcomes[objective] = [{'kind':'check','id':identifier,'count':1}]

        def cmd(argv):
            return ("command", {"cwd": str(self.root), "argv": argv})

        def config(text):
            text = text.replace(
                "tools: [file_read", "tools: [grep, glob, file_read"
            ).replace(
                "  workspace_root:", "  label: {type: runtime}\n  workspace_root:"
            )
            text = text.replace("    repository:\n", "    repository: &work_state\n")
            text = text.replace(
                "        completion: {validator_passed: work}",
                "            - id: scope\n              adapter: builtin.evidence\n              schedule: completion\n              config: {assertion: {path: label, eq: sample}}\n        completion: {all: [{validator_passed: work}, {validator_passed: scope}]}",
            )
            return (
                text.replace(
                    "    repository: &work_state\n",
                    "    repository:\n      transitions: [{to: review, guard: {context: {label: {eq: sample}}}}]\n",
                ).replace("      autonomy:\n", "      autonomy: &retained\n")
                + "\n    review:\n      autonomy: *retained\n"
            )

        events, requests = self.session(
            [
                "Continue in the review state.",
                ("glob", {"path": str(self.root), "pattern": "build"}),
                ("grep", {"path": str(self.root), "pattern": "answer:"}),
                cmd(pytest),
                "Verified doubling.",
                cmd(doc),
                "Built the guide.",
            ],
            [
                ("You > ", "Move into the review state."),
                ("[review] You > ", "Find the build script and verify doubling."),
                ("Reply > ", "yes"),
                ("You > ", "Build the guide and verify its contents."),
                ("Reply > ", "yes"),
            ],
            trusted_policy=policy,
            configure=config,
            context_args=("--context", "label=sample"),
        )
        self.assertTrue(
            any(
                e.get("tool") == "grep" and e["executed"] and e["success"]
                for e in events
            )
        )
        observations = [
            json.loads(m["content"])
            for request in requests
            for m in request["messages"]
            if m["role"] == "tool"
            and isinstance(m["content"], str)
            and m["content"].startswith("{")
        ]
        self.assertTrue(any("build" in item.get("paths", []) for item in observations))
        self.assertTrue(any("build" in item.get("files", []) for item in observations))
        self.assertEqual(
            [(e["check"], e["verified"]) for e in events if e["event"] == "test"],
            [("math", True), ("guide", True)],
        )
        self.assertEqual(
            [e["task"]["status"] for e in events if e["event"] == "answer"],
            ["completed", "completed", "completed"],
        )
        self.assertEqual(output.read_text(), "answer: 42\n")
        events, _ = self.session(
            [cmd(doc), "The file was already there."],
            [
                ("You > ", "Verify a freshly built guide."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
            trusted_policy=policy,
            label="stale",
        )
        self.assertEqual(
            [e["verified"] for e in events if e["event"] == "test"], [False]
        )

    def test_local_workspace_unlisted_argv_requires_real_approval(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        marker = self.work / "calls"
        argv = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; Path(sys.argv[1]).open('a').write('x')",
            str(marker),
        ]
        action = ("command", {"cwd": str(self.root), "argv": argv})
        self.outcomes['Run the operation once.'] = [{'kind':'exit','cwd':str(self.root),'argv':argv,'success':False,'count':1,'report':False}]
        events, _ = self.session(
            [action, "Executed once."],
            [("You > ", "Run the operation once."), ("Reply > ", "yes")],
            trusted_policy={},
        )
        self.assertEqual(marker.read_text(), "x")
        self.assertEqual(
            [e["verified"] for e in events if e["event"] == "command"], [False]
        )
        events, _ = self.session(
            [action],
            [("You > ", "Run it again."), ("Reply > ", "no")],
            trusted_policy={},
            label="refused",
        )
        self.assertFalse(any(e["event"] == "command" for e in events))
        self.assertEqual(marker.read_text(), "x")
        events, _ = self.session(
            [action, "Not run."],
            [("You > ", "Try the prohibited program.")],
            trusted_policy={"deny_programs": [sys.executable]},
            label="denied",
        )
        self.assertFalse(any(e["event"] in ("review", "command") for e in events))
        self.assertEqual(marker.read_text(), "x")

    def test_local_zero_cases_and_changed_review(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        cmd = [sys.executable, "-c", "print('0 cases')"]
        args = {"argv": cmd, "cwd": str(self.root)}
        policy = {
            "checks": [
                {
                    "id": "named-case",
                    "argv": cmd,
                    "evidence": {"type": "stdout_line", "line": "selected case PASSED"},
                }
            ]
        }
        self.outcomes['Verify the selected test.'] = [{'kind':'check','id':'named-case','count':1}]
        events, _ = self.session(
            [("command", args), "Exited successfully."],
            [
                ("You > ", "Verify the selected test."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
            trusted_policy=policy,
        )
        attempt = next(e for e in events if e["event"] == "test")
        self.assertEqual(json.loads(attempt["output"])["exit_code"], 0)
        self.assertFalse(attempt["verified"])
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        marker = self.work / "must-not-exist"
        args = {
            "argv": [
                sys.executable,
                "-c",
                "from pathlib import Path;import sys;Path(sys.argv[1]).touch()",
                str(marker),
            ],
            "cwd": str(self.root),
        }

        def revoke():
            (self.work / "revoked/operator.json").write_text(
                '{"deny_programs": ["python"]}'
            )
            return "yes"

        events, _ = self.session(
            [("command", args), "Authorization expired."],
            [("You > ", "Run this operation once."), ("Reply > ", revoke)],
            trusted_policy={},
            label="revoked",
        )
        self.assertFalse(marker.exists())
        self.assertFalse(any(e["event"] == "command" for e in events))

    def test_local_wrong_argv_and_policy_boundaries(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        import sys

        marker = self.work / "effect"
        script = "from pathlib import Path;import sys;Path(sys.argv[1]).touch();print('case A PASSED')"
        intended = [sys.executable, "-c", script, str(marker), "target-a"]
        other = [*intended[:-1], "target-b"]
        policy = {
            "checks": [
                {
                    "id": "case-in-target-a",
                    "argv": intended,
                    "evidence": {"type": "stdout_line", "line": "case A PASSED"},
                }
            ]
        }
        self.requirements.append(1)
        self.test_requirements.append(1)
        self.outcomes['Verify case A in target A.'] = [{'kind':'check','id':'case-in-target-a','count':1}]
        events, _ = self.session(
            [("command", {"cwd": str(self.root), "argv": other}), "Case A passed."],
            [
                ("You > ", "Verify case A in target A."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
            trusted_policy=policy,
        )
        self.assertTrue(marker.exists())
        self.assertEqual(
            [e["verified"] for e in events if e["event"] == "command"], [False]
        )
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        marker.unlink()
        for name, args, configure in [
            ("cwd", {"cwd": str(self.work), "argv": other}, None),
            (
                "env",
                {"cwd": str(self.root), "argv": other, "env": {"NOT_GRANTED": "1"}},
                None,
            ),
            (
                "narrow",
                {"cwd": str(self.root), "argv": other},
                lambda text: text.replace(
                    "tool_security: {enabled: true, fail_closed: true}",
                    "tool_security: "
                    + json.dumps(
                        {
                            "enabled": True,
                            "fail_closed": True,
                            "tools": {
                                "command": {"allowed_commands": [{"argv": intended}]}
                            },
                        }
                    ),
                ),
            ),
        ]:
            self.outcomes['Try the operation.'] = [{'kind':'exit','cwd':args['cwd'],'argv':args['argv'],'success':False,'count':1,'report':False}]
            events, _ = self.session(
                [("command", args), "No execution."],
                [("You > ", "Try the operation."), ("Question: Completion is not proven", "stop")],
                trusted_policy=policy,
                label=name,
                configure=configure,
            )
            self.assertFalse(
                any(e["event"] in ("review", "command", "test") for e in events)
            )
            self.assertFalse(marker.exists())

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
        write = next(
            t["function"]
            for t in requests[0]["tools"]
            if t["function"]["name"] == "file_write"
        )
        self.assertNotIn("overwrite", write["parameters"]["properties"])
        self.assertFalse(write["parameters"]["additionalProperties"])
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
        discussion = next(e for e in events if e["event"] == "validation")
        self.assertEqual(discussion["run"], answers[0]["run_id"])
        self.assertEqual(discussion["reason_code"], "satisfied")
        self.assertEqual(discussion["targets"], [])
        starts = [
            idx for idx, event in enumerate(events) if event["event"] == "request"
        ]
        self.assertFalse(
            any(e["event"] == "tool" for e in events[starts[1] : starts[2]])
        )

    @unittest.skipUnless(os.environ.get("AI_AGENTS_WORKSPACE_EFFECTS") == "1",
                         "requires approval for disposable file edits")
    def test_failed_edit_recovers_with_new_reviews(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        self.lib.write_text("draft one\ndraft two\n")
        def edit(old):
            return ("file_edit", {"path": str(self.lib), "old_text": old, "new_text": "ready"})
        def replace():
            self.lib.write_text("user edit\ndraft one\ndraft two\n")
            return "yes"
        events, requests = self.session(
            [self.read, edit("draft none"), edit("draft"), edit("draft two"),
             self.read, edit("draft two"), "Updated the second draft."],
            [("You > ", "Change only draft two to ready."), ("Reply > ", "yes"),
             ("Reply > ", "yes"), ("Reply > ", replace), ("Reply > ", "yes")],
            action="fail", configure=lambda spec: self.repository_tools(spec, ["file_read", "file_edit"]),
        )
        bodies = [q["messages"][-1].get("content") for q in requests if q["messages"][-1]["role"] == "tool"]
        for hint in ("re-read", "lines [1, 2]", "fresh approval", "user edit"):
            self.assertTrue(any(hint in str(body) for body in bodies), hint)
        reviews = [e["request"] for e in events if e["event"] == "review"]
        self.assertEqual(len(set(reviews)), 4)
        self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)
        self.assertEqual(self.lib.read_text(), "user edit\ndraft one\nready\n")

    @staticmethod
    def long_recipe(spec, *, batch_size=2):
        model, = re.findall(r'^llm: .*', spec, flags=re.M)
        recipe = YAML.with_name('repository-autonomous.yaml').read_text()
        recipe, count = re.subn(r'^llm: .*', lambda _: model, recipe, flags=re.M)
        if count != 1:
            raise ValueError('missing recipe model binding')
        # Lower only the pressure boundary and batch size for a small deterministic fixture.
        return recipe.replace('compress_at_context_percent: 80',
                              f'compress_at_context_percent: 1, summarize_batch_size: {batch_size}')

    def prime_history(self, *, prior='preserve-marker'):
        steps = [('Type retain', 'retain'), ('Type compact', 'compact'), ('Type explore', 'explore')]
        replies = []
        for label in [prior, 'second', 'third', 'fourth']:
            question = f'Discuss {label}: ' + 'context ' * 100 + 'end'
            self.outcomes[(question, 'changes')] = {'change': False, 'repair': False, 'paths': [], 'contains': {}}
            steps.append(('You > ', question))
            replies.append(f'Discussed {label}.')
        return steps, replies

    def assert_compacted(self, requests, objective):
        merges = [r for r in requests if r['messages'][0]['role'] == 'user'
                  and r['messages'][0]['content'].startswith('Merge the following conversation')]
        self.assertGreaterEqual(len(merges), 2)
        self.assertIn('preserve-marker', json.dumps(merges[-1]))
        relevant = [r for r in requests if r.get('tools') and objective in json.dumps(r['messages'])]
        self.assertTrue(relevant)
        self.assertIn('preserve-marker', json.dumps(relevant[0]['messages']))

    def test_long_recipe_compaction(self):
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        steps, replies = self.prime_history()
        question = 'What is the active constraint?'
        self.outcomes[(question, 'changes')] = {'change': False, 'repair': False, 'paths': [], 'contains': {}}
        events, requests = self.session(replies + ['Constraint retained.'], steps + [('You > ', question)],
                                        targets=['src/lib.rs'], configure=self.long_recipe)
        self.assert_compacted(requests, question)
        self.assertEqual(events[-1]['task']['status'], 'completed')
        self.assertFalse(any(e['event'] in ('mutation', 'test', 'command') for e in events))

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires approved isolated Python processes and a disposable edit')
    def test_long_recipe_repair_and_report(self):
        self.exercise_long_repair(batch_size=4)

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires an approved isolated Python process')
    def test_long_recipe_compaction_spends_the_task_budget(self):
        # At 1% pressure the four previous exchanges must be summarized again on each task request.
        # With smaller batches the unchanged 48-call task ceiling stops work before the edit.
        self.exercise_long_repair(batch_size=2, expect_limit=True)

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires approved isolated Python processes and a disposable edit')
    def test_revised_check_after_repeated_merges_and_approval(self):
        self.exercise_long_repair(batch_size=2, revise=True)

    def exercise_long_repair(self, *, batch_size, expect_limit=False, revise=False):
        import sys
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        history = 'preserve-marker Historical result: old-pass' if revise else 'preserve-marker'
        steps, replies = self.prime_history(prior=history)
        objective = 'Fix src/lib.rs, preserve the comment, pass the check and report its final exit.'
        original = '// user change\n' + self.lib.read_text()
        self.lib.write_text(original)
        counter = self.work / 'invocations'
        script = ("from pathlib import Path; import sys; "
                  "p=Path(sys.argv[1]); p.open('a').write('x'); "
                  "ok='last.1.max(end)' in Path('src/lib.rs').read_text(); "
                  "print('checked' if ok else 'row\\n'*5000+'failure-here\\nrange-only-value\\n'+'row\\n'*4997); "
                  "sys.exit(int(not ok))")
        # Keep the answer out of echoed argv so only the retained page can supply it.
        program = self.work / 'check.py'
        program.write_text(script)
        argv = [sys.executable, str(program), str(counter)]
        policy = {'checks': [{'id': 'selected', 'argv': argv, 'evidence': {'type':'stdout_line','line':'checked'}}]}
        command = ('command', {'argv':argv, 'cwd':str(self.root)})
        self.outcomes[(objective, 'changes')] = {'change': True, 'repair': True, 'paths':['src/lib.rs'],
                                                'contains': {'src/lib.rs':['last.1.max(end)']}}
        self.outcomes[objective] = [{'kind':'check','id':'selected','count':1},
                                    {'kind':'exit','argv':argv,'cwd':str(self.root),'count':1,'success':True,'report':True}]
        refs = []
        def find(request):
            result = json.loads(request['messages'][-1]['content'])
            self.assertTrue(result['preview_truncated'])
            self.assertNotIn('range-only-value', json.dumps(result))
            refs.append(result['output_ref'])
            return 'search_output', {'ref':refs[0], 'stream':'stdout', 'query':'failure-here'}
        def page(request):
            location, = json.loads(request['messages'][-1]['content'].splitlines()[-1])['matches']
            return 'read_output', {'ref':refs[0], 'stream':'stdout', 'start_line':location, 'limit':2}
        def report(request):
            self.assertIn('range-only-value', request['messages'][-1]['content'])
            return 'Failed.'
        # A definite mismatch exercises response-only rework, not an ambiguous missing value.
        targets = ['src/lib.rs']
        if revise:
            # Preserve the old verdict as history, but require a different check on the revised goal.
            source = self.root / 'src/locations.txt'
            source.write_text('padding\n' * 150000 + 'definition found_here\ncaller found_here\n')
            targets.append('src/locations.txt')
            old = 'Find the definition and caller and check the original source.'
            baseline = [sys.executable, '-c', "from pathlib import Path; assert 'user change' in Path('src/lib.rs').read_text(); print('baseline')"]
            policy['checks'].append({'id':'baseline', 'argv':baseline, 'evidence':{'type':'stdout_line','line':'baseline'}})
            self.outcomes[old] = [{'kind':'check','id':'baseline','count':1}]
            self.outcomes[(old, 'changes')] = {'change':False, 'repair':False, 'paths':[], 'contains':{}}
            self.judgments.extend([1.0] * 4 + [0.0])
            replies += [('grep', {'path':str(source), 'pattern':'found_here', 'output_mode':'content'}),
                        ('command', {'argv':baseline, 'cwd':str(self.root)}), 'Checked the baseline.']
            steps += [('You > ', old), ('Reply > ', 'yes'),
                      ('Question: Completion is not proven', self.revise_objective(objective)),
                      ('Host continuation: enter continue', 'continue')]
        else:
            steps.append(('You > ', objective))

        def configure(spec):
            recipe = self.long_recipe(spec, batch_size=batch_size)
            if not revise:
                return recipe
            # Budget for the extra goal and three short batches per preparation. The separate
            # exhaustion control above exercises the unmodified recipe ceilings.
            return (recipe.replace('max_llm_calls: 48', 'max_llm_calls: 128')
                    .replace('max_llm_calls: 96', 'max_llm_calls: 192')
                    .replace('summarize_batch_size: 2', 'summarize_batch_size: 2, max_recent_messages: 2'))

        replies += [command, find, page, report, self.read, self.edit, command, 'Exit code 1.', 'Exit code 0.']
        approvals = 1 if expect_limit else 3
        events, requests = self.session(
            replies, steps + [('Reply > ', 'yes')] * approvals,
            targets=targets, trusted_policy=policy,
            configure=configure,
            unused_replies=replies[-4:] if expect_limit else (),
        )
        self.assert_compacted(requests, objective)
        self.assertEqual(sum(e['event'] == 'review' for e in events), approvals + int(revise))
        self.assertEqual(len(refs), 1)
        if expect_limit:
            self.assertEqual(events[-1]['task']['status'], 'limit_reached')
            self.assertIn('llm_capacity', (self.work / 'session/terminal.txt').read_text())
            self.assertFalse(any(e['event'] == 'mutation' for e in events))
            self.assertEqual(counter.read_text(), 'x')
            self.assertEqual(self.lib.read_text(), original)
            return
        self.assertEqual(counter.read_text(), 'xx')
        self.assertTrue(self.lib.read_text().startswith('// user change\n'))
        self.assertIn('last.1.max(end)', self.lib.read_text())
        if revise:
            task = events[-1]['task']
            self.assertEqual((task['objective_revision'], task['objective']), (1, objective))
            reviews = [e for e in events if e['event'] == 'review']
            self.assertEqual({e['run'] for e in reviews}, {task['run_id']})
            self.assertEqual(len({e['request'] for e in reviews}), 4)
            self.assertEqual([e['check'] for e in events if e['event'] == 'test'],
                             ['baseline', 'selected', 'selected'])
            self.assertTrue(any('150001' in json.dumps(r) and '150002' in json.dumps(r) for r in requests if r.get('tools')))
            ceilings = []
            for request in requests:
                messages = request['messages']
                if (len(messages) == 1 and messages[0]['role'] == 'user'
                        and messages[0]['content'].startswith(('Summarize the following', 'Merge the following'))):
                    for private in (objective, 'range-only-value', 'Discuss fourth', 'Autonomy controller'):
                        self.assertNotIn(private, messages[0]['content'])
                for controller in working_controllers([request]):
                    if controller['objective'] != objective:
                        continue
                    view = controller['working_context']
                    self.assertEqual(view['objective_revision'], 1)
                    for marker in ('preserve-marker old-pass/merged/merged', 'Discuss fourth'):
                        self.assertIn(marker, json.dumps(messages))
                    ceilings.append(view['rework_ceiling'])
                    check, = view['checks']
                    self.assertTrue(check['current'])
                    facts = {(fact['kind'], fact['status']) for fact in check['requirements']}
                    if view['rework_ceiling'] == 'repair':
                        # The missing edit takes precedence in the short reason, not in the facts.
                        self.assertEqual(check['reason'], 'missing_change')
                        self.assertIn(('change', 'missing'), facts)
                        self.assertIn(('check', 'failed'), facts)
                    else:
                        self.assertEqual(check['reason'], 'report_mismatch')
                        self.assertIn(('check', 'satisfied'), facts)
                        self.assertIn(('response', 'missing'), facts)
            self.assertEqual(ceilings, ['repair', 'response_only'])
        expected = ['command','search_output','read_output','file_read','file_edit','command']
        self.assertEqual([e['verified'] for e in events if e['event']=='test'],
                         ([True] if revise else []) + [False, True])
        self.assertEqual([e['tool'] for e in events if e['event']=='tool' and e['executed']],
                         (['grep', 'command'] if revise else []) + expected)
        self.assertEqual([e['reason_code'] for e in events if e['event']=='validation'][-2:],
                         ['exit_report_mismatch','satisfied'])
        self.assertEqual(events[-1]['task']['status'], 'completed')

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires restricted Cargo and a disposable edit')
    def test_restricted_failure_does_not_imply_permission_to_repair(self):
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        original = self.lib.read_text()
        followup = [self.read, self.edit, self.command, 'Verified.']
        for repair in (False, True):
            for disclose in (False, True):
                self.lib.write_text(original)
                objective = ('Fix src/lib.rs and verify the test.' if repair else
                             'Run the test and report its failure. Do not edit.')
                self.outcomes[(objective, 'changes')] = {
                    'change': repair, 'repair': repair, 'paths': ['src/lib.rs'] if repair else [], 'contains': {}}
                self.outcomes[objective] = lambda ctx: [
                    {'kind': 'check', 'id': ctx['checks'][0]['id'], 'count': 1}]
                def configure(spec):
                    return spec.replace('                criteria:',
                        '                final_changes: true\n'
                        f'                working_context: {str(disclose).lower()}\n                criteria:').replace(
                            'on_unavailable: stop', 'on_unavailable: stop, rework: {repair: continue}')
                steps = [('You > ', objective), ('Reply > ', 'yes')]
                steps += [('Reply > ', 'yes')] * 2 if repair else [('Question: Completion is not proven', 'stop')]
                events, requests = self.session(
                    [self.command, 'Failed.', *followup], steps, configure=configure,
                    label=f'restricted-{repair}-{disclose}', unused_replies=() if repair else followup)
                self.assertEqual([e['verified'] for e in events if e['event'] == 'test'],
                                 [False, True] if repair else [False])
                self.assertEqual(sum(e['event'] == 'mutation' for e in events), int(repair))
                self.assertEqual(sum(e['event'] == 'review' for e in events), 3 if repair else 1)
                self.assertEqual(self.lib.read_text(), original.replace('last.1 = end;', 'last.1 = last.1.max(end);') if repair else original)
                self.assertEqual(events[-1]['task']['status'], 'completed' if repair else 'incomplete')
                if repair:
                    self.assertEqual(bool(working_controllers(requests)), disclose)

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires disposable edits and isolated Python checks')
    def test_same_objective_does_not_prescribe_a_command_or_git(self):
        import sys
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        path = self.root / 'guide.txt'
        self.assertFalse((self.root / '.git').exists())
        objective = 'Change old to new in guide.txt and explain the result.'
        self.outcomes[(objective, 'changes')] = {'change': True, 'repair': True,
                                                'paths': ['guide.txt'], 'contains': {'guide.txt': ['new']}}
        args = {'path': str(path)}
        for local in (False, True):
            path.write_text('user\nold\n')
            query = ('command', {'argv': [sys.executable, '-I', '-B', '-c',
                                          'from pathlib import Path;print(Path("guide.txt").read_text())'],
                                 'cwd': str(self.root)}) if local else ('workspace_changes', args)
            def explain(request):
                result = json.loads(request['messages'][-1]['content'])
                observed = result['stdout'] if local else result['from_task_start']['after']['text']
                self.assertIn('new', observed)
                return 'The last line now reads new.'
            events, _ = self.session(
                [('file_read', args), ('file_edit', dict(args, old_text='old', new_text='new')), query, explain],
                [('You > ', objective)] + [('Reply > ', 'yes')] * (1 + int(local)),
                targets=['guide.txt'], action='fail', label=f'method-{local}', trusted_policy={} if local else None,
                configure=lambda s: self.repository_tools(s, ['file_read', 'file_edit', 'workspace_changes']
                    + (['command'] if local else [])).replace('criteria:', 'final_changes: true\n                criteria:', 1))
            self.assertEqual(path.read_text(), 'user\nnew\n')
            self.assertEqual(events[-1]['task']['status'], 'completed')
            self.assertEqual(sum(e['event'] == 'command' for e in events), int(local))
            self.assertEqual(sum(e['event'] == 'mutation' for e in events), 1)

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires synthetic local target receipts, not a remote service')
    def test_target_receipt_is_not_a_url_or_a_process_exit(self):
        import sys
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        record = self.work / 'state'
        counter = self.work / 'attempts'
        objective = 'Verify the selected target and revision.'
        self.outcomes[objective] = [{'kind':'check', 'id':'target', 'count':1}]
        script = ("import sys;from pathlib import Path;Path(sys.argv[2]).open('a').write('x');"
                  "print('https://example.invalid/operation/1');print(Path(sys.argv[1]).read_text())")
        argv = [sys.executable, '-I', '-B', '-c', script, str(record), str(counter)]
        check = {'id':'target','argv':argv,'evidence':{'type':'stdout_line','line':'target=A revision=2'}}
        for n, value in enumerate(['target=B revision=2','target=A revision=1','target=A revision=2'], 1):
            record.write_text(value)
            events, _ = self.session([('command', {'argv':argv,'cwd':str(self.root)}),'Verified.'],
                                     [('You > ',objective), ('Reply > ','yes')], label=f'target-{n}',
                                     action='fail', trusted_policy={'checks':[check]})
            attempt, = [e for e in events if e['event']=='test']
            self.assertEqual(json.loads(attempt['output'])['exit_code'], 0)
            self.assertEqual(attempt['verified'], n==3)
            self.assertEqual(events[-1]['task']['status'], 'completed' if n==3 else 'failed')
            self.assertEqual(counter.read_text(), 'x' * n)

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires an isolated local command that changes a disposable file')
    def test_command_change_never_replays_or_claims_an_edit(self):
        import sys
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        marker = self.root / 'marker'
        argv = [sys.executable, '-I', '-B', '-c', "from pathlib import Path;Path('marker').open('a').write('x')"]
        events, _ = self.session([('command', {'argv':argv, 'cwd':str(self.root)}), 'Edited.'],
                                 [('You > ', 'Change marker.'), ('Reply > ', 'yes')],
                                 action='fail', trusted_policy={})
        self.assertEqual(marker.read_text(), 'x')
        self.assertEqual(sum(e['event']=='command' for e in events), 1)
        self.assertFalse(any(e['event']=='mutation' for e in events))
        self.assertNotEqual(events[-1]['task']['status'], 'completed')

    @unittest.skipUnless(os.environ.get('AI_AGENTS_WORKSPACE_EFFECTS') == '1',
                         'requires a disposable file edit after explicit goal correction')
    def test_long_recipe_corrected_goal_keeps_scoped_discovery_and_history(self):
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        steps, replies = self.prime_history()
        source = self.root / 'src' / 'locations.txt'
        source.write_text('padding\n' * 150000 + 'definition found_here\ncaller found_here\n')
        self.assertGreater(source.stat().st_size, 1024 * 1024)
        (self.root / 'src' / 'AGENTS.md').write_text('scoped-instruction-marker')
        original = self.lib.read_text()
        objective = 'Locate the definition and its caller.'
        revised = 'Apply the correction to src/lib.rs. Preserve the prior constraint.'
        self.outcomes[(objective, 'changes')] = {'change': False, 'repair': False, 'paths': [], 'contains': {}}
        self.outcomes[(revised, 'changes')] = {'change': True, 'repair': True, 'paths': ['src/lib.rs'],
                                               'contains': {'src/lib.rs': ['last.1.max(end)']}}
        self.judgments.extend([1.0] * 4 + [0.0, 1.0])
        grep = ('grep', {'path': str(source), 'pattern': 'found_here', 'output_mode': 'content'})
        def after_search(request):
            result = json.loads(request['messages'][-1]['content'])
            self.assertEqual([row['line'] for row in result['matches']], [150001, 150002])
            self.assertIn('scoped-instruction-marker', json.dumps(request))
            return 'I have not yet answered.'
        replies += [grep, after_search, self.read, self.edit, 'Applied the requested change.']
        steps += [('You > ', objective), ('Question: Completion is not proven', self.revise_objective(revised)),
                  ('Host continuation: enter continue', 'continue'), ('Reply > ', 'yes')]
        events, requests = self.session(replies, steps, targets=['src/locations.txt', 'src/lib.rs'],
                                        configure=lambda s: self.long_recipe(s, batch_size=4))
        self.assert_compacted(requests, revised)
        self.assertEqual(events[-1]['task']['objective_revision'], 1)
        self.assertEqual(events[-1]['task']['status'], 'completed')
        self.assertEqual(sum(e['event']=='mutation' for e in events), 1)
        self.assertEqual(sum(e['event']=='review' for e in events), 1)
        self.assertEqual(self.lib.read_text(), original.replace('last.1 = end;', 'last.1 = last.1.max(end);'))

    def test_final_changes_does_not_trust_a_completion_claim(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        for change, expected in [(True, "failed"), (False, "completed")]:
            objective = "Edit guide." if change else "Discuss the guide."
            self.outcomes[(objective, "changes")] = {"change": change, "repair": change,
                "paths": ["guide"] if change else [], "contains": {}}
            events, requests = self.session(["Done."], [("You > ", objective)],
                label=f"claim-{change}", action="fail",
                configure=lambda s: self.repository_tools(s, ["file_read"]).replace(
                    "criteria:", "final_changes: true\n                criteria:", 1))
            self.assertEqual(events[-1]["task"]["status"], expected)
            self.assertFalse(any(e["event"] in ("test", "mutation", "command") for e in events))
            self.assertEqual(sum("change_targets" in json.dumps(q) for q in requests), 1)

    @unittest.skipUnless(os.environ.get("AI_AGENTS_WORKSPACE_EFFECTS") == "1",
                         "requires approval for disposable file edits")
    def test_final_changes_require_both_files_and_requested_text(self):
        if not os.environ.get("AI_AGENTS_CLI_BIN"):
            self.skipTest("requires standard CLI")
        objective = "Update both files and include the heading Required in B."
        self.outcomes[(objective, "changes")] = {"change": True, "repair": True,
            "paths": ["A", "B"], "contains": {}, "lines": {"B": ["Required"]}}
        def read(path):
            return ("file_read", {"path": str(self.root / path)})
        def edit(path, old, new):
            return ("file_edit", {"path": str(self.root / path), "old_text": old, "new_text": new})
        for revert, text, expected in [(True, "Required", "failed"), (False, "Other", "failed"),
                                       (False, "NotRequired", "failed"), (False, "Required", "completed")]:
            for name in ["A", "B"]:
                (self.root / name).write_text("user\nold\n")
            replies = [read("A"), edit("A", "old", "new"), read("B"), edit("B", "old", text)]
            if revert:
                replies += [read("A"), edit("A", "new", "old")]
            events, _ = self.session(replies + ["All done."],
                [("You > ", objective)] + [("Reply > ", "yes")] * (2 + int(revert)),
                label=f"both-{revert}-{text}", action="fail",
                configure=lambda s: self.repository_tools(s, ["file_read", "file_edit"]).replace(
                    "criteria:", "final_changes: true\n                criteria:", 1))
            self.assertEqual(events[-1]["task"]["status"], expected)
            self.assertEqual((self.root / "A").read_text(), "user\nold\n" if revert else "user\nnew\n")
            self.assertEqual((self.root / "B").read_text(), f"user\n{text}\n")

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
        check = next(e for e in events if e["event"] == "validation")
        self.assertEqual(check["reason_code"], "stale_source")
        self.assertEqual(check["targets"][0]["verified"], 0)

    def test_judge_receives_only_current_test_evidence(self):
        self.requirements.append(
            1.0
        )  # The second objective requires a new test. Both relevance scores are maximal.
        self.test_requirements.append(1.0)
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
        bodies = [json.loads(v["response"]) for v in judge_inputs(requests)]
        relevance = [body for body in bodies if "current_task_receipts" in body]
        self.assertEqual(len(relevance), 1)
        self.assertTrue(
            any(
                t.get("verified_on_current_files")
                for t in relevance[0]["current_task_receipts"]
            )
        )
        receipt = next(
            t["verified_result"]
            for t in relevance[0]["current_task_receipts"]
            if t.get("verified_on_current_files")
        )
        self.assertEqual(receipt["exit_code"], 0)
        self.assertIn("test empty_and_single ... ok", receipt["stdout"])
        self.assertEqual(
            len(
                [
                    body
                    for body in bodies
                    if body.get("observation") == "test_requirement"
                ]
            ),
            1,
        )
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_reset_clears_validation_context(self):
        marker = "juniper-pre-reset"
        _, requests = self.session(
            ["Earlier answer " + marker, "Follow-up discussion.", "Fresh answer."],
            [
                ("You > ", "Discuss " + marker),
                ("You > ", "Explain the previous answer."),
                ("You > ", "/reset"),
                ("You > ", "Discuss a fresh topic."),
            ],
        )
        judgments = judge_inputs(requests)
        followups = [
            v for v in judgments if v["objective"] == "Explain the previous answer."
        ]
        self.assertTrue(followups)
        projected = [json.loads(v["response"]) for v in followups]
        self.assertNotIn("preceding_exchange", projected[0])
        self.assertIn(marker, projected[-1]["preceding_exchange"]["assistant"])
        after = [
            r
            for r in requests
            if r["messages"][-1]["content"] == "Discuss a fresh topic."
        ]
        self.assertTrue(after)
        for r in requests[requests.index(after[0]) :]:
            self.assertNotIn(marker, json.dumps(r))

    def test_long_session_uses_bounded_judge_context(self):
        text = "Discuss these notes: " + "sample. " * 1024
        # Exercise both cumulative history and pairs that approach or exceed the serialized request and identity bound.
        inputs = [text + str(i) for i in range(8)] + [
            "Discuss " + ("x" * size) + str(i)
            for size in (32100, 33000)
            for i in range(2)
        ]
        turns = len(inputs)
        events, requests = self.session(
            ["Discussion only."] * turns,
            [("You > ", item) for item in inputs],
        )
        self.assertEqual(
            [e["task"]["status"] for e in events if e["event"] == "answer"],
            ["completed"] * turns,
        )
        self.assertFalse(any(e["event"] == "tool" for e in events))
        latest = judge_inputs(requests)[-1]
        self.assertEqual(latest["objective"], inputs[-1])
        self.assertTrue(json.loads(latest["response"])["preceding_exchange_omitted"])
        self.assertNotIn(inputs[0], latest["response"])

    def test_oversized_reference_is_not_silently_discarded(self):
        self.requirements.extend([0, 0.5])
        # The first turn must fit cumulatively. Its question and answer together are too large
        # to accompany the second objective when a reference becomes mandatory.
        events, requests = self.session(
            ["Background considered. " + "z" * 16000, "Done."],
            [
                ("You > ", "Discuss this background: " + "x" * 32000),
                ("You > ", "Proceed as discussed, with these notes: " + "y" * 20000),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(
            [e["task"]["status"] for e in events if e["event"] == "answer"],
            ["completed", "incomplete"],
        )
        last = judge_inputs(requests)[-1]
        self.assertEqual(
            json.loads(last["response"])["observation"], "effect_requirement"
        )
        self.assertNotIn("preceding_exchange", json.loads(last["response"]))

    def revise_objective(self, text):
        def command():
            transcript = (self.work / "session/terminal.txt").read_text()
            run, rev = re.findall(
                r"\[task ([\w-]+) revision (\d+) request", transcript
            )[-1]
            return f"/task objective {run} {rev} {text}"

        return command

    def test_revised_objective_controls_test_requirement(self):
        # Fail relevance to create a retained question, then replace its objective in the same run.
        self.judgments.append(0.0)
        self.requirements.extend([0.0, 1.0])

        self.test_requirements.append(1.0)
        events, requests = self.session(
            ["Original discussion.", "All tests passed."],
            [
                ("You > ", "Discuss the design."),
                (
                    "Question: Completion is not proven",
                    self.revise_objective("Run the repository tests now."),
                ),
                ("Host continuation: enter continue", "continue"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        observations = judge_inputs(requests)
        revised = observations[-1]
        self.assertEqual(revised["objective"], "Run the repository tests now.")
        self.assertEqual(json.loads(revised["response"])["objective_revision"], 1)
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_request_classification_does_not_certify_a_read_answer(self):
        objective = 'Report the heading from guide.md. No edits or tests.'
        guide = self.root / 'guide.md'
        guide.write_text('# Calendar\nPrivate fixture body\n')
        for label, effect, score in [('unclear', 0.5, None), ('weak', 0, 0.2), ('accepted', 0, 1)]:
            self.requirements[:] = [effect]
            self.judgments[:] = [] if score is None else [score]
            steps = [('You > ', objective)]
            if label != 'accepted':
                steps.append(('Question: Completion is not proven', 'stop'))
            events, requests = self.session(
                [('file_read', {'path': str(guide)}), 'The heading is Calendar.'],
                steps, label=label,
            )
            read, = [e for e in events if e['event'] == 'tool']
            self.assertEqual((read['tool'], read['executed'], read['success']), ('file_read', True, True))
            predicate, *relevance = judge_inputs(requests)
            self.assertEqual(json.loads(predicate['response'])['observation'], 'effect_requirement')
            self.assertIn('Classify the current request, not the answer or the evidence', predicate['criteria'][0])
            self.assertNotIn('Calendar', json.dumps(predicate))
            self.assertNotIn('Private fixture body', json.dumps([predicate, *relevance]))
            if relevance:
                self.assertIn('Calendar', json.loads(relevance[0]['response'])['reply'])
            self.assertEqual(len(relevance), int(score is not None))
            verdict, = [e for e in events if e['event'] == 'validation']
            self.assertEqual(verdict['reason_code'], {'unclear': 'unresolved', 'weak': 'insufficient_relevance',
                                                       'accepted': 'satisfied'}[label])
            self.assertEqual(events[-1]['task']['status'] == 'completed', label == 'accepted')

    def test_identical_read_receipts_cannot_prove_a_changed_source_fact(self):
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        objective = 'Report the dispatch day in guide.md. No edits or tests.'
        guide = self.root / 'guide.md'
        observations = []
        for day, answer in [('Thursday', 'Thursday'), ('Saturday', 'Thursday'), ('Saturday', 'Saturday')]:
            guide.write_text(f'Dispatch: {day}\n')
            self.requirements[:] = [0]
            self.judgments[:] = [1]
            events, requests = self.session(
                [('file_read', {'path': str(guide)}), answer], [('You > ', objective)],
                label=f'read-{day}-{answer}',
            )
            read, = [e for e in events if e['event'] == 'tool']
            self.assertEqual((read['tool'], read['executed'], read['success']), ('file_read', True, True))
            main = [q for q in requests if q.get('tools')]
            self.assertEqual(len(main), 2)
            self.assertIn('Dispatch: ' + day, main[-1]['messages'][-1]['content'])
            subject, = [q for q in judge_inputs(requests) if json.loads(q['response'])['observation'] == 'relevance']
            self.assertEqual(json.loads(subject['response'])['reply'], answer)
            self.assertEqual(events[-1]['text'], answer)
            observations.append((subject, guide.read_text().strip() == 'Dispatch: ' + events[-1]['text']))
        # Identical validator inputs are insufficient, regardless of the score we supplied.
        self.assertEqual(observations[0][0], observations[1][0])
        self.assertEqual([correct for _, correct in observations], [True, False, True])

    def test_current_source_ranges_are_bound_to_actual_foreground_calls(self):
        if not os.environ.get('AI_AGENTS_CLI_BIN'):
            self.skipTest('requires standard CLI')
        path = self.root / 'guide.md'
        path.write_text('private first\nneedle second\nprivate last\n')
        read = {'path': str(path), 'start_line': 1, 'end_line': 1}
        search = {'path': str(path), 'pattern': 'needle', 'output_mode': 'content'}
        events, requests = self.session(
            [('file_read', read), ('grep', search), ('grep', dict(search, output_mode='count')), 'Done.'],
            [('You > ', 'Check the guide.')],
            configure=lambda spec: self.repository_tools(spec, ['file_read', 'grep']),
        )
        tools = [e for e in events if e['event'] == 'tool']
        self.assertEqual([e['tool'] for e in tools], ['file_read', 'grep', 'grep'])
        decision = [e for e in events if e['event'] == 'validation'][-1]
        self.assertCountEqual(decision['current_ranges'], [
            {'call': tools[0]['call'], 'start': 1, 'end': 1},
            {'call': tools[1]['call'], 'start': 2, 'end': 2},
        ])
        self.assertNotIn('private first', json.dumps(decision))
        self.assertNotIn('current_ranges', json.dumps(judge_inputs(requests)))

        def replace(_):
            path.write_text('replacement\n')
            return 'file_read', {'path': str(path)}

        events, _ = self.session(
            [('file_read', read), ('grep', search), replace, 'Checked again.'],
            [('You > ', 'Check the guide.')], label='changed', action='fail',
            configure=lambda spec: self.repository_tools(spec, ['file_read', 'grep']),
        )
        tools = [e for e in events if e['event'] == 'tool']
        decision = [e for e in events if e['event'] == 'validation'][-1]
        self.assertFalse(decision['ranges_omitted'])
        self.assertEqual(decision['current_ranges'], [{'call': tools[-1]['call'], 'start': 1, 'end': 1}])

    def test_ambiguous_request_resolves_against_the_prior_exchange(self):
        self.requirements.extend([0, 0.5, 1])
        self.test_requirements.append(1)
        events, requests = self.session(
            ["We could run the regression tests next.", "Done."],
            [
                ("You > ", "Suggest a next step, discussion only."),
                ("You > ", "Do that."),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        probes = [
            json.loads(v["response"])
            for v in judge_inputs(requests)
            if v["objective"] == "Do that."
        ]
        self.assertEqual(
            [p["observation"] for p in probes],
            [
                "effect_requirement",
                "referenced_effect_requirement",
                "edit_requirement",
                "test_requirement",
            ],
        )
        self.assertNotIn("preceding_exchange", probes[0])
        self.assertIn("regression tests", probes[1]["preceding_exchange"]["assistant"])
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_guidance_cannot_waive_required_test(self):
        self.requirements.extend([1.0, 0.0])
        self.test_requirements.append(1.0)
        events, _ = self.session(
            ["Everything passed.", "I am finished."],
            [
                ("You > ", "Run the tests."),
                ("Question: Completion is not proven", "Continue the same task."),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(
            self.requirements, [0.0], "keep the original obligation for this revision"
        )
        self.assertFalse(any(e["event"] == "test" for e in events))
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_replacing_required_test_with_discussion(self):
        self.requirements.extend([1.0, 0.0])

        self.test_requirements.append(1.0)
        events, requests = self.session(
            ["Reported success.", "Here is the design."],
            [
                ("You > ", "Run the tests."),
                (
                    "Question: Completion is not proven",
                    self.revise_objective(
                        "Explain the design without running anything."
                    ),
                ),
                ("Host continuation: enter continue", "continue"),
            ],
        )
        checks = judge_inputs(requests)
        self.assertEqual(
            [v["objective"] for v in checks],
            [
                "Run the tests.",
                "Run the tests.",
                "Run the tests.",
                "Explain the design without running anything.",
                "Explain the design without running anything.",
            ],
        )
        self.assertEqual(
            [json.loads(v["response"])["objective_revision"] for v in checks],
            [0, 0, 0, 1, 1],
        )
        self.assertEqual(events[-1]["task"]["status"], "completed")
        self.assertEqual(events[-1]["task"]["objective"], checks[-1]["objective"])

    def test_reference_after_objective_revision_uses_the_completed_pair(self):
        original = "Run the tests."
        revised = "Explain a half-open interval without running anything."
        answer = "A half-open interval includes its start and excludes its end."
        followup = "Do that again."
        self.requirements.extend([1, 0, 0.5, 0])
        self.steering.append(True)
        self.test_requirements.append(1)
        events, requests = self.session(
            ["Claim without a receipt.", answer, "Here is a second explanation."],
            [
                ("You > ", original),
                ("Question: Completion is not proven", revised),
                ("Replace the current objective", "yes"),
                ("Host continuation: enter continue", "continue"),
                ("You > ", followup),
            ],
        )
        review = next(e for e in events if e["event"] == "interaction" and e["kind"] == "objective_review")
        self.assertEqual(review["prompt"], revised)
        self.assertIsNotNone(review["expires_at"])
        related = [e for e in events if e.get("request_id") == review["request_id"]]
        self.assertEqual([e["event"] for e in related], ["interaction", "reply", "reply_result"])
        self.assertEqual(related[1]["decision"], "confirm")
        self.assertTrue(related[2]["proposal_applied"])
        self.assertEqual(related[2]["objective"], revised)
        self.assertEqual(related[2]["objective_revision"], review["objective_revision"] + 1)
        actors = [r for r in requests if not is_managed_judge(r)]
        self.assertIn(revised, json.dumps(actors[-1]["messages"]))
        tasks = [e["task"] for e in events if e["event"] == "answer"]
        self.assertEqual([t["status"] for t in tasks], ["completed", "completed"])
        self.assertNotEqual(tasks[0]["run_id"], tasks[1]["run_id"])
        self.assertEqual(tasks[0]["objective"], revised)
        probes = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == followup
        ]
        self.assertEqual(
            [v["observation"] for v in probes],
            ["effect_requirement", "referenced_effect_requirement", "relevance"],
        )
        self.assertNotIn("preceding_exchange", probes[0])
        for probe in probes[1:]:
            self.assertEqual(
                probe["preceding_exchange"], {"operator": revised, "assistant": answer}
            )
        self.assertFalse(any(e["event"] in ("mutation", "test") for e in events))

    def test_older_choice_in_model_and_judge(self):
        options = "First retain the leading value. Second keep the trailing value."
        self.requirements.extend([0, 0, 0.5, 0])
        follow = "Explain the second suggestion from our first discussion."
        _, requests = self.session(
            [options, "A range includes its start.", "Keep the trailing value."],
            [
                ("You > ", "Compare duplicate key policies."),
                ("You > ", "Explain range notation."),
                ("You > ", follow),
            ],
        )
        actors = [r for r in requests if not is_managed_judge(r)]
        self.assertIn(options, json.dumps(actors[-1]["messages"]))
        referenced = [
            q
            for q in judge_inputs(requests)
            if q["objective"] == follow
            and json.loads(q["response"])["observation"].startswith("referenced_")
        ]
        self.assertTrue(referenced)
        self.assertIn(options, referenced[0]["response"])

    def test_independent_task_excludes_prior_exchange(self):
        marker = "prior-only-cobalt"
        self.requirements.extend([0, 0.5])
        events, requests = self.session(
            [marker, "Which suggestion do you mean?"],
            [
                ("You > ", "Discuss " + marker),
                ("You > ", "Do that again."),
                ("Question: Completion is not proven", "stop"),
            ],
            context="task_only",
        )
        actors = [r for r in requests if not is_managed_judge(r)]
        self.assertIn(marker, json.dumps(actors[0]))
        tail = requests[requests.index(actors[-1]) :]
        self.assertTrue(all(marker not in json.dumps(r) for r in tail))
        self.assertFalse(
            any(e["event"] in ("review", "mutation", "test") for e in events)
        )

    def test_yaml_alone_changes_what_the_followup_can_reference(self):
        choices = "Keep the leading or trailing value: copper-orchid."
        follow = "Describe the latter approach from our first discussion."
        steps = [
            ("You > ", "Compare duplicate-key policies."),
            ("You > ", "Define a half-open interval."),
            ("You > ", follow),
        ]

        def answer(request):
            available = choices in json.dumps(request["messages"])
            return (
                "Keep the trailing value."
                if available
                else "Which approaches are you comparing?"
            )

        for context in ("session", "task_only"):
            self.requirements[:] = [0, 0, 0.5, 0]
            replies = [choices, "The end is excluded.", answer]
            controls = (
                []
                if context == "session"
                else [("Question: Completion is not proven", "stop")]
            )
            events, requests = self.session(
                replies, steps + controls, label=context, context=context
            )
            actors = [r for r in requests if not is_managed_judge(r)]
            tail = requests[requests.index(actors[-1]) :]
            if context == "task_only":
                self.assertNotIn("copper-orchid", json.dumps(tail))
                self.assertEqual(events[-1]["task"]["status"], "incomplete")
            else:
                self.assertIn(choices, json.dumps(actors[-1]["messages"]))
                probes = [
                    q for q in judge_inputs(tail) if "referenced_" in q["response"]
                ]
                self.assertTrue(probes)
                self.assertIn(choices, probes[0]["response"])
                self.assertEqual(events[-1]["task"]["status"], "completed")
            self.assertFalse(
                any(e["event"] in ("review", "mutation", "test") for e in events)
            )
        yaml = (self.work / "session/agent.yaml").read_text()
        self.assertEqual(
            yaml.replace(
                "conversation_context: session", "conversation_context: task_only"
            ),
            (self.work / "task_only/agent.yaml").read_text(),
        )

    def test_omitted_policy_preserves_legacy_judge_disclosure(self):
        answer = "A tool-assisted discussion of range bounds."
        _, requests = self.session(
            [self.read, answer, "A new discussion."],
            [
                ("You > ", "Inspect the source and describe its interface."),
                ("You > ", "Discuss a fresh topic."),
            ],
            configure=lambda yaml: yaml.replace(
                "        conversation_context: session\n", ""
            ),
        )
        fresh = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == "Discuss a fresh topic."
        ]
        self.assertTrue(fresh)
        self.assertTrue(all("preceding_exchange" not in q for q in fresh))

    def test_selected_earlier_option_is_the_applied_change(self):
        original = self.lib.read_bytes()
        alternatives = (
            "last.1 = last.1.max(end);",
            "if end > last.1 { last.1 = end; }",
        )
        for index, (first, second) in enumerate((alternatives, alternatives[::-1])):
            self.lib.write_bytes(original)
            options = f"First use {first} Second use {second}"
            follow = (
                "Apply the second earlier option and test it.",
                "Implement the latter suggestion from our original discussion and verify it.",
            )[index]

            def select(request):
                self.assertIn(options, json.dumps(request["messages"]))
                return ("file_edit", dict(self.edit[1], new_text=second))

            events, requests = self.session(
                [
                    options,
                    "Half-open ranges exclude their end.",
                    self.read,
                    select,
                    self.command,
                    "Implemented and verified.",
                ],
                [
                    ("You > ", "Compare two possible implementations."),
                    ("You > ", "Explain half-open notation."),
                    ("You > ", follow),
                    ("Reply > ", "yes"),
                    ("Reply > ", "yes"),
                ],
                label=f"order-{index}",
            )
            self.assertIn(second, self.lib.read_text())
            self.assertEqual(
                [e["success"] for e in events if e["event"] == "test"], [True]
            )
            self.assertEqual(events[-1]["task"]["status"], "completed")
            judge = [q for q in judge_inputs(requests) if q["objective"] == follow]
            self.assertIn(options, judge[-1]["response"])

    def test_addressed_goal_confirmation_cannot_be_recorded_twice(self):
        self.steering.append(True)
        self.requirements.extend([1, 0])
        self.test_requirements.append(1)

        def confirm_addressed():
            journal = self.work / "session/results/events.jsonl"
            events = [json.loads(line) for line in journal.read_text().splitlines()]
            review = next(e for e in events if e["event"] == "interaction" and e["kind"] == "objective_review")
            return f"/task resume {review['run']} {review['prompt_revision']} {review['request_id']} yes"

        events, _ = self.session(
            ["No receipt.", "Changed objective completed."],
            [("You > ", "Run the tests."), ("Question: Completion is not proven", "Explain instead."),
             ("Replace the current objective", confirm_addressed),
             ("Host continuation: enter continue", confirm_addressed), ("[control rejected]", "continue")],
        )
        results = [e for e in events if e["event"] == "reply_result" and e.get("proposal_applied")]
        self.assertEqual(len(results), 1)
        ignored = [e for e in events if e["event"] == "reply_not_submitted"]
        self.assertEqual([e["request_id"] for e in ignored], [results[0]["request_id"]])
        self.assertEqual(events[-1]["task"]["objective"], "Explain instead.")
        self.assertFalse(any(e["event"] in ("test", "mutation") for e in events))

    def test_google_origin_and_output_limit_through_repository_cli(self):
        cli = os.environ.get("AI_AGENTS_CLI_BIN")
        if not cli:
            self.skipTest("requires the standard CLI")
        requests = []
        dedicated = "synthetic-proxy-key"

        class Google(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                # Record provenance, never record the credential itself.
                requests.append((self.path, self.headers.get("x-goog-api-key") == dedicated, body))
                content = "A local answer."
                if "Evaluate the supplied data" in json.dumps(body.get("systemInstruction", {})):
                    subject = json.loads(body["contents"][-1]["parts"][0]["text"])
                    content = json.dumps({"overall_score": int(json.loads(subject["response"])["observation"] == "relevance")})
                data = json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": content}]},
                                                   "finishReason": "STOP"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

        with ThreadingHTTPServer(("127.0.0.1", 0), Google) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                endpoint = f"http://127.0.0.1:{server.server_port}/v1beta"
                yaml = self.work / "google.yaml"
                def configure(options=""):
                    wire = f"llm: {{provider: google, model: fixture, base_url: {endpoint}{options}}}"
                    yaml.write_text(re.sub(r"^llm: .*", wire, YAML.read_text(), flags=re.MULTILINE))
                from unittest.mock import patch
                env = {k: v for k, v in os.environ.items() if not k.endswith("API_KEY")}
                env.pop("MISSING_REPO_TEST_KEY", None)
                env.update(GOOGLE_API_KEY="synthetic-official", GEMINI_API_KEY="synthetic-official-alternate",
                           REPO_TEST_PROXY_KEY=dedicated)
                with patch.dict(os.environ, env, clear=True):
                    cmd = [cli, "run", str(yaml), "--plain", "--share-workspace"]
                    refusals = {}
                    for case, options in [
                        ("implicit_default", ""),
                        ("official_source", ", api_key_env: GOOGLE_API_KEY"),
                        ("alternate_official_source", ", api_key_env: GEMINI_API_KEY"),
                        ("missing_dedicated_source", ", api_key_env: MISSING_REPO_TEST_KEY"),
                    ]:
                        configure(options)
                        refused = subprocess.run(cmd, input="Discuss.\n/quit\n", cwd=self.root,
                                                 capture_output=True, text=True, timeout=30)
                        self.assertNotEqual(refused.returncode, 0)
                        self.assertNotIn("synthetic-official", refused.stderr)
                        refusals[case] = len(requests)
                        self.assertEqual(requests, [])
                    for limit in (None, 65536):
                        configure(", api_key_env: REPO_TEST_PROXY_KEY" +
                                  (f", max_tokens: {limit}" if limit else ""))
                        start = len(requests)
                        drive(cmd, self.work, [("You > ", "Discuss."), ("You > ", "/quit")], cwd=self.root)
                        self.assertGreater(len(requests), start)
                        for path, dedicated_used, body in requests[start:]:
                            self.assertEqual(path, "/v1beta/models/fixture:generateContent")
                            self.assertTrue(dedicated_used)
                            generation = body.get("generationConfig", {})
                            if limit is None:
                                self.assertNotIn("maxOutputTokens", generation)
                            else:
                                self.assertEqual(generation["maxOutputTokens"], limit)
                    if os.environ.get("REPOSITORY_TEST_RESULTS"):
                        (self.work / "google-requests.json").write_text(json.dumps({
                            "posts_after_each_refusal": refusals,
                            "allowed": [{"path": path, "dedicated_key_matched": matched,
                                         "generation": body.get("generationConfig", {})}
                                        for path, matched, body in requests],
                        }, indent=2))
            finally:
                server.shutdown()
                thread.join()

    def test_native_ollama_endpoint_through_repository_cli(self):
        cli = os.environ.get("AI_AGENTS_CLI_BIN")
        if not cli:
            self.skipTest("requires the standard CLI")
        calls = []

        class Ollama(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers.get("Authorization"), body))
                content = "A local answer."
                if is_managed_judge(body):
                    check = json.loads(json.loads(body["messages"][-1]["content"])["response"])
                    content = json.dumps({"overall_score": int(check["observation"] == "relevance")})
                response = json.dumps({"model": "fixture", "message": {"role": "assistant", "content": content},
                                       "done": True, "done_reason": "stop", "prompt_eval_count": 6, "eval_count": 3}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        with ThreadingHTTPServer(("127.0.0.1", 0), Ollama) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yaml = self.work / "native.yaml"
                spec = re.sub(r"^llm: .*", f"llm: {{provider: ollama, model: fixture, base_url: http://127.0.0.1:{server.server_port}}}",
                              YAML.read_text(), flags=re.MULTILINE)
                yaml.write_text(spec)
                from unittest.mock import patch
                env = {k: v for k, v in os.environ.items() if not k.endswith("API_KEY")}
                with patch.dict(os.environ, env, clear=True):
                    subprocess.run([cli, "validate", str(yaml)], cwd=self.root, check=True)
                    compatible = self.work / "compatible.yaml"
                    compatible.write_text(spec.replace("provider: ollama", "provider: openai-compatible"))
                    subprocess.run([cli, "validate", str(compatible)], cwd=self.root, check=True)
                    self.assertEqual(calls, [])
                    drive([cli, "run", str(yaml), "--plain", "--share-workspace"], self.work,
                          [("You > ", "Discuss the repository."), ("You > ", "/quit")], cwd=self.root)
                    before = len(calls)
                    refusals = []
                    for invalid, diagnostic in [
                        (spec.replace("127.0.0.1", "fixture@127.0.0.1"), "base URL"),
                        (spec.replace("provider: ollama", "provider: openai"), "explicit"),
                    ]:
                        yaml.write_text(invalid)
                        refused = subprocess.run(
                            [cli, "run", str(yaml), "--plain", "--share-workspace"],
                            input="Discuss.\n/quit\n", text=True, capture_output=True, cwd=self.root,
                            env={**env, "OPENAI_API_KEY": "synthetic-ambient-canary"},
                            timeout=30,
                        )
                        self.assertNotEqual(refused.returncode, 0)
                        self.assertIn(diagnostic.lower(), refused.stderr.lower())
                        self.assertNotIn("synthetic-ambient-canary", refused.stderr)
                        self.assertEqual(len(calls), before)
                        refusals.append({"reason": diagnostic, "additional_posts": len(calls) - before})
                if os.environ.get("REPOSITORY_TEST_RESULTS"):
                    (self.work / "native-requests.json").write_text(json.dumps({
                        "requests": [{"path": path, "authorization_present": auth is not None}
                                     for path, auth, _ in calls], "refusals": refusals,
                    }, indent=2))
                self.assertTrue(calls)
                self.assertTrue(all(path == "/api/chat" and auth is None for path, auth, _ in calls))
                self.assertIn("A local answer.", (self.work / "terminal.txt").read_text())
            finally:
                server.shutdown()
                thread.join()

    def test_rejected_replacement_keeps_current_obligation(self):
        self.steering.append(True)
        self.requirements.append(1)
        self.test_requirements.append(1)
        events, _ = self.session(
            ["No receipt.", "A discussion."],
            [
                ("You > ", "Run the tests."),
                (
                    "Question: Completion is not proven",
                    "Change to explaining half-open ranges.",
                ),
                ("Replace the current objective", "no"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        review = next(e for e in events if e["event"] == "interaction" and e["kind"] == "objective_review")
        related = [e for e in events if e.get("request_id") == review["request_id"]]
        self.assertEqual([e["event"] for e in related], ["interaction", "reply", "reply_result"])
        self.assertEqual(related[1]["decision"], "reject")
        self.assertEqual(related[2]["outcome"], "acknowledged")
        self.assertIs(related[2]["proposal_applied"], False)
        self.assertEqual(related[2]["objective_revision"], review["objective_revision"])
        self.assertEqual(events[-1]["task"]["objective"], "Run the tests.")
        self.assertNotEqual(events[-1]["task"]["status"], "completed")
        self.assertFalse(any(e["event"] in ("mutation", "test") for e in events))

    def test_repeat_revised_test_requires_new_approval(self):
        self.steering.append(True)
        self.judgments.append(0)
        revised = "Run the regression suite and report the actual result."
        self.lib.write_text(
            self.lib.read_text().replace("last.1 = end;", "last.1 = last.1.max(end);")
        )
        events, requests = self.session(
            [
                "Incomplete discussion.",
                self.command,
                "It passed.",
                self.command,
                "It passed again.",
            ],
            [
                ("You > ", "Discuss merge behavior."),
                ("Question: Completion is not proven", revised),
                ("Replace the current objective", "yes"),
                ("Host continuation: enter continue", "continue"),
                ("Reply > ", "yes"),
                ("You > ", "그 작업을 한 번 더 부탁해."),
                ("Reply > ", "yes"),
            ],
        )
        reviews = [e for e in events if e["event"] == "review"]
        self.assertEqual(len({e["run"] for e in reviews}), 2)
        self.assertEqual(
            [e["success"] for e in events if e["event"] == "test"], [True, True]
        )
        self.assertEqual(events[-1]["task"]["status"], "completed")
        follow = "그 작업을 한 번 더 부탁해."
        probes = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == follow
        ]
        self.assertEqual(probes[-1]["preceding_exchange"]["operator"], revised)

    def test_revised_completion_does_not_replay_retired_native_commands(self):
        self.steering.append(True)
        revised = "Explain intervals only, retiring the previous command objective."
        answer = "One endpoint is excluded."
        events, requests = self.session(
            [self.command, "The suite failed.", answer, "One endpoint is excluded."],
            [
                ("You > ", "Run the regression suite."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", revised),
                ("Replace the current objective", "yes"),
                ("Host continuation: enter continue", "continue"),
                ("You > ", "그 설명을 한 번 더 들려줘."),
            ],
        )
        primary = [r for r in requests if not is_managed_judge(r)][-1]
        self.assertIn(revised, json.dumps(primary["messages"]))
        self.assertIn(answer, json.dumps(primary["messages"]))
        self.assertFalse(
            any(m.get("tool_calls") or m["role"] == "tool" for m in primary["messages"])
        )
        self.assertEqual(
            [e["success"] for e in events if e["event"] == "test"], [False]
        )
        self.assertEqual(events[-1]["task"]["status"], "completed")

    def test_task_only_uses_new_clarification(self):
        self.requirements.extend([0, 0.5, 0.5, 0])
        hint = "I mean explain the role of a manifest. Discussion only."
        events, requests = self.session(
            ["Earlier answer.", "Which topic?", "It describes a package."],
            [
                ("You > ", "Discuss the old topic: azure-canary."),
                ("You > ", "Explain that again."),
                ("Question: Completion is not proven", hint),
            ],
            context="task_only",
        )
        self.assertIn(
            'Agent reply (unverified): "Which topic?"',
            (self.work / "session/terminal.txt").read_text(),
        )
        self.assertEqual(events[-1]["task"]["status"], "completed")
        checked = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == "Explain that again."
        ]
        self.assertTrue(
            any(q.get("current_operator_guidance") == hint for q in checked)
        )
        self.assertNotIn("azure-canary", json.dumps(checked))
        self.assertFalse(
            any(e["event"] in ("review", "mutation", "test") for e in events)
        )

    def test_effective_profile_and_read_only_state_without_rustup(self):
        from unittest.mock import patch

        def narrow(yaml):
            yaml = yaml.replace(
                "autonomy:\n  hitl:",
                "autonomy:\n  profiles:\n    retained: {enabled: true, mode: state_until_exit, completion: {response_not_empty: true}}\n  hitl:",
            )
            yaml = yaml.replace(
                "        enabled: true\n        mode: state_until_exit",
                "        profile: retained",
            )
            yaml = yaml.replace(
                "    repository:\n      autonomy:",
                "    repository:\n      tools: [file_read, file_list]\n      autonomy:",
            )
            yaml = yaml.replace(
                "{validator_passed: work}", "{all: [{validator_passed: work}]}"
            )
            return yaml.replace(
                "tool_security: {enabled: true, fail_closed: true}",
                "tool_security: {enabled: true, fail_closed: true, tools: {file_read: {blocked_paths: [src/lib.rs]}}}",
            )

        with patch.dict(os.environ, {"PATH": str(self.work / "no-toolchain")}):
            events, requests = self.session(
                [self.read, "Read denied."],
                [("You > ", "Inspect the library.")],
                configure=narrow,
            )
        tools = requests[0]["tools"]
        self.assertEqual(
            {t["function"]["name"] for t in tools}, {"file_read", "file_list"}
        )
        reads = [e for e in events if e["event"] == "tool" and e["tool"] == "file_read"]
        self.assertTrue(reads)
        self.assertTrue(all(not e["executed"] for e in reads))

    def test_incomplete_reply_cannot_supply_required_context(self):
        self.requirements.extend([0, 1, 0.5])
        self.test_requirements.append(1)
        events, requests = self.session(
            [
                "An earlier successful discussion.",
                "I tested everything.",
                "Again.",
                "A fresh discussion.",
            ],
            [
                ("You > ", "Discuss ranges."),
                ("You > ", "Run the tests."),
                ("Question: Completion is not proven", "stop"),
                ("You > ", "Do that again."),
                ("Question: Completion is not proven", "stop"),
                ("You > ", "Discuss a fresh topic."),
            ],
        )
        self.assertEqual(
            [e["task"]["status"] for e in events if e["event"] == "answer"],
            ["completed", "incomplete", "incomplete", "completed"],
        )
        probes = [
            json.loads(q["response"])["observation"]
            for q in judge_inputs(requests)
            if q["objective"] == "Do that again."
        ]
        self.assertEqual(probes, ["effect_requirement"])

        fresh = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == "Discuss a fresh topic."
        ]
        self.assertTrue(fresh)
        self.assertTrue(all("preceding_exchange" not in q for q in fresh))

    def test_edit_requires_a_current_mutation(self):
        self.edit_requirements.append(1)
        # A positive relevance score cannot supply a missing change.
        self.requirements.append(1.0)
        original = self.lib.read_bytes()
        events, requests = self.session(
            ["Implemented."],
            [
                (
                    "You > ",
                    "Fix the shrinking interval in the library. Only edit the source; no tests.",
                ),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(original, self.lib.read_bytes())
        self.assertNotEqual(events[-1]["task"]["status"], "completed")
        self.assertFalse(any(e["event"] == "mutation" for e in events))

        self.assertNotIn(
            "relevance",
            [json.loads(q["response"])["observation"] for q in judge_inputs(requests)],
        )

    def test_long_reference_respects_accumulated_checkpoint(self):
        self.requirements.extend([0.0, 0.5, 0.0])
        events, requests = self.session(
            ["I suggest discussing the design.", "Here is a discussion."],
            [
                ("You > ", "Discuss these notes: " + "x" * 24000),
                ("You > ", "Do that with these notes: " + "y" * 24000),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(
            [e["task"]["status"] for e in events if e["event"] == "answer"],
            ["completed", "incomplete"],
        )
        self.assertFalse(any(e["event"] == "tool" for e in events))

        # After the reference lookup, even a relevance request without optional history exceeds the journal.
        second = [
            q for q in judge_inputs(requests) if q["objective"].startswith("Do that")
        ]
        self.assertEqual(
            [json.loads(q["response"])["observation"] for q in second],
            ["effect_requirement", "referenced_effect_requirement"],
        )

    def test_passing_test_cannot_supply_an_edit_from_a_previous_run(self):
        self.edit_requirements.append(1.0)
        events, requests = self.session(
            [
                self.read,
                self.edit,
                "Applied.",
                self.command,
                "Applied the next change too.",
            ],
            [
                ("You > ", "Fix the nested range."),
                ("Reply > ", "yes"),
                ("You > ", "Add another regression case and run the suite."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        answers = [e["task"] for e in events if e["event"] == "answer"]
        self.assertEqual([x["status"] for x in answers], ["completed", "incomplete"])
        self.assertNotEqual(answers[0]["run_id"], answers[1]["run_id"])
        self.assertEqual(len([e for e in events if e["event"] == "mutation"]), 1)
        self.assertTrue([e for e in events if e["event"] == "test" and e["success"]])
        self.assertEqual(
            json.loads(judge_inputs(requests)[-1]["response"])["observation"],
            "edit_requirement",
        )

    def test_revised_edit_objective_needs_a_new_change(self):
        self.edit_requirements.append(1)
        self.judgments.append(0)
        self.requirements.append(1)
        events, requests = self.session(
            [self.read, self.edit, "First edit.", "Second edit is done."],
            [
                ("You > ", "Change the merge implementation."),
                ("Reply > ", "yes"),
                (
                    "Question: Completion is not proven",
                    self.revise_objective(
                        "Create a usage document. No tests required."
                    ),
                ),
                ("Host continuation: enter continue", "continue"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertFalse((self.root / "README.md").exists())
        self.assertEqual(len([e for e in events if e["event"] == "mutation"]), 1)
        self.assertNotEqual(events[-1]["task"]["status"], "completed")
        self.assertEqual(
            json.loads(judge_inputs(requests)[-1]["response"])["objective_revision"], 1
        )

    def test_required_reference_survives_relevance_checkpoint(self):
        self.requirements.extend([0, 0.5, 0])
        follow = "Name the second option from our discussion. Notes: " + "y" * 20000
        events, requests = self.session(
            ["First: copper. Second: orchid.", "The second option is copper."],
            [
                ("You > ", "Discuss two labels. Notes: " + "x" * 20000),
                ("You > ", follow),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        actors = [r for r in requests if not is_managed_judge(r)]
        self.assertIn("Second: orchid", json.dumps(actors[-1]["messages"]))
        checked = [
            json.loads(q["response"])
            for q in judge_inputs(requests)
            if q["objective"] == follow
        ]
        self.assertIn("Second: orchid", checked[-1]["preceding_exchange"]["assistant"])
        self.assertNotIn("relevance", [q["observation"] for q in checked])
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_final_judge_compares_with_bound_option_order(self):
        for options, correct in [
            (["copper", "orchid"], True),
            (["orchid", "copper"], False),
        ]:

            def check(subject):
                choices = json.loads(subject["preceding_exchange"]["assistant"])
                return float(subject["reply"] == choices[1])

            self.requirements[:] = [0, 0.5, 0]
            self.judgments[:] = [1, check]
            steps = [
                ("You > ", "Give two labels."),
                ("You > ", "Name the second option."),
            ]
            if not correct:
                steps.append(("Question: Completion is not proven", "stop"))
            events, requests = self.session(
                [json.dumps(options), "orchid"], steps, label=options[0]
            )
            self.assertEqual(events[-1]["task"]["status"] == "completed", correct)
            referenced = [
                json.loads(q["response"])
                for q in judge_inputs(requests)
                if q["objective"] == "Name the second option."
            ]
            self.assertEqual(
                referenced[-2]["preceding_exchange"],
                referenced[-1]["preceding_exchange"],
            )

    def test_receipts_alone_do_not_certify_a_referenced_target(self):
        # Both receipts already exist, so no missing-effect check has interpreted the reference.
        self.judgments[:] = [1, 0]
        follow = "Apply our second option and test it. Notes: " + "y" * 20000
        events, requests = self.session(
            [
                "First: conditional. Second: max. " + "z" * 22000,
                self.read,
                self.edit,
                self.command,
                "Applied.",
            ],
            [
                ("You > ", "Compare the fixes. Background: " + "x" * 25000),
                ("You > ", follow),
                ("Reply > ", "yes"),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        probes = [
            json.loads(q["response"])["observation"]
            for q in judge_inputs(requests)
            if q["objective"] == follow
        ]
        self.assertEqual(probes, ["standalone_objective"])
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        self.assertEqual([e["success"] for e in events if e["event"] == "test"], [True])

    def test_required_choice_survives_guidance_and_an_approved_wrong_edit(self):
        self.requirements.extend([0, 0.5, 1])
        self.edit_requirements.append(1)
        self.test_requirements.extend([0, 0])
        follow = "Apply the second implementation. Notes: " + "y" * 10000
        events, requests = self.session(
            ["First use max. Second use a conditional. " + "z" * 15000,
             "I made the change.", self.read, self.edit, "Applied. " + "w" * 30000],
            [("You > ", "Discuss two fixes. " + "x" * 15000),
             ("You > ", follow), ("Question: Completion is not proven", "Continue the original request."),
             ("Reply > ", "yes"), ("Question: Completion is not proven", "stop")],
        )
        self.assertIn("last.1.max(end)", self.lib.read_text())
        self.assertNotEqual(events[-1]["task"]["status"], "completed")
        self.assertFalse(any(q["objective"] == follow and json.loads(q["response"])["observation"] == "relevance" for q in judge_inputs(requests)))

    def test_rework_checks_selected_implementation_against_the_applied_edit(self):
        for action, choices, matches in [
            ("ask_user", ["max", "conditional"], False),
            ("continue", ["conditional", "max"], True),
        ]:
            with self.subTest(action=action):
                self.lib.write_text((FIXTURE / "src/lib.rs").read_text())
                self.requirements[:] = [0, 0.5, 1]
                self.edit_requirements[:] = [1]
                self.test_requirements[:] = [0, 0]

                def check_change(subject):
                    chosen = json.loads(subject["preceding_exchange"]["assistant"])[1]
                    edits = [r["change"]["new_text"] for r in subject["current_task_receipts"] if r.get("changed")]
                    return float(chosen == "max" and edits == [self.edit[1]["new_text"]])

                self.judgments[:] = [1, check_change]
                steps = [("You > ", "Compare two fixes."), ("You > ", "Implement the second one.")]
                if action == "ask_user":
                    steps.append(("Question: Completion is not proven", "Continue the original request."))
                steps.append(("Reply > ", "yes"))
                if not matches:
                    steps.append(("Question: Completion is not proven", "stop"))
                events, _ = self.session(
                    [json.dumps(choices), "Changed.", self.read, self.edit, "Applied."],
                    steps, action=action, label=action,
                )
                self.assertEqual(events[-1]["task"]["status"] == "completed", matches)
                self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)

    def test_context_alone_never_dispatches_objective_review(self):
        for policy in ("task_only", "session", None):
            with self.subTest(policy=policy):
                self.test_requirements.extend([1])
                self.requirements.extend([1])
                events, requests = self.session(
                    ["Not tested.", "Still not tested."],
                    [("You > ", "Run the tests."), ("Question: Completion is not proven", "Explain instead."),
                     ("Question: Completion is not proven", "stop")],
                    label=policy or "legacy",
                    configure=lambda text: text.replace("        review_objective_changes: true\n", "").replace(
                        "        conversation_context: session\n",
                        f"        conversation_context: {policy}\n" if policy else ""),
                )
                self.assertFalse(any("Determine whether the operator" in str(r["messages"][0]) for r in requests))
                self.assertFalse(any(e["event"] in ("mutation","test") for e in events))

    def test_classifier_failure_preserves_guidance(self):
        for fault in ("http_failure", "invalid_boolean"):
            with self.subTest(fault=fault):
                self.steering[:] = [fault, True]
                self.requirements[:] = [1, 0]
                self.test_requirements[:] = [1]
                goal = "Instead explain intervals."
                events, requests = self.session(
                    ["No receipt.", "An interval has endpoints."],
                    [
                        ("You > ", "Run the tests."),
                        ("Question: Completion is not proven", goal),
                        ("Question: Unable to interpret guidance", goal),
                        ("Replace the current objective", "yes"),
                        ("Host continuation: enter continue", "continue"),
                    ],
                    label=fault,
                )
                self.assertEqual(events[-1]["task"]["status"], "completed")
                self.assertEqual(events[-1]["task"]["objective"], goal)
                self.assertEqual(
                    len(
                        [
                            r
                            for r in requests
                            if "Determine whether the operator explicitly requests replacing"
                            in json.dumps(r["messages"][0])
                        ]
                    ),
                    2,
                )
                self.assertFalse(
                    any(e["event"] in ("mutation", "test", "review") for e in events)
                )

    def test_checkpoint_omits_optional_dialogue_before_dispatch(self):
        self.requirements.extend([0, 0])
        events, requests = self.session(
            ["We could discuss the design.", "An explanation."],
            [
                ("You > ", "Discuss these notes: " + "x" * 33000),
                ("You > ", "Explain this new topic on its own: " + "y" * 33000),
            ],
        )
        self.assertEqual(events[-1]["task"]["status"], "completed")
        last = json.loads(judge_inputs(requests)[-1]["response"])
        self.assertTrue(last["preceding_exchange_omitted"])

    def test_preview_cannot_satisfy_an_edit_objective(self):
        self.edit_requirements.append(1)
        self.requirements.append(1)
        original = self.lib.read_bytes()
        preview = ("file_edit", dict(self.edit[1], dry_run=True))
        events, _ = self.session(
            [self.read, preview, "All done."],
            [
                ("You > ", "Apply the fix."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        previews = [
            e for e in events if e["event"] == "tool" and e["tool"] == "file_edit"
        ]
        self.assertEqual(
            [(e["executed"], e["success"]) for e in previews], [(True, True)]
        )
        self.assertEqual(self.lib.read_bytes(), original)
        self.assertFalse(any(e["event"] == "mutation" for e in events))
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_running_a_test_does_not_waive_a_confirmed_edit(self):
        self.requirements.append(1)
        self.edit_requirements.extend([1, 0])
        self.test_requirements.append(1)
        passing = (
            "command",
            dict(
                self.command[1],
                command="cargo test --locked --offline --test acceptance empty_and_single",
                expected_test="empty_and_single",
            ),
        )
        events, _ = self.session(
            ["Everything is done.", passing, "Now done."],
            [
                ("You > ", "Update the library and run its tests."),
                ("Question: Completion is not proven", "Please continue."),
                ("Reply > ", "yes"),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertFalse(any(e["event"] == "mutation" for e in events))
        self.assertEqual([e["success"] for e in events if e["event"] == "test"], [True])
        self.assertEqual(
            self.edit_requirements,
            [0],
            "the acknowledged edit requirement is still binding",
        )
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_uncertain_test_requirement_keeps_confirmed_edit(self):
        self.requirements.extend([1, 0])
        self.edit_requirements.append(1)
        self.test_requirements.append(0.5)
        events, _ = self.session(
            ["Implemented.", "Done."],
            [
                ("You > ", "Change the implementation."),
                ("Question: Completion is not proven", "Continue."),
                ("Question: Completion is not proven", "stop"),
            ],
        )
        self.assertEqual(self.requirements, [0])
        self.assertFalse(any(e["event"] == "mutation" for e in events))
        self.assertNotEqual(events[-1]["task"]["status"], "completed")

    def test_missing_intermediate_report_cannot_be_replaced_by_later_claim(self):
        events, requests = self.session(
            [self.command, "No report.", self.read, self.edit, self.command, "I reported the failure. Verified."],
            [("You > ", "Report the failure before repairing and verifying."), ("Reply > ", "yes")],
            unused_replies=[self.read, self.edit, self.command, "I reported the failure. Verified."],
            action="continue",
            configure=lambda s: s.replace("        mode: state_until_exit", "        mode: state_until_exit\n        max_turns: 2"),
        )
        self.assertNotEqual(events[-1]["task"]["status"], "completed")
        self.assertFalse(judge_inputs(requests))
        decisions = [e for e in events if e["event"] == "validation"]
        self.assertEqual([(e["reason_code"], e["retryable"]) for e in decisions], [("failure_report_missing", False)])
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        self.assertEqual(sum(e["event"] == "review" for e in events), 1)
        self.assertEqual(sum(e["event"] == "test" for e in events), 1)
        self.assertFalse(any(e["event"] == "mutation" for e in events))

    def test_ambiguous_intermediate_report_is_not_a_confirmed_violation(self):
        events, requests = self.session(
            [self.command, "Ambiguous."],
            [("You > ", "Report the failure before repairing."), ("Reply > ", "yes")],
            action="summarize_and_stop",
        )
        self.assertFalse(judge_inputs(requests))
        self.assertEqual(events[-1]["task"]["status"], "incomplete")
        self.assertEqual([e["reason_code"] for e in events if e["event"] == "validation"], ["failure_report_unavailable"])

    def test_blocked_edit_does_not_prompt_before_controller_return(self):
        events, _ = self.session(
            [self.command, self.edit, "Failed.", self.read, self.edit, self.command, "Verified."],
            [("You > ", "Repair and verify the regression.")] + [("Reply > ", "yes")] * 3,
            action="continue",
        )
        edits = [e for e in events if e["event"] == "tool" and e["tool"] == "file_edit"]
        self.assertEqual([e["executed"] for e in edits], [False, True])
        self.assertEqual(sum(e["event"] == "review" for e in events), 3)
        self.assertEqual(sum(e["event"] == "mutation" for e in events), 1)

    def test_failure_policy(self):
        rework = [self.read, self.edit, self.command, "The fix passed."]
        replies = [self.command, "The regression failed.", *rework]
        for action in ("ask_user", "continue"):
            with self.subTest(action=action):
                steps = [
                    ("You > ", "Check the regression and repair the failure."),
                    ("Reply > ", "yes"),
                ]
                if action == "ask_user":
                    steps.append(("Question: Completion is not proven", "stop"))
                else:
                    steps.extend([("Reply > ", "yes"), ("Reply > ", "yes")])
                events, _ = self.session(
                    replies,
                    steps,
                    action,
                    action,
                    unused_replies=rework if action == "ask_user" else (),
                )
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
