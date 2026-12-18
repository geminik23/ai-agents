"""Bounded plain-CLI acceptance driver. Only run against the disposable shop."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]


class Session:
    def __init__(self, recipe, session_file, *, use_openai=False):
        root = HERE.parents[2]
        cli = os.environ.get(
            "AI_AGENTS_CLI_BIN", str(root / "target/debug/ai-agents-cli")
        )
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
            "HOME": str(Path(session_file).parent.parent),
            "ORDER_SESSION_FILE": str(session_file),
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "ORDER_LOOPBACK_KEY": "local",
        }
        if use_openai:
            env["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
        self.proc = subprocess.Popen(
            [cli, "run", str(recipe), "--plain"],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self.pending = b""

    def until(self, markers):
        end = time.monotonic() + 45
        while not any(m in self.pending for m in markers):
            if not select.select(
                [self.proc.stdout], [], [], max(0, end - time.monotonic())
            )[0]:
                raise AssertionError(
                    "CLI prompt timeout: "
                    + self.pending[-1200:].decode(errors="replace")
                )
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise AssertionError(self.pending[-1200:].decode(errors="replace"))
            self.pending += chunk
        marker = min((m for m in markers if m in self.pending), key=self.pending.index)
        before, self.pending = self.pending.split(marker, 1)
        return marker, before.decode(errors="replace")

    def send(self, s):
        self.proc.stdin.write((s + "\n").encode())

    def turn(self, text, decision=None, required=()):
        self.send(text)
        reviews = 0
        output = ""
        while True:
            marker, chunk = self.until([b"You > ", b"Approve? [y/N] "])
            output += chunk
            if marker == b"You > ":
                break
            reviews += 1
            if reviews > 1 or decision is None or not all(s in chunk for s in required):
                self.send("no")
                raise AssertionError("Unexpected approval: " + chunk[-1100:])
            self.send(decision)
        if reviews != int(decision is not None):
            raise AssertionError("Missing review: " + output[-1100:])
        return output

    def __enter__(self):
        try:
            self.until([b"You > "])
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            self.send("/quit")
            try:
                self.proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.communicate()

    def __exit__(self, *args):
        self.close()


def recipe_for(folder, url, model):
    recipe = folder / "session.yaml"
    text = (HERE / "agent.yaml").read_text()
    # Replace the complete transport; the local Chat fixture cannot serve Responses.
    lines = text.splitlines(keepends=True)
    declarations = [i for i, line in enumerate(lines) if line.startswith("llm: ")]
    if len(declarations) != 1 or "tool_choice: auto" not in lines[declarations[0]]:
        raise ValueError("Expected one native tool configuration for the order agent")
    lines[declarations[0]] = "llm: " + json.dumps({
        "provider": "openai-compatible", "model": model, "base_url": url,
        "api_key_env": "ORDER_LOOPBACK_KEY", "function_calling": True, "tool_choice": "auto",
    }) + "\n"
    recipe.write_text("".join(lines))
    return recipe
