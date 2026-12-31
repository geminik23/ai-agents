"""Development CLI with a loopback model, an isolated project, and no command or mutation requests."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import termios

import time
import unittest

from test_session_permissions import Terminal, fixture
from tui_pty import assert_terminal_restored, run_in_supervisor, terminal_session

RECIPE = fixture.YAML.with_name('repository-autonomous.yaml')


def exercise(binary, folder, tui):
    base = Path(folder)
    args = [binary, 'run', str(base / 'agent.yaml'), '--share-workspace', '--workspace-target', 'notes.md']
    if not tui:
        args.append('--plain')
    env = {key: os.environ[key] for key in ('PATH', 'HOME')}
    env.update(OPENAI_API_KEY='offline-test', RUST_LOG='off', TERM='xterm-256color')
    with terminal_session() as (master, slave, setup):
        before = termios.tcgetattr(slave)
        proc = subprocess.Popen(args, cwd=base / 'project', env=env, stdin=slave, stdout=slave,
                                stderr=slave, preexec_fn=setup)
        try:
            tty = Terminal(master, False)
            for consent in ('retain', 'compact', 'explore'):
                tty.wait('Type ' + consent)
                tty.send(consent)
            tty = Terminal(master, tui)
            tty.wait(r'Ask \| 0 remembered')
            tty.send('/explore ask 1 Locate the marker')
            tty.wait('#1 accepted')
            # The second worker request has received actual file text. It cannot finish until released.
            limit = time.monotonic() + 12
            while not (base / 'entered').exists():
                if time.monotonic() > limit:
                    raise AssertionError('worker never read its selected file')
                time.sleep(0.02)
            for question, reply in [('Question one', 'First answer'), ('Question two', 'Second answer')]:
                tty.send(question)
                tty.wait(reply)
            tty.send('/explore status 1')
            tty.wait('Running')
            (base / 'release').touch()
            tty.wait(r'#1 target 1: 1 reads; lines 1-2')
            assert 'private-marker' not in tty.stream
            tty.send('/explore budget')
            tally = tty.wait(r'Shared calls: models (\d+) tools 1 commands 0')
            assert int(tally[1]) >= 4
            if tui:
                os.write(master, b'\x03')
            else:
                tty.send('/quit')
            assert proc.wait(timeout=10) == 0
            assert_terminal_restored(before, slave)
        finally:
            (base / 'release').touch()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@unittest.skipUnless(sys.platform == 'linux' and os.environ.get('AI_AGENTS_CLI_BIN'), 'requires Linux CLI')
class RepositoryExplore(unittest.TestCase):
    def run_terminal(self, tui):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            project = base / 'project'
            project.mkdir()
            target = project / 'notes.md'
            target.write_text('first\nprivate-marker\n')
            requests = []
            def after_read(request):
                self.assertIn('private-marker', json.dumps(request['messages']))
                (base / 'entered').touch()
                limit = time.monotonic() + 40
                while not (base / 'release').exists():
                    if time.monotonic() > limit:
                        raise AssertionError('foreground did not finish')
                    time.sleep(0.02)
                return 'Untrusted worker answer'
            replies = [('file_read', {'path': str(target)}), after_read, 'First answer', 'Second answer']
            goals = {(q, 'changes'): {'change': False, 'repair': False, 'paths': [], 'contains': {}}
                     for q in ('Question one', 'Question two')}
            with fixture.local_model(replies, requests, [], [], [], [], [], goals) as url:
                model = {'provider': 'openai-compatible', 'model': 'fixture', 'base_url': url,
                         'function_calling': True, 'tool_choice': 'auto'}
                source, n = re.subn(r'^llm: .*', 'llm: ' + json.dumps(model), RECIPE.read_text(), flags=re.M)
                self.assertEqual(n, 1)
                (base / 'agent.yaml').write_text(source)
                run_in_supervisor(exercise, str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve()), folder, tui)
            self.assertFalse(replies)
            self.assertEqual({t['function']['name'] for t in requests[0]['tools']}, {'file_read', 'grep'})
            self.assertNotIn('private-marker', json.dumps(requests[2:]))
            self.assertNotIn('/explore', json.dumps(requests))
            self.assertEqual(target.read_text(), 'first\nprivate-marker\n')

    def test_disabled_control_is_local(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            requests = []
            with fixture.local_model([], requests, [], [], [], [], [], {}) as url:
                recipe = fixture.local_chat_recipe(url, native=True)
                (base / 'agent.yaml').write_text(fixture.RepositorySession.repository_tools(recipe, ['file_read']))
                binary = str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve())
                args = [binary, 'run', str(base / 'agent.yaml'), '--plain', '--share-workspace']
                result = subprocess.run(args, cwd=base, input='/explore find 1 private-pattern\n/quit\n',
                                        capture_output=True, text=True, timeout=15,
                                        env={'PATH': os.defpath, 'OPENAI_API_KEY': 'offline-test'})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('Not enabled; no input sent', result.stdout)
                self.assertFalse(requests)

    def test_plain(self):
        self.run_terminal(False)

    def test_tui(self):
        self.run_terminal(True)
