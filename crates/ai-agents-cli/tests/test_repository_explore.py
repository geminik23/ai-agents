"""Loopback CLI investigations with a held reader and explicitly rejected foreground effects."""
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


def exercise(binary, folder, tui, review=False, transition=False):
    base = Path(folder)
    args = [binary, 'run', str(base / 'agent.yaml'), '--share-workspace', '--workspace-target', 'notes.md']
    if not tui:
        args.append('--plain')
    if review:
        args.extend(['--results', str(base / 'results')])
        if not transition:
            args.extend(['--trusted-workspace', str(base / 'operator.json')])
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
            if transition:
                if not tui:
                    tty.send('\x1b[200~문서\n/quit\nyes\n/permissions full\x1b[201~')
                    tty.wait('pasted terminal input discarded')
                tty.mode('full ' + str(base / 'operator.json'), r'Trusted Local \| FULL ACCESS')
            tty.send('/explore ask 1 Locate the marker')
            tty.wait('#1 accepted')
            # The second worker request has received actual file text. It cannot finish until released.
            limit = time.monotonic() + 12
            while not (base / 'entered').exists():
                if time.monotonic() > limit:
                    raise AssertionError('worker never read its selected file')
                time.sleep(0.02)
            tty.send('Question one')
            tty.wait('First answer')
            if transition:
                tty.send('/permissions ask')
                tty.wait(r'Restricted \| Ask')
                tty.mode('remember', r'Restricted \| Remember')
            tty.send('Question two')
            tty.wait('Second answer')
            tty.send('/explore status 1')
            tty.wait('Running')
            if review:
                tty.send('Review only.')
                decision = tty.wait(r'DECISION (\d+)' if tui else 'Reply >')
                if transition:
                    if tui:
                        os.write(master, b'\x07')
                    else:
                        tty.send('/permissions full')
                        tty.wait('wait for an idle conversation')
                        tty.send('/permissions ask')
                    tty.wait(r'Restricted \| Ask')
                if tui:
                    os.write(master, b'n')
                    os.write(master, b'\x1b')
                    # The hint is also visible behind a decision. Wait for the actual hidden frame
                    # before sending a slash command or the terminal can decode Esc + slash as Alt.
                    tty.wait(r'(?s)\A(?!.*DECISION).*Ctrl\+P pending')
                tty.send('/task dashboard #1')
                tty.wait(r'(?s)Independent #1 revision \d+: Running.*Usage warning: conversation token threshold reached.*Selected observed window: provider calls 1\b')
                (base / 'release').touch()
                if not tui:
                    limit = time.monotonic() + 8
                    while time.monotonic() < limit:
                        tty.send('/task dashboard #1')
                        # The worker can finish between sampling and the final disclosure check.
                        # A withheld frame is not a receipt. Request a fresh view within the same wait.
                        state = tty.wait(r'Delivery: (NotReady|Pending)|Dashboard unavailable')[1]
                        if state == 'Pending':
                            break
                    assert state == 'Pending'
                else:
                    tty.wait('Delivery: Pending')
                assert '#1 target 1:' not in tty.stream
                if tui:
                    os.write(master, b'\x10')
                    tty.wait('DECISION ' + decision[1])
                    tty.send('o')  # The hidden draft already contains n.
                else:
                    tty.send('no')
            else:
                (base / 'release').touch()
            tty.wait(r'#1 target 1: 1 reads; lines 1-2')
            assert 'private-marker' not in tty.stream
            tty.send('/explore budget')
            tools = 2 if transition else 1
            tally = tty.wait(rf'Shared calls: models (\d+) tools {tools} commands 0')
            assert int(tally[1]) >= 4
            if transition:
                tty.send('/new')
                tty.wait('New conversation started')
                tty.send('/permissions')
                tty.wait(r'Restricted \| Ask \| 0 remembered')
                tty.send('/explore status 1')
                tty.wait('Request rejected')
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
    def run_terminal(self, tui, review=False, transition=False):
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
            if review:
                (base / 'operator.json').write_text('{}')
                if transition:
                    draft = project / 'draft.txt'
                    draft.write_text('unchanged')
                    replies.extend([('file_read', {'path': str(draft)}),
                                    ('file_edit', {'path': str(draft), 'old_text': 'unchanged', 'new_text': 'denied'})])
                else:
                    replies.append(('command', {'argv': ['review-only-fixture'], 'cwd': str(project)}))
            goals = {(q, 'changes'): {'change': False, 'repair': False, 'paths': [], 'contains': {}}
                     for q in ('Question one', 'Question two')}
            with fixture.local_model(replies, requests, [], [], [], [], [], goals) as url:
                model = {'provider': 'openai-compatible', 'model': 'fixture', 'base_url': url,
                         'function_calling': True, 'tool_choice': 'auto'}
                source, n = re.subn(r'^llm: .*', 'llm: ' + json.dumps(model), RECIPE.read_text(), flags=re.M)
                self.assertEqual(n, 1)
                if review:
                    source = source.replace('  cli_host: repository', '  cli_host: repository\n  cli: {usage_warning: {tokens: 1}}')
                    source += '\nobservability: {enabled: true}\n'
                (base / 'agent.yaml').write_text(source)
                run_in_supervisor(exercise, str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve()), folder, tui, review, transition)
            if transition:
                self.assertEqual(draft.read_text(), 'unchanged')
                self.assertNotIn('/permissions', json.dumps(requests))
                schemas = [t['function']['parameters']['required'] for r in requests
                           for t in r.get('tools', []) if t['function']['name'] == 'command']
                self.assertNotIn('expected_test', schemas[0])
                self.assertIn('expected_test', schemas[-1])
            if review:
                events = [json.loads(line) for line in (base / 'results/events.jsonl').read_text().splitlines()]
                self.assertEqual(sum(e['event'] == 'review' for e in events), 1)
                self.assertFalse(any(e['event'] in ('command', 'test', 'mutation') for e in events))
                self.assertNotIn('/task dashboard', json.dumps(requests))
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

    def test_permissions_during_investigation(self):
        for tui in (False, True):
            with self.subTest(tui=tui):
                self.run_terminal(tui, review=True, transition=True)

    def test_dashboard_plain(self):
        self.run_terminal(False, True)

    def test_dashboard_tui(self):
        self.run_terminal(True, True)

    def test_plain(self):
        self.run_terminal(False)

    def test_tui(self):
        self.run_terminal(True)
