"""Linux repository permission acceptance. Run with AI_AGENTS_CLI_BIN pointing at the development binary."""
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import termios
import time
import unittest

from tui_pty import Screen, assert_terminal_restored, run_in_supervisor, terminal_session

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'examples/rust/code-agent/repository'))
import test_session as fixture


class Terminal:
    def __init__(self, master, tui):
        self.master = master
        self.tui = tui
        self.screen = Screen()
        self.stream = ''
        self.codes = set()

    def send(self, line):
        os.write(self.master, line.encode() + b'\r')

    def wait(self, pattern, fresh=False):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            if not select.select([self.master], [], [], 0.1)[0]:
                continue
            data = os.read(self.master, 65536)
            if self.tui:
                if b'\x1b[6n' in data:
                    os.write(self.master, b'\x1b[1;1R')
                self.screen.feed(data)
                self.stream = self.screen.text()
            else:
                self.stream += data.decode('utf8', 'replace')
            for match in re.finditer(pattern, self.stream):
                if fresh:
                    if match[1] in self.codes:
                        continue
                    self.codes.add(match[1])
                if not self.tui:
                    self.stream = self.stream[match.end():]
                return match
        raise AssertionError(f'missing {pattern!r}: {self.stream[-4000:]}')

    def mode(self, command, expected):
        self.send('/permissions ' + command)
        code = self.wait(r'/permissions confirm ([a-f0-9]{10})', fresh=True)[1]
        self.send('/permissions confirm ' + code)
        self.wait(expected)


def exercise(binary, workspace, tui, scenario):
    root = Path(workspace)
    policy = str(root.parent / 'operator.json')
    args = [binary, 'run', str(root.parent / 'agent.yaml'), '--share-workspace', '--results', str(root.parent / 'results')]
    if not tui:
        args.append('--plain')
    if scenario in ('review', 'denied'):
        args.extend(['--trusted-workspace', policy])
    env = {key: os.environ[key] for key in ('PATH', 'HOME')}
    env.update(OPENAI_API_KEY='offline-test', RUST_LOG='off', TERM='xterm-256color')
    with terminal_session() as (master, slave, setup):
        before = termios.tcgetattr(slave)
        proc = subprocess.Popen(args, cwd=root, env=env, stdin=slave, stdout=slave, stderr=slave, preexec_fn=setup)
        tty = Terminal(master, tui)
        try:
            tty.wait(r'Ask \| 0 remembered')
            if scenario == 'denied':
                tty.mode('full', r'Trusted Local \| FULL ACCESS')
                tty.send('Check the policy.')
                tty.wait('Not executed')
                tty.send('/new')
                tty.wait('New conversation started')
                tty.send('/permissions')
                tty.wait(r'Trusted Local \| Ask')
            elif scenario == 'controls':
                tty.send('/permissions full ' + str(root / 'agent.yaml'))
                tty.wait('invalid external operator policy')
                tty.send('/permissions full ' + policy)
                code = tty.wait(r'/permissions confirm ([a-f0-9]{10})', fresh=True)[1]
                if not tui:
                    tty.send('\x1b[200~/permissions confirm ' + code + '\x1b[201~')
                    tty.wait('pasted terminal input discarded')
                tty.send('/permissions cancel')
                tty.send('/permissions confirm ' + code)
                tty.wait('expired or incorrect confirmation')
                tty.mode('remember', r'Remember \| 0 remembered')
                tty.mode('full ' + policy, r'Trusted Local \| FULL ACCESS')
                tty.send('Preview only.')
                tty.wait('Preview complete')
                if tui:
                    os.write(master, b'\x07')
                else:
                    tty.send('/permissions ask')
                tty.wait(r'Restricted \| Ask')
                tty.send('Describe only.' if tui else '\x1b[200~Describe only.\x1b[201~')
                tty.wait('Description complete')
            else:
                tty.mode('remember', r'Remember \| 0 remembered')
                tty.send('Review only.')
                tty.wait('DECISION' if tui else 'Reply >')
                if tui:
                    os.write(master, b'\x07')
                else:
                    tty.send('/permissions full')
                    tty.wait('wait for an idle conversation')
                    tty.send('/permissions ask')
                tty.wait(r'Trusted Local \| Ask')
                tty.send('no')
                tty.wait('Type a message' if tui else 'You >')
            if tui:
                os.write(master, b'\x03')
            else:
                tty.send('/quit')
            assert proc.wait(timeout=10) == 0
            assert_terminal_restored(before, slave)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@unittest.skipUnless(sys.platform == 'linux' and os.environ.get('AI_AGENTS_CLI_BIN'), 'requires Linux development CLI')
class SessionPermissions(unittest.TestCase):
    def run_case(self, tui, scenario):
        binary = str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve())
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            root = base / 'project'
            root.mkdir()
            policy = base / 'operator.json'
            policy.write_text('{}')
            requests = []
            target = root / 'preview.txt'
            replies = [('file_write', {'path':str(target), 'content':'preview', 'dry_run':True}), 'Preview complete.', 'Description complete.']
            if scenario == 'review':
                replies = [('command', {'argv': ['review-only-fixture'], 'cwd': str(root)})]
            if scenario == 'denied':
                policy.write_text(json.dumps({'deny_programs': ['denied-fixture']}))
                replies = [('command', {'argv': ['denied-fixture'], 'cwd': str(root)}), 'Not executed.']
            with fixture.local_model(replies, requests, [], [], [], [], [], {}) as url:
                (base / 'agent.yaml').write_text(fixture.local_chat_recipe(url, native=True))
                run_in_supervisor(exercise, binary, str(root), tui, scenario)
            self.assertFalse(replies)
            self.assertFalse(target.exists())
            self.assertNotIn(str(policy), json.dumps(requests))
            self.assertNotIn('/permissions confirm', json.dumps(requests))
            events = [json.loads(line) for line in (base / 'results/events.jsonl').read_text().splitlines()]
            if scenario == 'review':
                self.assertEqual(sum(e['event'] == 'review' for e in events), 1)
                self.assertFalse(any(e['event'] in ('command', 'test', 'mutation') for e in events))
                return
            self.assertFalse(any(e['event'] == 'review' for e in events))
            if scenario == 'denied':
                tools = [e for e in events if e['event'] == 'tool']
                self.assertEqual(len(tools), 1)
                self.assertFalse(tools[0]['executed'])
                self.assertIsNone(tools[0]['host_confirmation'])
                return
            actual = [e for e in events if e['event'] == 'tool' and e['tool'] == 'file_write']
            self.assertEqual(len(actual), 1)
            self.assertTrue(actual[0]['executed'] and actual[0]['success'])
            self.assertEqual(actual[0]['approval']['reason'], 'full_access')
            schemas = [t['function']['parameters']['required'] for r in requests for t in r.get('tools',[]) if t['function']['name']=='command']
            self.assertNotIn('expected_test', schemas[0])
            self.assertIn('expected_test', schemas[-1])

    def test_plain_policy_denial_and_new_session(self):
        self.run_case(False, 'denied')

    def test_tui_policy_denial_and_new_session(self):
        self.run_case(True, 'denied')

    def test_plain_pending_review(self):
        self.run_case(False, 'review')

    def test_tui_pending_review(self):
        self.run_case(True, 'review')

    def test_plain_controls(self):
        self.run_case(False, 'controls')

    def test_tui_controls(self):
        self.run_case(True, 'controls')


if __name__ == '__main__':
    unittest.main()
