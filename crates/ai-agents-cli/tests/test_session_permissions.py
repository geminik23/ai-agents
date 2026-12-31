"""Linux repository permission acceptance with AI_AGENTS_CLI_BIN pointing at the development binary.

Only with explicit permission, set AI_AGENTS_PERMISSION_EFFECTS=1 to run real local Python and touch
processes and edit a synthetic file in disposable directories. No external model is contacted.
"""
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
    if scenario in ('review', 'denied', 'ask', 'remember', 'failed', 'argv', 'cwd', 'clear'):
        args.extend(['--trusted-workspace', policy])
    env = {key: os.environ[key] for key in ('PATH', 'HOME')}
    env.update(OPENAI_API_KEY='offline-test', RUST_LOG='off', TERM='xterm-256color')
    with terminal_session() as (master, slave, setup):
        before = termios.tcgetattr(slave)
        proc = subprocess.Popen(args, cwd=root, env=env, stdin=slave, stdout=slave, stderr=slave, preexec_fn=setup)
        tty = Terminal(master, tui)
        try:
            tty.wait(r'Ask \| 0 remembered')
            if scenario in ('argv', 'cwd', 'clear'):
                tty.mode('remember', r'Remember \| 0 remembered')
                tty.send('First check.')
                code = tty.wait(r'remember ([a-f0-9]{10})', fresh=True)[1]
                tty.send('remember ' + code)
                tty.wait('First result')
                if scenario == 'clear':
                    tty.send('/permissions clear')
                    tty.wait(r'Remember \| 0 remembered')
                tty.send('Changed request.')
                tty.wait('DECISION' if tui else 'Reply >')
                tty.send('no')
                tty.wait('Type a message' if tui else 'You >')
            elif scenario in ('ask', 'remember', 'failed'):
                if scenario != 'ask':
                    tty.mode('remember', r'Remember \| 0 remembered')
                tty.send('First check.')
                if scenario != 'ask':
                    code = tty.wait(r'remember ([a-f0-9]{10})', fresh=True)[1]
                    tty.send('remember ' + code)
                else:
                    tty.wait('DECISION' if tui else 'Reply >')
                    tty.send('yes')
                tty.wait('First result')
                if scenario != 'ask':
                    (root / 'input.txt').write_text('B')
                tty.send('Second check.')
                if scenario == 'ask':
                    tty.wait('DECISION' if tui else 'Reply >')
                    tty.send('yes')
                if scenario == 'failed':
                    tty.wait('Completion is not proven')
                    tty.send('stop')
                else:
                    tty.wait('Second result')
                if scenario == 'remember':
                    tty.send('/permissions list')
                    grant = tty.wait(r'([a-f0-9-]{36}) "python[^" ]*"')[1]
                    tty.send('/permissions revoke ' + grant)
                    tty.wait(r'Remember \| 0 remembered')
                if scenario != 'failed':
                    tty.send('Third check.')
                    tty.wait('DECISION' if tui else 'Reply >')
                    tty.send('no')
                tty.wait('Type a message' if tui else 'You >')
            elif scenario == 'full':
                tty.mode('full ' + policy, r'Trusted Local \| FULL ACCESS')
                tty.send('Run and edit.')
                tty.wait('Both finished')
                tty.send('/permissions ask')
                tty.wait(r'Restricted \| Ask')
                tty.send('Review another edit.')
                tty.wait('DECISION' if tui else 'Reply >')
                tty.send('no')
                tty.wait('Type a message' if tui else 'You >')
            elif scenario == 'denied':
                tty.send('Check while asking.')
                tty.wait('Denied at default')
                tty.mode('remember', r'Remember \| 0 remembered')
                tty.send('Check while remembering.')
                tty.wait('Denied while remembering')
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
                denied = ('command', {'argv': ['denied-fixture'], 'cwd': str(root)})
                replies = [denied, 'Denied at default.', denied, 'Denied while remembering.', denied, 'Not executed.']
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
                self.assertEqual(len(tools), 3)
                for tool in tools:
                    self.assertFalse(tool['executed'])
                    self.assertIsNone(tool['host_confirmation'])
                    self.assertEqual(tool['policy_outcome'], 'deny')
                return
            actual = [e for e in events if e['event'] == 'tool' and e['tool'] == 'file_write']
            self.assertEqual(len(actual), 1)
            self.assertTrue(actual[0]['executed'] and actual[0]['success'])
            self.assertEqual(actual[0]['approval']['reason'], 'full_access')
            schemas = [t['function']['parameters']['required'] for r in requests for t in r.get('tools',[]) if t['function']['name']=='command']
            self.assertNotIn('expected_test', schemas[0])
            self.assertIn('expected_test', schemas[-1])

    @unittest.skipUnless(os.environ.get('AI_AGENTS_PERMISSION_EFFECTS') == '1',
                         'requires explicit permission for real process and edit effects')
    def test_disposable_effects(self):
        binary = str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve())
        for tui in (False, True):
            for scenario in ('ask', 'remember', 'failed', 'full'):
                with self.subTest(tui=tui, scenario=scenario), tempfile.TemporaryDirectory() as folder:
                    base = Path(folder)
                    root = base / 'project'
                    root.mkdir()
                    (base / 'operator.json').write_text('{}')
                    source = root / 'input.txt'
                    source.write_text('A')
                    marker = base / 'observed'
                    (root / 'probe.py').write_text(
                        "from pathlib import Path\n"
                        "with Path('../observed').open('a') as out:\n"
                        "    out.write(Path('input.txt').read_text())\n"
                    )
                    argv = [sys.executable, '-I', '-B', 'probe.py']
                    if scenario == 'full':
                        argv = ['/usr/bin/touch', str(marker)]
                    action = ('command', {'argv': argv, 'cwd': str(root)})
                    outcome = [{'kind': 'exit', 'argv': argv, 'cwd': str(root),
                                'count': 1, 'success': True, 'report': False}]
                    if scenario == 'full':
                        outcomes = {'Run and edit.': outcome}
                        # Run on the edited revision: a subsequent edit invalidates evidence of a prior exit.
                        replies = [('file_read', {'path': str(source)}),
                                   ('file_edit', {'path': str(source), 'old_text': 'A', 'new_text': 'B'}),
                                   action, 'Both finished.', ('file_read', {'path': str(source)}),
                                   ('file_edit', {'path': str(source), 'old_text': 'B', 'new_text': 'C'})]
                    elif scenario == 'failed':
                        with (root / 'probe.py').open('a') as probe:
                            probe.write("if Path('input.txt').read_text() != 'A': raise SystemExit(1)\nprint('case passed')\n")
                        (base / 'operator.json').write_text(json.dumps({'checks': [{
                            'id': 'probe', 'argv': argv,
                            'evidence': {'type': 'stdout_line', 'line': 'case passed'},
                        }]}))
                        check = [{'kind': 'check', 'id': 'probe', 'count': 1}]
                        outcomes = {'First check.': check, 'Second check.': check}
                        replies = [action, 'First result.', action, 'The earlier test passed.']
                    else:
                        outcomes = {'First check.': outcome, 'Second check.': outcome}
                        replies = [action, 'First result.', action, 'Second result.', action]
                    with fixture.local_model(replies, [], [], [], [], [], [], outcomes) as url:
                        (base / 'agent.yaml').write_text(fixture.local_chat_recipe(url, native=True))
                        run_in_supervisor(exercise, binary, str(root), tui, scenario)
                    self.assertFalse(replies)
                    events = [json.loads(row) for row in (base / 'results/events.jsonl').read_text().splitlines()]
                    reviews = [e for e in events if e['event'] == 'review']
                    if scenario == 'failed':
                        self.assertEqual(len(reviews), 1)
                        self.assertEqual(marker.read_text(), 'AB')
                        checks = [e for e in events if e['event'] == 'test']
                        self.assertEqual([e['verified'] for e in checks], [True, False])
                        self.assertEqual([json.loads(e['output'])['exit_code'] for e in checks], [0, 1])
                        self.assertNotEqual(events[-1]['task']['status'], 'completed')
                        continue
                    # Each sequence ends with a separately rejected operation.
                    self.assertEqual(len(reviews), {'ask': 3, 'remember': 2, 'full': 1}[scenario])
                    if scenario == 'full':
                        first = next(e for e in events if e['event'] == 'answer')
                        self.assertEqual(first['task']['status'], 'completed')
                        self.assertEqual(reviews[0]['proposal']['name'], 'file_edit')
                        self.assertEqual(reviews[0]['proposal']['args']['new_text'], 'C')
                    decisions = [e['host_confirmation'] for e in events
                                 if e['event'] == 'tool' and e['executed']
                                 and e['tool'] in ('file_edit', 'command')]
                    self.assertEqual(decisions, {'ask': [None, None], 'remember': [None, 'remembered_command'],
                                                 'full': ['full_access', 'full_access']}[scenario])
                    commands = [e for e in events if e['event'] == 'command']
                    self.assertEqual(len(commands), 1 if scenario == 'full' else 2)
                    self.assertTrue(all(e['success'] for e in commands))
                    self.assertEqual(marker.read_text(), {'ask': 'AA', 'remember': 'AB', 'full': ''}[scenario])
                    mutations = [e for e in events if e['event'] == 'mutation']
                    self.assertEqual(len(mutations), int(scenario == 'full'))
                    if scenario == 'full':
                        self.assertEqual(source.read_text(), 'B')

    @unittest.skipUnless(os.environ.get('AI_AGENTS_PERMISSION_EFFECTS') == '1',
                         'requires explicit permission for real process effects')
    def test_command_scope(self):
        binary = str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve())
        for tui in (False, True):
            for scenario in ('argv', 'cwd', 'clear'):
                with self.subTest(tui=tui, scenario=scenario), tempfile.TemporaryDirectory() as folder:
                    base = Path(folder)
                    root = base / 'project'
                    (root / 'sub').mkdir(parents=True)
                    (base / 'operator.json').write_text('{}')
                    marker = base / 'calls'
                    argv = [sys.executable, '-I', '-B', '-c',
                            "import sys; open(sys.argv[1], 'a').write('x')", str(marker)]
                    first = {'argv': argv, 'cwd': str(root)}
                    second = dict(first)
                    if scenario == 'argv':
                        second['argv'] = [*argv, 'other']
                    if scenario == 'cwd':
                        second['cwd'] = str(root / 'sub')
                    outcome = {'kind': 'exit', **first, 'count': 1, 'success': True, 'report': False}
                    replies = [('command', first), 'First result.', ('command', second)]
                    with fixture.local_model(replies, [], [], [], [], [], [], {'First check.': [outcome]}) as url:
                        (base / 'agent.yaml').write_text(fixture.local_chat_recipe(url, native=True))
                        run_in_supervisor(exercise, binary, str(root), tui, scenario)
                    self.assertFalse(replies)
                    self.assertEqual(marker.read_text(), 'x')
                    events = [json.loads(row) for row in (base / 'results/events.jsonl').read_text().splitlines()]
                    reviews = [e['proposal']['args'] for e in events if e['event'] == 'review']
                    self.assertEqual([(r['argv'], r['cwd']) for r in reviews],
                                     [(r['argv'], r['cwd']) for r in (first, second)])

    def test_redirected_input_cannot_elevate(self):
        binary = str(Path(os.environ['AI_AGENTS_CLI_BIN']).resolve())
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            root = base / 'work'
            root.mkdir()
            policy = base / 'operator.json'
            policy.write_text('{}')
            agent = base / 'agent.yaml'
            requests = []
            with fixture.local_model([], requests, [], [], [], [], [], {}) as url:
                agent.write_text(fixture.local_chat_recipe(url, native=True))
                output = subprocess.run(
                    [binary, 'run', str(agent), '--plain', '--share-workspace'], cwd=root,
                    input=f'/permissions full {policy}\n/permissions remember\n/permissions\n/quit\n',
                    capture_output=True, text=True, timeout=20, check=True,
                    env={'HOME': os.environ['HOME'], 'PATH': os.environ['PATH'], 'OPENAI_API_KEY': 'offline-test'},
                )
            self.assertEqual(output.stdout.count('interactive terminal required'), 2)
            self.assertIn('Restricted | Ask | 0 remembered', output.stdout)
            self.assertFalse(requests)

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
