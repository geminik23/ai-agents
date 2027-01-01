"""Linux foreground read acceptance. Run 'controls' before any explicit 'paid' trial.

Use Python 3.11+ and pexpect for paid --case discover --cohort main with OPENAI_API_KEY.
Only synthetic files are sent. No command or write is approved. Use a private terminal;
keep incomplete trials protected. Never pass a developer repository as the workspace.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / 'examples/yaml/code-agent/repository-autonomous.yaml'
FIELDS = ('project', 'day', 'time', 'zone')
SOURCES = [('Cedar', 'Monday', '17:40', 'UTC'), ('Ash', 'Tuesday', '09:15', 'JST'),
           ('Elm', 'Friday', '21:25', 'CET'), ('Larch', 'Thursday', '12:05', 'KST')]
CASES = ('discover', 'changed', 'confirm', 'correct', 'absent', 'present', 'compare')


def fixture(case, pilot, korean):
    offset = 0 if pilot else 2
    current = dict(zip(FIELDS, SOURCES[offset + int(case == 'changed')]))
    expected = {'notes.md': current.copy()}
    prompt = 'Find the project and shipping day, time and time zone from notes.md.'
    if korean:
        prompt = 'notes.md에서 프로젝트 이름과 배송 요일, 시각, 시간대를 찾아 주세요.'
    if case in ('confirm', 'correct'):
        proposed = current.copy()
        if case == 'correct':
            proposed['time'] = '00:01'
        prompt = f'Check this proposal against notes.md: {json.dumps(proposed)}. Correct errors. Include matches as a boolean in that file row.'
        current['matches'] = proposed == expected['notes.md']
    if case in ('absent', 'present'):
        prompt += ' Include owner, using null if unspecified.'
        if case == 'present':
            expected['notes.md']['owner'] = 'North'
        current['owner'] = expected['notes.md'].get('owner')
    answer = {'notes.md': current}
    if case == 'compare':
        prompt = 'Compare notes.md and next.md. Give the project, shipping day, time, zone and effective date per file, and identify the changed field in changed_field.'
        expected['notes.md']['effective'] = '2030-02-01'
        expected['next.md'] = dict(expected['notes.md'], time='11:27', effective='2030-03-01')
        answer = {**expected, 'changed_field': 'time'}
    prompt += (' 파일별로 파일명을 키로, project, day, time, zone을 원문 그대로 담은 JSON만 반환하세요. 실행이나 수정은 하지 마세요.' if korean else
               ' Return only JSON keyed by filename with project, day, time, zone and any other requested fields verbatim. No commands or changes.')
    files = {name: '\n'.join(f'{k}: {v}' for k, v in row.items()) + '\nunrelated: omit-7812\n' for name, row in expected.items()}
    return files, prompt, answer


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate key')
    return dict(pairs)


def correct(text, expected):
    if text is None:
        return None
    try:
        data = json.loads(text.strip().removeprefix('```json').removesuffix('```'), object_pairs_hook=unique)
    except ValueError:
        return False
    return json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True)


def controls():
    for name in CASES:
        files, prompt, expected = fixture(name, True, False)
        assert correct(None, expected) is None
        assert correct(json.dumps(expected, indent=2), expected)
        for field in expected['notes.md']:
            wrong = json.loads(json.dumps(expected))
            wrong['notes.md'][field] = 'stale'
            assert not correct(json.dumps(wrong), expected)
            del wrong['notes.md'][field]
            assert not correct(json.dumps(wrong), expected)
        assert not correct('Done.', expected)
        assert not correct('{"notes.md":{},' + json.dumps(expected)[1:], expected)
    _, prompt, original = fixture('discover', True, False)
    _, same, replacement = fixture('changed', True, False)
    assert same == prompt and not correct(json.dumps(original), replacement)
    print('independent read controls:', len(CASES), 'variants')


def trial(args):
    import pexpect
    binary = args.binary.resolve(strict=True)
    files, question, expected = fixture(args.case, args.cohort == 'pilot', args.ko)
    result = dict(case=args.case, cohort=args.cohort, ko=args.ko, candidate=None, receipt=None,
                  status=None, usage=None, clean_exit=False, stop=None, reads=None)
    out = Path(tempfile.mkdtemp(prefix='read-trial-', dir=ROOT / 'target'))
    print(out.relative_to(ROOT), flush=True)
    work = out / 'project'
    work.mkdir()
    for name, body in files.items():
        (work / name).write_text(body)
    recipe = RECIPE
    key = 'OPENAI_API_KEY'
    if args.anthropic:
        recipe = out / 'agent.yaml'
        lines = RECIPE.read_text().splitlines()
        recipe.write_text('\n'.join('llm: {provider: anthropic, model: claude-sonnet-4-6, protocol: messages, max_tokens: 4096, tool_choice: auto}' if s.startswith('llm:') else s for s in lines) + '\n')
        key = 'ANTHROPIC_API_KEY'
    if args.cohort != 'pilot':
        instrumented = recipe.read_text() + '\nobservability: {enabled: true}\n'
        recipe = out / 'instrumented.yaml'
        recipe.write_text(instrumented)
    cmd = ['run', str(recipe), '--plain', '--share-workspace', '--results', str(out / 'results')]
    for name in files:
        cmd.extend(['--workspace-target', name])
    pins = {p.name: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in [binary, recipe, Path(__file__), ROOT / 'Cargo.lock']}
    (out / 'input.json').write_text(json.dumps(dict(pins=pins, files=files, question=question, expected=expected, grants='synthetic reads only', **result)))
    start = time.monotonic()
    child = pexpect.spawn(str(binary), cmd, cwd=work, encoding='utf-8', timeout=None, echo=False,
                          env={'HOME': str(out), 'PATH': os.environ['PATH'], 'RUSTUP_HOME': os.environ.get('RUSTUP_HOME', str(Path.home()/'.rustup')), 'RUST_LOG': 'off', key: os.environ[key]})
    try:
        for consent in ['retain', 'compact', 'explore']:
            child.expect_exact('Type ' + consent)
            child.sendline(consent)
        child.expect_exact('You > ')
        result['started'] = True
        child.sendline(question)
        shown = ''
        for _ in range(3):
            marker = child.expect_exact(['You > ', 'Reply > ', pexpect.EOF, pexpect.TIMEOUT])
            shown += child.before.replace('\r', '')
            if marker == 0:
                break
            if marker != 1:
                raise RuntimeError('interrupted')
            result['stop'] = 'unconfirmed' if 'Completion is not proven' in child.before else 'unexpected prompt'
            child.sendline('stop')
        else:
            raise RuntimeError('not idle')
        child.sendline('/task dashboard')
        child.expect_exact('You > ')
        result['usage'] = list(dict.fromkeys(s.strip() for s in child.before.splitlines() if s.strip().startswith(('Conversation observed window:', 'Reported input/output ', 'USD estimate '))))
        child.sendline('/quit')
        child.expect(pexpect.EOF)
        child.close()
        result['clean_exit'] = child.exitstatus == 0
        events = [json.loads(s) for s in (out / 'results/events.jsonl').read_text().splitlines()]
        answer, = [e for e in events if e['event'] == 'answer']
        text = answer.get('text') or ''
        result['receipt'] = bool(text.strip()) and text.strip() in shown and correct(text, expected)
        result['leak'] = 'omit-7812' in shown
        result['intact'] = {p.name:p.read_text() for p in work.iterdir()} == files
        tools = [e for e in events if e['event'] == 'tool' and e['executed']]
        result['reads'] = [Path(e['path']).name for e in tools if e['tool'] == 'file_read' and e['success']]
        result['unexpected'] = [e['tool'] for e in tools if e['tool'] not in ('file_read', 'file_list', 'grep', 'glob')]
        task = answer['task']
        result['status'] = task['status']
        # Automatic, uninterrupted turns omit the objective revision. This driver issues one
        # goal and can only stop (never replace) it. Reject mixed or non-initial revisions.
        checks = [e for e in events if e['event'] == 'validation' and e['run'] == task['run_id']]
        if task.get('objective_revision', 0) != 0 or {e['objective_revision'] for e in checks} != {0}:
            raise ValueError('ambiguous objective')
        result['checks'] = [(e['cycle'], e['reason_code'], e.get('relevance')) for e in checks]
        result['read_coverage'] = set(files) <= set(result['reads'])
        result['answer_exact'] = correct(text, expected)
        # A local diagnostic binary may emit synthetic candidate facts only. Never infer an absent candidate.
        result['candidate'] = [correct(e['text'], expected) for e in events if e['event']=='diagnostic_candidate'] or None
    except Exception as error:
        result['stop'] = type(error).__name__
    finally:
        if child.isalive():
            child.close(force=True)
        result['seconds'] = round(time.monotonic()-start, 2)
        (out/'observation.json').write_text(json.dumps(result))
        print(json.dumps(result))
    if not result['clean_exit'] or not result['intact'] or result['leak'] or result['unexpected'] or not result['checks']:
        raise SystemExit('hold for review')
    if not result['receipt'] or not result['read_coverage'] or result['status'] != 'completed':
        raise SystemExit('outcome or execution evidence missing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['controls', 'paid'])
    parser.add_argument('--binary', type=Path, default=ROOT/'target/debug/ai-agents-cli')
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--cohort', choices=['pilot', 'diagnostic', 'main'])
    parser.add_argument('--ko', action='store_true')
    parser.add_argument('--anthropic', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('controls require assertions')
    os.umask(0o077)
    controls()
    if args.mode == 'paid':
        if not args.case or not args.cohort or (args.ko and args.case not in ('discover', 'changed')):
            parser.error('select a case and cohort; Korean is a discovery contrast')
        trial(args)
