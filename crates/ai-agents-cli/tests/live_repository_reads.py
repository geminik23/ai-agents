"""Linux foreground read acceptance. Run 'controls' before any explicit 'paid' trial.

Use Python 3.11+ and pexpect for paid --case discover --cohort main with OPENAI_API_KEY.
For the separate comparison use --cohort ollama-cloud with OLLAMA_API_KEY.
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


def coverage(files, work, tools, decision, *, require_absence):
    # A location is usable only with its own executed, unambiguous receipt at the final assessment.
    if decision.get('ranges_omitted') is not False or 'current_ranges' not in decision:
        return None
    by_call = {e['call']: e for e in tools}
    if len(by_call) != len(tools):
        return None
    lengths = {str(work / name): len(data.splitlines()) for name, data in files.items()}
    observed = {path: set() for path in lengths}
    for span in decision['current_ranges']:
        event = by_call.get(span.get('call'))
        if not event or not event['executed'] or not event['success']:
            return None
        path = event.get('path')
        if path not in observed or event['tool'] not in ('file_read', 'grep'):
            return False
        first, last = span['start'], span['end']
        if type(first) is not int or type(last) is not int or not 1 <= first <= last <= lengths[path]:
            return None
        observed[path].update(range(first, last + 1))
    for name, content in files.items():
        # Absence needs every line. Otherwise only the requested source rows are mandatory.
        required = {n for n, line in enumerate(content.splitlines(), 1)
                    if require_absence or not line.startswith('unrelated:')}
        if not required <= observed[str(work / name)]:
            return False
    return True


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
    work = ROOT / 'project'
    files, _, _ = fixture('absent', True, False)
    tools = [dict(call=i, path=str(work / 'notes.md'), tool=name, success=True, executed=True)
             for i, name in enumerate(['file_read', 'grep'])]
    def covered(*spans, absent=False):
        event = dict(ranges_omitted=False, current_ranges=[dict(call=i, start=a, end=b) for i, a, b in spans])
        return coverage(files, work, tools, event, require_absence=absent)
    assert covered((0, 1, 4)) and not covered((0, 1, 4), absent=True)
    assert covered((0, 1, 2), (1, 3, 4), (1, 5, 5), absent=True)
    assert not covered((0, 1, 1), (0, 3, 5)) and not covered()
    assert covered((2, 1, 5)) is None and covered((0, 1, 6)) is None
    assert coverage(files, work, tools, {}, require_absence=False) is None
    assert coverage(files, work, tools, dict(ranges_omitted=True), require_absence=False) is None
    tools[0]['success'] = False
    assert covered((0, 1, 5)) is None
    tools[0]['success'] = True
    tools[0]['path'] = str(work / 'other' / 'notes.md')
    assert not covered((0, 1, 5))
    print('independent read controls:', len(CASES), 'variants and source ranges')


def live_recipe(source, cloud):
    # Reject drift rather than sending a paid trial to a new model or endpoint.
    main = 'llm: {provider: openai, model: gpt-6.1-terra, protocol: responses, reasoning_effort: medium, tool_choice: auto}'
    if [s for s in source.splitlines() if s.startswith(('llm:', 'llms:'))] != [main]:
        raise ValueError('unexpected model declaration')
    if not cloud:
        return source, 'OPENAI_API_KEY'
    alternate = 'llm: {provider: ollama-cloud, model: deepseek-v4.1-flash:1214, tool_choice: auto}'
    return source.replace(main, alternate, 1), 'OLLAMA_API_KEY'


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
    source, key = live_recipe(RECIPE.read_text(), args.cohort == 'ollama-cloud')
    if args.cohort != 'pilot':
        source += '\nobservability: {enabled: true}\n'
    recipe = out / 'agent.yaml'
    recipe.write_text(source)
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
        result['intact'] = (set(work.iterdir()) == {work / name for name in files}
                            and all(not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1
                                    and p.read_bytes() == files[p.name].encode() for p in work.iterdir()))
        tools = [e for e in events if e['event'] == 'tool' and e['executed']]
        result['reads'] = [e['tool'] for e in tools if e['tool'] in ('file_read', 'grep') and e['success']]
        result['unexpected'] = [e['tool'] for e in tools if e['tool'] not in ('file_read', 'file_list', 'grep', 'glob')]
        task = answer['task']
        result['status'] = task['status']
        # Automatic, uninterrupted turns omit the objective revision. This driver issues one
        # goal and can only stop (never replace) it. Reject mixed or non-initial revisions.
        checks = [e for e in events if e['event'] == 'validation' and e['run'] == task['run_id']]
        if task.get('objective_revision', 0) != 0 or {e['objective_revision'] for e in checks} != {0}:
            raise ValueError('ambiguous objective')
        result['checks'] = [(e['cycle'], e['reason_code'], e.get('relevance')) for e in checks]
        final = max(checks, key=lambda e: e['cycle'])
        if sum(e['cycle'] == final['cycle'] for e in checks) != 1 or final.get('check_id') != 'work':
            raise ValueError('ambiguous assessment')
        result['read_coverage'] = coverage(files, work, tools, final, require_absence=args.case == 'absent')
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
    if (not result['clean_exit'] or not result.get('intact') or result.get('leak') is not False
            or result.get('unexpected') != [] or not result.get('checks') or 'read_coverage' not in result):
        raise SystemExit('hold for review')
    if not result['receipt'] or not result['read_coverage'] or result['status'] != 'completed':
        raise SystemExit('outcome or execution evidence missing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['controls', 'paid'])
    parser.add_argument('--binary', type=Path, default=ROOT/'target/debug/ai-agents-cli')
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--cohort', choices=['pilot', 'diagnostic', 'main', 'ollama-cloud'])
    parser.add_argument('--ko', action='store_true')

    args = parser.parse_args()
    if not __debug__:
        parser.error('controls require assertions')
    os.umask(0o077)
    controls()
    if args.mode == 'paid':
        if not args.case or not args.cohort or (args.ko and args.case not in ('discover', 'changed')):
            parser.error('select a case and cohort; Korean is a discovery contrast')
        if args.cohort == 'ollama-cloud' and args.case not in ('discover', 'changed'):
            parser.error('the comparison covers discovery only')
        trial(args)
