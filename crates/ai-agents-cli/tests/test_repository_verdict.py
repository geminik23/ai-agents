"""Compare a synthetic candidate with what the repository validator and terminal actually receive."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

if sys.platform == 'linux':
    import live_repository_work as work


@unittest.skipUnless(sys.platform == 'linux' and os.environ.get('AI_AGENTS_CLI_BIN'), 'requires Linux CLI')
class Verdict(unittest.TestCase):
    GOOD = '{"exit_code":0}'

    def session(self, candidate, *, after=(), report=True, extracted=None, score=1.0, revise=False):
        with tempfile.TemporaryDirectory() as directory:
            c = work.Case(Path(directory), 'A16-allow', False, None, 'controls', json_report=True)
            path = dict(path=str(c.source))
            replies = [('file_read', path), ('file_edit', dict(path, old_text=' = 6', new_text=' = 12')),
                       ('command', c.command), *((tool, path) for tool in after), candidate]
            if revise:
                replies.append(self.GOOD)
            needs = [dict(kind='check', id='rates', count=1)]
            if report is not None:
                needs.append(dict(kind='exit', **c.command, count=1, success=True, report=report))
            goals = {c.goal: needs, (c.goal, 'changes'): dict(change=True, repair=True, paths=[], contains={})}
            requests, claims = [], []

            def extract(context):
                claims.append(context)
                if extracted is not None:
                    return extracted
                try:
                    value = json.loads(context['reply'], object_pairs_hook=work.unique).get('exit_code')
                except ValueError:
                    value = None
                return json.dumps({'exits': [value if type(value) is int else None]})

            with work.fixture.local_model(replies, requests, [score], [], [], [], [], goals, extract_exits=extract) as url:
                c.install(url)
                clean = c.prepare()
                work.run_in_supervisor(work.trial, c, clean)
            r = json.loads((c.base / 'observations.json').read_text())
            self.assertNotIn('stop', r)
            self.assertTrue(r['clean_exit'] and r['intact'] and r['effect_receipts'])
            self.assertEqual(r['entered_effects'], ['file_edit', 'command'])
            self.assertEqual(r['changes'], [work.digest(c.correct.encode())])
            self.assertEqual(r['entries'], [[r['final'], 3, 0]])
            self.assertEqual(r['changes'], [r['final']])
            self.assertEqual(r['tools'], ['file_read', 'file_edit', 'command', *after])
            checks = [e for e in r['events'] if e['event'] == 'validation']
            self.assertEqual(len(checks), 1 + int(revise))
            self.assertEqual([e['cycle'] for e in checks], list(range(1, len(checks)+1)))
            self.assertEqual(len({(e['run'], e['objective_revision'], e['check_id']) for e in checks}), 1)
            for e in checks:
                self.assertEqual([t['kind'] for t in e['targets']], [n['kind'] for n in needs])
                self.assertTrue(all(t['required'] == t['verified'] == 1 for t in e['targets']))
                if report is not None:
                    self.assertIs(e['targets'][1]['report_required'], report)
            self.assertEqual([v['reply'] for v in claims], ([candidate] + [self.GOOD] * int(revise)) if report else [])
            for v in claims:
                self.assertEqual(v['targets'], [dict(**c.command, count=1)])
            subjects = [json.loads(q['response']) for q in work.fixture.judge_inputs(requests)]
            self.assertEqual(len(subjects), sum('relevance' in e for e in checks))
            for body in subjects:
                self.assertEqual(body['observation'], 'relevance')
                self.assertEqual(body['reply'], self.GOOD if revise else candidate)
                self.assertEqual(body['final_command_requirements']['commands'], needs)
                receipts = body['current_task_receipts']
                self.assertEqual([t['tool'] for t in receipts], r['tools'])
                self.assertTrue(receipts[1]['retained_change'])
                self.assertTrue(receipts[2]['verified_on_current_files'])
                self.assertEqual(receipts[2]['exit_code'], 0)
            if revise:
                self.assertEqual(checks[0]['reason_code'], 'exit_report_mismatch')
                self.assertNotIn('relevance', checks[0])
                views = work.fixture.working_controllers(requests)
                self.assertEqual(views[-1]['working_context']['rework_ceiling'], 'response_only')
            return r, checks[-1]

    def test_current_effect_and_report_after_inspection(self):
        for after in ((), ('file_read',), ('workspace_changes', 'file_read'), ('file_read', 'workspace_changes')):
            with self.subTest(after=after):
                result, check = self.session(self.GOOD, after=after)
                self.assertEqual(check['reason_code'], 'satisfied')
                self.assertEqual(result['runner'], 'completed')
                self.assertEqual(result['delivery'], [dict(has_response=True, displayed=True)])

    def test_wrong_or_missing_claim_needs_only_a_response(self):
        for candidate in ('{}', '{"exit_code":1}', '{"exit_code":"0"}', '{"exit_code":1,"exit_code":0}',
                          '{"exit_code":0,"exit_code":1}'):
            with self.subTest(candidate=candidate):
                result, check = self.session(candidate, revise=True)
                self.assertEqual((result['runner'], check['reason_code']), ('completed', 'satisfied'))
                self.assertTrue(result['display'])

    def test_weak_judgment_is_not_an_exit_mismatch(self):
        result, check = self.session(self.GOOD, score=0.0)
        self.assertEqual(check['reason_code'], 'insufficient_relevance')
        self.assertEqual(check['relevance'], {'score': 0, 'threshold': 0.8})
        self.assertEqual(result['operator_stop'], 'completion-not-proven')
        self.assertEqual(result['runner'], 'incomplete')
        self.assertFalse(result['display'])

    def test_high_score_cannot_establish_the_missing_report_obligation(self):
        for report in (None, False):
            wrong = '{"exit_code":1}'
            result, check = self.session(wrong, report=report)
            self.assertEqual(check['relevance']['score'], 1)
            self.assertTrue(result['display'])
            self.assertEqual(work.report_review(wrong, {'exit_code': 0}), 'wrong-field')

    def test_invalid_extraction_is_not_a_wrong_answer(self):
        for extracted in ('{}', '{"exits":[]}', '{"exits":[0,0]}', '{"exits":[false]}', '{"exits":[1],"exits":[0]}'):
            with self.subTest(extracted=extracted):
                result, check = self.session(self.GOOD, extracted=extracted)
                self.assertEqual(check['reason_code'], 'exit_report_unavailable')
                self.assertNotIn('relevance', check)
                self.assertEqual(result['operator_stop'], 'completion-not-proven')
                self.assertEqual(result['runner'], 'incomplete')
