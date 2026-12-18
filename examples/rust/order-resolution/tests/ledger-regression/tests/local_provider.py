"""Exercise the application's free-input path using only synthetic data and loopback HTTP.

Usage: python3 local_provider.py PATH_TO_ORDER_BINARY
This is a scripted native-function server, not a model quality test.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import BaseHTTPRequestHandler, HTTPServer


GOAL = "Both cups must be blue and arrive in one shipment by Friday."


def main(binary):
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.path == '/v1/chat/completions'
            messages = request['messages']
            tools = {t['function']['name'] for t in request.get('tools', [])}
            substitute = 'order_reserve' in tools
            assert substitute != ('order_handoff' in tools)
            assert GOAL in json.dumps(messages, ensure_ascii=False)
            step = len(calls)
            if step == 0:
                op, args = 'order_read', {}
            elif step == 1 and not substitute:
                op, args = 'order_handoff', {}
            elif step == 1:
                op, args = 'order_propose', {'sku': 'blue-cup', 'latest': '2026-12-11'}
            elif step == 2 and substitute:
                # Echo the actual host-issued proposal, not a fabricated token.
                history = [m['content'] for m in messages if m['role'] == 'tool']
                op, args = 'order_reserve', json.loads(history[-1])
            else:
                assert step == (3 if substitute else 2)
                op, args = None, None
            msg = {'role': 'assistant', 'content': 'Check the recorded outcome.'}
            if op:
                msg = {'role': 'assistant', 'content': None, 'tool_calls': [{'type': 'function', 'id': f'call-{step}', 'function': {'name': op, 'arguments': json.dumps(args)}}]}
            calls.append(op)
            body = json.dumps({'id': 'local', 'object': 'chat.completion', 'created': 1, 'model': 'fixture', 'choices': [{'index': 0, 'message': msg, 'finish_reason': 'tool_calls' if op else 'stop'}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10, 'total_tokens': 30}}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with TemporaryDirectory() as directory, HTTPServer(('127.0.0.1', 0), Provider) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            root = Path(directory)
            db = root / 'order.sqlite'
            policy = root / 'policy.yaml'
            source = (Path(__file__).resolve().parents[1] / 'substitute.yaml').read_text()
            declaration, = [line for line in source.splitlines() if line.startswith('llm: ')]
            assert 'tool_choice: auto' in declaration
            local = {'provider': 'openai-compatible', 'model': 'fixture', 'tool_choice': 'auto',
                     'function_calling': True, 'base_url': f'http://127.0.0.1:{server.server_port}/v1',
                     'api_key_env': 'ORDER_LOCAL_TEST_KEY'}
            policy.write_text(source.replace(declaration, 'llm: ' + json.dumps(local)))
            env = {'PATH': os.defpath, 'HOME': directory, 'NO_PROXY': '127.0.0.1', 'ORDER_LOCAL_TEST_KEY': 'synthetic-loopback-only'}

            def run(*args, answer=None):
                return subprocess.run([binary, *args], input=answer, check=True, text=True, stdout=subprocess.PIPE, timeout=30, env=env).stdout

            run('init', db)
            run('stock', db, 'blue-cup', '2')
            output = run('--real-llm', db, policy, GOAL, answer='approve\n')
            state = json.loads(run('inspect', db))
            assert state['reservation']['sku'] == 'blue-cup' and state['reservation']['quantity'] == 2
            assert state['catalog'][0]['available'] == 0 and state['catalog'][1]['available'] == 2
            assert 'task=Completed' in output and calls == ['order_read', 'order_propose', 'order_reserve', None]
            calls.clear()
            referral = root / 'referral.sqlite'
            handoff = (Path(__file__).resolve().parents[1] / 'handoff.yaml').read_text()
            llm = next(line for line in policy.read_text().splitlines() if line.startswith('llm:'))
            policy.write_text('\n'.join(llm if line.startswith('llm:') else line for line in handoff.splitlines()))
            run('init', referral)
            run('stock', referral, 'blue-cup', '2')
            output = run('--real-llm', referral, policy, GOAL)
            state = json.loads(run('inspect', referral))
            assert 'Handoff complete; order unresolved' in output and calls == ['order_read', 'order_handoff', None]
            assert state['reservation'] is None and state['handoff']['id'] > 0 and state['status'] == 'referred'
            assert [s['available'] for s in state['catalog']] == [2, 2]
            print('Free-input loopback passed: same objective and provider, four requests for reservation vs three for referral.')
        finally:
            server.shutdown()
            worker.join()


if __name__ == '__main__':
    main(str(Path(sys.argv[1]).resolve()))
