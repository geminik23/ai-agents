"""A real foreground terminal and synthetic image receiver. No display server or secrets needed."""
import base64
import hashlib
import http.server
import json
import multiprocessing
import os
from pathlib import Path
import re
import sqlite3
import select
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import zlib

from tui_pty import Screen, assert_terminal_restored, run_in_supervisor, terminal_session


def png(color):
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(bytes([0, color, 0, 0]))) + chunk(b'IEND', b''))


# Synthetic 3x2 JPEG; the test runner needs only Python's standard library.
JPEG = base64.b64decode(
    '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs'
    'IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQgJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy'
    'MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAACAAMDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAA'
    'AAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAH/xAAUEQEAAAAAAAAAAAAAAAAA'
    'AAAA/9oADAMBAAIRAxEAPwCAACv/2Q=='
)


class Peer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.server.requests.append((self.path, body))
        answer = 'accepted-image' if 'data:image/' in json.dumps(body) else 'next-text'
        if self.path.endswith('/responses'):
            payload = {'id': 'result', 'status': 'completed', 'output': [
                {'type': 'message', 'id': 'item', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': answer}]}]}
        else:
            payload = {'choices': [{'message': {'role': 'assistant', 'content': answer}, 'finish_reason': 'stop'}]}
        if self.server.tools and len(self.server.requests) == 1:
            assert not body.get('stream')
            payload['output'] = [{'type': 'function_call', 'id': 'item', 'call_id': 'calc1',
                                  'name': body['tools'][0]['name'], 'arguments': '{"expression":"19+23"}'}]
        if body.get('stream'):
            parts = [{'choices': [{'index': 0, 'delta': {'content': answer}, 'finish_reason': None}]},
                     {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}]
            data = (''.join('data: ' + json.dumps(p) + '\n\n' for p in parts) + 'data: [DONE]\n\n').encode()
        else:
            data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def saved_versions(root, external, originals):
    # Verify both stored versions independently of which one the model receives.
    with sqlite3.connect(root / 'images.db') as db:
        scope, body = db.execute("SELECT scope,body FROM img1_sessions WHERE name='images'").fetchone()
        manifest = json.loads(body)['manifest']
        versions = [item['version'] for item in manifest['originals']]
        assert len(set(versions)) == len(versions) == 2
        assert [item['version'] for item in manifest['placements']] == versions
        for version, item, expected in zip(versions, manifest['originals'], originals):
            data, = db.execute('SELECT bytes FROM img1_objects JOIN img1_links USING(scope,version) '
                               'WHERE scope=? AND version=? AND name=?', (scope, version, 'images')).fetchone()
            if external:
                assert data is None
                key = json.dumps([json.loads(scope), version], separators=(',', ':')).encode()
                data = (root / 'media' / (hashlib.sha256(key).hexdigest() + '.image')).read_bytes()
            assert bytes(item['digest']) == hashlib.sha256(data).digest() == hashlib.sha256(expected).digest()
            assert base64.b64encode(expected).decode() not in body
        return versions


def drive(root, server, plain, retention='session', store=None, jpeg=False):
    server.requests[:] = []
    server.tools = plain
    run_in_supervisor(drive_terminal, root, server.server_port, server.requests, plain, retention, store, jpeg)


def drive_terminal(root, port, requests, plain, retention, store, jpeg):
    # The restart within this case must still use the original terminal, storage and request history.
    storage = '' if not store else f'    store: {store}'
    extra = '  tool_choice: auto\ntools: [calculator]' if plain else ''
    (root / 'a.png').write_bytes(png(1))
    second_file, second_bytes, mime = ('b.jpg', JPEG, 'jpeg') if jpeg else ('b.png', png(2), 'png')
    (root / second_file).write_bytes(second_bytes)
    protocol = 'responses' if plain else 'chat-completions'
    (root / 'agent.yaml').write_text(f'''name: demo
system_prompt: compare
llm:
  provider: openai
  model: fixture
  base_url: http://127.0.0.1:{port}/v1
  api_key_env: IMAGE_FIXTURE_TOKEN
  protocol: {protocol}
{extra}
storage: {{type: sqlite, path: '{root / "images.db"}'}}
attachments:
  images:
    retention: {retention}
{storage}
''')
    with terminal_session() as (master, slave, child):
        before = termios.tcgetattr(slave)
        args = [sys.argv[1], 'run', 'agent.yaml', '--plain' if plain else '--stream']
        if store and 'external' in store:
            (root / 'media').mkdir()
            for binding, error in [(None, b'external image policy'), ('wrong=media', b'unregistered attachment store'),
                                   ('media=', b'unregistered attachment store'), ('media', b'expected --attachment-store')]:
                invalid = args if binding is None else args + ['--attachment-store', binding]
                result = subprocess.run(invalid, cwd=root, stdin=slave, stdout=slave, stderr=subprocess.PIPE,
                                        env={'PATH': os.defpath, 'IMAGE_FIXTURE_TOKEN': 'fixture'}, timeout=10)
                assert result.returncode != 0 and error in result.stderr, result.stderr
                assert not requests and not list((root / 'media').iterdir())
            args.extend(['--attachment-store', 'media=media'])
        proc = subprocess.Popen(args, cwd=root, stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
                                env={'PATH': os.defpath, 'TERM': 'xterm', 'IMAGE_FIXTURE_TOKEN': 'fixture', 'RUST_LOG': 'off'})
        screen = Screen()
        text = ''

        def wait(pattern):
            nonlocal text
            end = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < end:
                if select.select([master], [], [], 0.05)[0]:
                    data = os.read(master, 65536)
                    if b'\x1b[6n' in data:
                        os.write(master, b'\x1b[1;1R')
                    if plain:
                        text += data.decode(errors='replace')
                    else:
                        screen.feed(data)
                        text = screen.text()
                    match = re.search(pattern, text)
                    if match:
                        return match
            raise AssertionError((protocol, pattern, text[-4000:]))

        try:
            if plain:
                wait('You >')
                os.write(master, f'/attach {second_file}\r'.encode())
                wait('Draft: #1')
                os.write(master, b'/replace 1 a.png\r')
                wait('#1 a.png')
                os.write(master, f'/attach {second_file}\r'.encode())
                wait('#2 ' + second_file)
                os.write(master, b'/compose Before@image:1After@image:2\r')
            else:
                wait('Type a message')
                os.write(master, b'Before@\ta.png\r')
                wait(r'Before\[Image 1\]')
                os.write(master, b'After@\tb.png\r')
                wait(r'After\[Image 2\]')
                if store:
                    os.write(master, b'\x13')
                    wait('Finish editing')
                    assert not requests
                os.write(master, b'\r')
            code = wait(r'/allow-image\s+once\s+([a-f0-9]{8})')[1]
            assert not requests
            (root / 'a.png').write_bytes(png(3))
            os.write(master, f'/allow-image once {code}\r'.encode())
            wait('accepted-image')
            os.write(master, b'next\r')
            wait('next-text')
            if plain:
                if store:
                    os.write(master, b'/save cancelled\r')
                    permit = wait(r'/save-confirm cancel ([a-f0-9]{8})')[1]
                    os.write(master, f'/save-confirm cancel {permit}\r'.encode())
                    wait('Save cancelled')
                    text = ''
                os.write(master, b'/save images\r')
                if store:
                    permit = wait(r'/save-confirm originals ([a-f0-9]{8})')[1]
                    assert len(requests) == 3
                    os.write(master, f'/save-confirm originals {permit}\r'.encode())
                wait("Saved session 'images'")
            elif store:
                os.write(master, b'/save cancelled\r')
                cancel = wait(r'/save-confirm\s+originals\s+([a-f0-9]{8})')[1]
                os.write(master, f'/save-confirm cancel {cancel}\r'.encode())
                wait('Save cancelled')
                os.write(master, b'/save images\r')
                permit = wait(r'/save-confirm\s+originals\s+(?!' + cancel + r')([a-f0-9]{8})')[1]
                os.write(master, f'/save-confirm originals {permit}\r'.encode())
                wait("Saved session 'images'")
            os.write(master, b'/quit\r' if plain else b'\x03')
            assert proc.wait(timeout=6) == 0
            assert_terminal_restored(before, slave)
            if store:
                with sqlite3.connect(root / 'images.db') as db:
                    assert not db.execute("SELECT 1 FROM img1_sessions WHERE name='cancelled'").fetchone()
                originals = (png(1), second_bytes)
                versions = saved_versions(root, 'external' in store, originals)
            if plain:
                first, follow, second = requests
                items = follow[1]['input']
                outputs = [v for v in items if v.get('type') == 'function_call_output']
                assert len(outputs) == 1 and outputs[0]['call_id'] == 'calc1' and '42' in outputs[0]['output']
                assert next(v for v in items if v.get('role') == 'user') == next(v for v in first[1]['input'] if v.get('role') == 'user')
                (root / 'a.png').unlink()
                (root / second_file).unlink()
                text = ''
                proc = subprocess.Popen(args, cwd=root, stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
                                        env={'PATH': os.defpath, 'TERM': 'xterm', 'IMAGE_FIXTURE_TOKEN': 'fixture', 'RUST_LOG': 'off'})
                wait('You >')
                os.write(master, b'/load images\r')
                wait("Loaded session 'images'")
                os.write(master, b'/images\r')
                if store:
                    wait('#2 image turn')
                    assert len(requests) == 3
                    assert saved_versions(root, 'external' in store, originals) == versions
                    os.write(master, b'/reuse 2\r')
                    wait('retained #2')
                    os.write(master, b'only second\r')
                    code = wait(r'/allow-image\s+once\s+([a-f0-9]{8})')[1]
                    assert len(requests) == 3
                    os.write(master, f'/allow-image once {code}\r'.encode())
                    wait('accepted-image')
                    request = requests[-1][1]
                    urls = [part['image_url'] for msg in request['input'] if isinstance(msg.get('content'), list)
                            for part in msg['content'] if part.get('type') == 'input_image']
                    assert len(urls) == 1
                    prefix, encoded = urls[0].split(',', 1)
                    assert prefix == f'data:image/{mime};base64'
                    assert hashlib.sha256(base64.b64decode(encoded)).digest() == hashlib.sha256(second_bytes).digest()
                    if 'external' in store:
                        for obj in (root / 'media').glob('*.image'):
                            obj.write_bytes(png(4))
                        os.write(master, b'/reuse 2\r')
                        wait('integrity mismatch')
                        assert len(requests) == 4
                else:
                    wait('No retained images')
                os.write(master, b'/quit\r')
                assert proc.wait(timeout=6) == 0 and len(requests) == (4 if store else 3)
            else:
                first, second = requests
                if store:
                    (root / 'a.png').unlink()
                    (root / second_file).unlink()
                    screen = Screen()
                    proc = subprocess.Popen(args, cwd=root, stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
                                            env={'PATH': os.defpath, 'TERM': 'xterm', 'IMAGE_FIXTURE_TOKEN': 'fixture', 'RUST_LOG': 'off'})
                    wait('Type a message')
                    os.write(master, b'/load images\r')
                    wait("Session 'images' loaded: true")
                    os.write(master, b'/images\r')
                    wait('#2 image turn')
                    os.write(master, b'/reuse 2\r')
                    wait(r'\[Image 1\]')
                    os.write(master, b'only second\r')
                    code = wait(r'/allow-image\s+once\s+([a-f0-9]{8})')[1]
                    assert len(requests) == 2
                    os.write(master, f'/allow-image once {code}\r'.encode())
                    wait('accepted-image')
                    request = json.dumps(requests[-1][1])
                    assert request.count('data:image') == 1 and base64.b64encode(png(2)).decode() in request
                    os.write(master, b'\x03')
                    assert proc.wait(timeout=6) == 0
                    assert_terminal_restored(before, slave)
            assert first[0] == ('/v1/responses' if plain else '/v1/chat/completions')
            messages = first[1]['input' if plain else 'messages']
            parts = next(m['content'] for m in messages if m['role'] == 'user')
            assert len(parts) == 4 and [p.get('text') for p in parts] == ['Before', None, 'After', None]
            for i in (1, 2):
                url = parts[i * 2 - 1]['image_url']
                url = url if plain else url['url']
                expected_mime, data = ('png', png(1)) if i == 1 else (mime, second_bytes)
                assert url.startswith(f'data:image/{expected_mime};base64,') and base64.b64decode(url.split(',')[1]) == data
            assert 'data:image' not in json.dumps(second)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def persistence_terminal(root, requests, commands, persistent, eof):
    with terminal_session() as (master, slave, child):
        proc = subprocess.Popen([sys.argv[1], 'run', 'test.yaml', '--plain'], cwd=root,
                                stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
                                env={'PATH': os.defpath, 'TERM': 'xterm', 'IMAGE_FIXTURE_TOKEN': 'fixture', 'RUST_LOG': 'ai_agents=debug'})

        def prompt(line=None):
            if line:
                os.write(master, (line + '\r').encode())
            output = b''
            end = time.monotonic() + 12
            while b'You >' not in output:
                assert proc.poll() is None and time.monotonic() < end, output[-800:]
                if select.select([master], [], [], 0.1)[0]:
                    output += os.read(master, 65536)
            for value in (png(1), png(2), png(3)):
                assert base64.b64encode(value) not in output
            assert b'data:image/' not in output
            return output.decode(errors='replace')

        try:
            prompt()
            for line, expected in commands:
                result = prompt(line)
                if persistent and line.startswith('/save '):
                    code = re.search(r'/save-confirm originals (\w+)', result)
                    assert code, result
                    result = prompt('/save-confirm originals ' + code[1])
                elif not line.startswith('/'):
                    code = re.search(r'/allow-image once (\w+)', result)
                    assert code, result
                    if line == 'describe a':
                        assert 'pending image request' in prompt('/save blocked')
                        assert not requests
                    if line == 'describe b':
                        assert len(requests) == 1
                        (root / 'b.png').write_bytes(png(3))
                    result = prompt('/allow-image once ' + code[1])
                assert expected in result, (line, result)
            if eof:
                assert '/save-confirm originals' in prompt('/save unconfirmed')
                os.write(master, b'\x04')
            else:
                os.write(master, b'/quit\r')
            assert proc.wait(timeout=6) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def persistence_regressions(root, server):
    server.requests[:] = []
    server.tools = False
    (root / 'child.yaml').write_text('name: helper\nsystem_prompt: work\n')
    (root / 'a.png').write_bytes(png(1))
    (root / 'b.png').write_bytes(png(2))

    def session(parent, commands, persistent=True, eof=False):
        config = f"""name: {parent}
system_prompt: compare
llm:
  provider: openai
  model: fixture
  base_url: http://127.0.0.1:{server.server_port}/v1
  api_key_env: IMAGE_FIXTURE_TOKEN
storage: {{type: sqlite, path: ./test.db}}
spawner:
  shared_llms: true
  shared_storage: {{type: sqlite, path: ./test.db}}
  auto_spawn:
    - {{id: worker, agent: ./child.yaml}}
"""
        if parent == 'siblings':
            config += '    - {id: second, agent: ./child.yaml}\n'
        if persistent:
            config += 'attachments: {images: {retention: persistent, store: {kind: session}}}\n'
        (root / 'test.yaml').write_text(config)
        run_in_supervisor(persistence_terminal, root, server.requests, commands, persistent, eof)

    session('parentA', [('/help', 'unlink receipt')], eof=True)
    with sqlite3.connect(root / 'test.db') as db:
        for table in ('img1_sessions', 'img1_objects', 'img1_links', 'img1_attempts'):
            assert not db.execute(f'SELECT 1 FROM {table}').fetchone()

    # Model the pre-lineage layout without building an old binary in every CI job.
    session('parentA', [('/save previous', 'Saved session')])
    with sqlite3.connect(root / 'test.db') as db:
        scope, = db.execute("SELECT scope FROM img1_sessions WHERE name='previous' AND agent='helper'").fetchone()
        old = json.loads(scope)
        assert old['namespace'] == ['parentA', 'worker']
        old['namespace'] = ['worker']
        for table in ('img1_sessions', 'img1_attempts'):
            db.execute(f'UPDATE {table} SET scope=? WHERE scope=?', (json.dumps(old, separators=(',', ':')), scope))
        before = db.execute("SELECT scope,body FROM img1_sessions WHERE name='previous' ORDER BY scope").fetchall()
    session('parentA', [('/load previous', '[Error]'), ('/delete previous', 'parent retained')])
    with sqlite3.connect(root / 'test.db') as db:
        assert before == db.execute("SELECT scope,body FROM img1_sessions WHERE name='previous' ORDER BY scope").fetchall()

    # A missing last child must block the entire operation, not only the parent delete.
    session('siblings', [('/save pair', 'Saved session')])
    with sqlite3.connect(root / 'test.db') as db:
        body, = db.execute("SELECT body FROM img1_sessions WHERE name='pair' AND agent='siblings'").fetchone()
        last = json.loads(body)['snapshot']['spawned_agents'][-1]['id']
        assert db.execute("DELETE FROM img1_sessions WHERE name='pair' AND json_extract(scope,'$.namespace[1]')=?", (last,)).rowcount == 1
        before = db.execute("SELECT scope,body FROM img1_sessions WHERE name='pair' ORDER BY scope").fetchall()
        assert len(before) == 2
    session('siblings', [('/delete pair', 'parent retained')])
    with sqlite3.connect(root / 'test.db') as db:
        assert before == db.execute("SELECT scope,body FROM img1_sessions WHERE name='pair' ORDER BY scope").fetchall()

    # A durable, exact unlink must allow retry even after losing the deleting process.
    session('parentA', [('/save retry', 'Saved session')])
    with sqlite3.connect(root / 'test.db') as db:
        db.execute("CREATE TRIGGER fail_parent BEFORE DELETE ON img1_sessions WHEN OLD.agent='parentA' AND OLD.name='retry' BEGIN SELECT RAISE(ABORT,'stop'); END")
    session('parentA', [('/delete retry', '[Error]')])
    with sqlite3.connect(root / 'test.db') as db:
        assert db.execute("SELECT agent FROM img1_sessions WHERE name='retry'").fetchall() == [('parentA',)]
        db.execute('DROP TRIGGER fail_parent')
    session('parentA', [('/delete retry', 'Unlinked session')])
    with sqlite3.connect(root / 'test.db') as db:
        assert not db.execute("SELECT 1 FROM img1_sessions WHERE name='retry'").fetchone()

    session('parentA', [('/save agent worker single', 'Saved session'), ('/save group', 'Saved session'),
                        ('/load group', 'Loaded session')])
    session('parentB', [('/load agent worker single', 'No saved session'), ('/save group', 'Saved session')])
    with sqlite3.connect(root / 'test.db') as db:
        rows = db.execute("SELECT scope, body FROM img1_sessions WHERE name='group'").fetchall()
        assert len(rows) == 4 and all(json.loads(body)['generation']['revision'] == 1 for _, body in rows)
    session('parentB', [('/delete group', 'Unlinked session'), ('/cleanup', 'session')])
    session('parentA', [('/load group', 'Loaded session'), ('/delete group', 'Unlinked session')])
    session('parentA', [('/attach a.png', 'Draft:'), ('describe a', 'accepted-image'),
                        ('/attach b.png', 'Draft:'), ('/save review', 'Saved session'),
                        ('/attachments', 'b.png'), ('describe b', 'accepted-image')])
    assert len(server.requests) == 2
    for n, (_, body) in enumerate(server.requests, 1):
        assert json.dumps(body).count('data:image') == 1 and base64.b64encode(png(n)).decode() in json.dumps(body)
    session('parentA', [('/load review', 'Loaded session'), ('/images', '#1 image turn')])
    session('parentA', [('/save self old', 'Saved session'), ('/save textgroup', 'parent + 1 agents')], False)
    with sqlite3.connect(root / 'test.db') as db:
        db.execute("CREATE TRIGGER fail_child BEFORE DELETE ON sessions WHEN OLD.session_id LIKE 'a7ns1%' BEGIN SELECT RAISE(ABORT,'stop'); END")
    session('parentA', [('/delete textgroup', '[Error]')])
    with sqlite3.connect(root / 'test.db') as db:
        assert db.execute('SELECT count(*) FROM sessions').fetchone()[0] == 3
        db.execute('DROP TRIGGER fail_child')
    session('parentB', [('/delete old', 'owner mismatch')])
    session('parentA', [('/delete textgroup', '1 children')])
    session('parentA', [('/load self old', 'Loaded session'), ('/delete old', 'Unlinked session')])
    with sqlite3.connect(root / 'test.db') as db:
        assert not db.execute('SELECT 1 FROM sessions').fetchone()
        body, = db.execute("SELECT body FROM img1_sessions WHERE name='review' AND agent='parentA'").fetchone()
        assert len(json.loads(body)['manifest']['originals']) == 1
        assert not db.execute("SELECT 1 FROM img1_sessions WHERE name='blocked'").fetchone()
    assert len(server.requests) == 2


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp, multiprocessing.get_context('spawn').Manager() as manager, \
            http.server.HTTPServer(('127.0.0.1', 0), Peer) as server:
        # Keep one ordered log of actual loopback requests across CLI exits and supervisor boundaries.
        server.requests = manager.list()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            persistence_regressions(Path(tmp), server)
            drive(Path(tmp), server, True)
            drive(Path(tmp), server, True, 'turn')
            drive(Path(tmp), server, False)
            for n, store in enumerate(['{kind: session}', '{kind: external, name: media}']):
                root = Path(tmp) / str(n)
                root.mkdir()
                drive(root, server, True, 'persistent', store)
                mixed = root / 'mixed'
                mixed.mkdir()
                drive(mixed, server, True, 'persistent', store, jpeg=True)
            root = Path(tmp) / 'tui'
            root.mkdir()
            drive(root, server, False, 'persistent', '{kind: session}')
        finally:
            server.shutdown()
