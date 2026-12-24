"""A real foreground terminal and synthetic image receiver. No display server or secrets needed."""
import base64
import http.server
import json
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import zlib

from tui_pty import Screen, assert_terminal_restored, terminal_session


def png(color):
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(bytes([0, color, 0, 0]))) + chunk(b'IEND', b''))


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


def drive(root, server, plain, retention='session', store=None):
    server.requests = []
    storage = '' if not store else f'    store: {store}'
    server.tools = plain
    extra = '  tool_choice: auto\ntools: [calculator]' if plain else ''
    (root / 'a.png').write_bytes(png(1))
    (root / 'b.png').write_bytes(png(2))
    protocol = 'responses' if plain else 'chat-completions'
    (root / 'agent.yaml').write_text(f'''name: demo
system_prompt: compare
llm:
  provider: openai
  model: fixture
  base_url: http://127.0.0.1:{server.server_port}/v1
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
                os.write(master, b'/attach b.png\r')
                wait('Draft: #1')
                os.write(master, b'/replace 1 a.png\r')
                wait('#1 a.png')
                os.write(master, b'/attach b.png\r')
                wait('#2 b.png')
                os.write(master, b'/compose Before@image:1After@image:2\r')
            else:
                wait('Type a message')
                os.write(master, b'Before@\ta.png\r')
                wait(r'Before\[Image 1\]')
                os.write(master, b'After@\tb.png\r')
                wait(r'After\[Image 2\]')
                os.write(master, b'\r')
            code = wait(r'/allow-image\s+once\s+([a-f0-9]{8})')[1]
            assert not server.requests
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
                    assert len(server.requests) == 3
                    os.write(master, f'/save-confirm originals {permit}\r'.encode())
                wait("Saved session 'images'")
            elif store:
                os.write(master, b'/save images\r')
                permit = wait(r'/save-confirm\s+originals\s+([a-f0-9]{8})')[1]
                os.write(master, f'/save-confirm originals {permit}\r'.encode())
                wait("Saved session 'images'")
            os.write(master, b'/quit\r' if plain else b'\x03')
            assert proc.wait(timeout=6) == 0
            assert_terminal_restored(before, slave)
            if plain:
                first, follow, second = server.requests
                items = follow[1]['input']
                outputs = [v for v in items if v.get('type') == 'function_call_output']
                assert len(outputs) == 1 and outputs[0]['call_id'] == 'calc1' and '42' in outputs[0]['output']
                assert next(v for v in items if v.get('role') == 'user') == next(v for v in first[1]['input'] if v.get('role') == 'user')
                (root / 'a.png').unlink()
                (root / 'b.png').unlink()
                text = ''
                proc = subprocess.Popen(args, cwd=root, stdin=slave, stdout=slave, stderr=slave, preexec_fn=child,
                                        env={'PATH': os.defpath, 'TERM': 'xterm', 'IMAGE_FIXTURE_TOKEN': 'fixture', 'RUST_LOG': 'off'})
                wait('You >')
                os.write(master, b'/load images\r')
                wait("Loaded session 'images'")
                os.write(master, b'/images\r')
                if store:
                    wait('#2 image turn')
                    assert len(server.requests) == 3
                    os.write(master, b'/reuse 2\r')
                    wait('retained #2')
                    os.write(master, b'only second\r')
                    code = wait(r'/allow-image\s+once\s+([a-f0-9]{8})')[1]
                    assert len(server.requests) == 3
                    os.write(master, f'/allow-image once {code}\r'.encode())
                    wait('accepted-image')
                    request = server.requests[-1][1]
                    urls = [part['image_url'] for msg in request['input'] if isinstance(msg.get('content'), list)
                            for part in msg['content'] if part.get('type') == 'input_image']
                    assert urls == ['data:image/png;base64,' + base64.b64encode(png(2)).decode()]
                    if 'external' in store:
                        for obj in (root / 'media').glob('*.image'):
                            obj.write_bytes(png(4))
                        os.write(master, b'/reuse 2\r')
                        wait('integrity mismatch')
                        assert len(server.requests) == 4
                else:
                    wait('No retained images')
                os.write(master, b'/quit\r')
                assert proc.wait(timeout=6) == 0 and len(server.requests) == (4 if store else 3)
            else:
                first, second = server.requests
                if store:
                    (root / 'a.png').unlink()
                    (root / 'b.png').unlink()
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
                    assert len(server.requests) == 2
                    os.write(master, f'/allow-image once {code}\r'.encode())
                    wait('accepted-image')
                    request = json.dumps(server.requests[-1][1])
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
                assert url.startswith('data:image/png;base64,') and base64.b64decode(url.split(',')[1]) == png(i)
            assert 'data:image' not in json.dumps(second)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp, http.server.HTTPServer(('127.0.0.1', 0), Peer) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            drive(Path(tmp), server, True)
            drive(Path(tmp), server, True, 'turn')
            drive(Path(tmp), server, False)
            for n, store in enumerate(['{kind: session}', '{kind: external, name: media}']):
                root = Path(tmp) / str(n)
                root.mkdir()
                drive(root, server, True, 'persistent', store)
            root = Path(tmp) / 'tui'
            root.mkdir()
            drive(root, server, False, 'persistent', '{kind: session}')
        finally:
            server.shutdown()
