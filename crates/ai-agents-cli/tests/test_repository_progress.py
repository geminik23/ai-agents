"""No provider or workspace effects. Exercise observation and loss of the PTY launcher."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if sys.platform == 'linux':
    from live_repository_work import Progress


@unittest.skipUnless(sys.platform == 'linux', 'requires Linux process signals')
class TrialProgress(unittest.TestCase):
    def test_elapsed_time_is_not_a_stop_or_progress_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Mock(pid=1)
            proc.poll.return_value = None
            result = dict(phase='repair', decisions=[dict(approved=True, secret='private-marker')])
            journal = SimpleNamespace(events=[dict(event='review', proposal='private-marker')])
            with patch('time.monotonic', side_effect=[0, 0, 4800, 4801]):
                trace = Progress(Path(directory), proc, result, False)
                trace.observe(journal, 'prompt')
                trace.observe(journal, 'prompt')
                snapshot = json.loads(trace.path.read_text())
                self.assertNotIn('private-marker', trace.path.read_text())
                self.assertEqual(snapshot['unchanged_seconds'], 4800)
                self.assertEqual((snapshot['approvals'], snapshot['mutations']), (1, 0))
                journal.events.append(dict(event='mutation', after='private-marker'))
                trace.observe(journal, 'prompt')
                snapshot = json.loads(trace.path.read_text())
                self.assertEqual((snapshot['unchanged_seconds'], snapshot['mutations']), (0, 1))
                self.assertNotIn('private-marker', trace.path.read_text())
                proc.send_signal.assert_not_called()

    def test_disconnected_launcher_requests_one_interrupt_and_drains_output(self):
        child = '''import signal, sys
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
print('ready', flush=True)
signal.pause()
'''
        with tempfile.TemporaryDirectory() as directory, subprocess.Popen(
            [sys.executable, '-I', '-B', '-c', child], env={}, stdout=subprocess.PIPE,
        ) as proc:
            try:
                self.assertEqual(proc.stdout.readline(), b'ready\n')
                trace = Progress(Path(directory), proc, dict(phase='repair', decisions=[]), False)
                trace.parent = Mock()
                trace.parent.is_alive.return_value = False
                with self.assertRaisesRegex(RuntimeError, 'launcher-disconnected'):
                    trace.check_owner()
                with patch.object(proc, 'send_signal', wraps=proc.send_signal) as send:
                    trace.shutdown(None, proc.stdout.fileno())
                    trace.shutdown(None, proc.stdout.fileno())
                    send.assert_called_once_with(signal.SIGINT)
                snapshot = json.loads(trace.path.read_text())
                self.assertEqual(snapshot['exit'], 0)
                self.assertEqual(snapshot['waiting'], 'interrupted-exit')
                self.assertTrue(snapshot['interrupt_requested'])
                self.assertNotIn('clean_exit', snapshot)
            finally:
                if proc.poll() is None:
                    os.kill(proc.pid, signal.SIGTERM)
