import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / 'nodes' if (ROOT / 'nodes' / 'GPUOptimizer.py').is_file() else ROOT
sys.path.insert(0, str(NODE_DIR))
import GPUOptimizer as g
from test_gpu_optimizer_regression import NVML


class PowerExitTests(unittest.TestCase):
    def setUp(self):
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        self.state = Path(state.name)
        directory = patch.object(g, '_power_state_dir', return_value=self.state)
        directory.start()
        self.addCleanup(directory.stop)

    def session(self, api=None, identity='test-gpu'):
        api = api if api is not None else NVML()
        s = g._NVMLSession(torch.device('cuda:0'), g._Settings('Optimize', 'Keep', False, 5, 78, False))
        s.api, s.handle, s.identity = api, object(), identity
        self.addCleanup(g._POWER_BLOCKED.discard, identity)
        self.addCleanup(g.atexit.unregister, s._exit_restore)
        self.addCleanup(s.__exit__, None, None, None)
        return s, api

    def test_journal_before_write_and_cleanup(self):
        s, api = self.session()
        setter = api.nvmlDeviceSetPowerManagementLimit
        def check(handle, limit):
            record = json.loads(s.recovery_file.read_text())
            self.assertEqual(record['original_mw'], 350000)
            self.assertEqual(record['target_mw'], 367500)
            self.assertEqual(record['gpu'], s.identity)
            setter(handle, limit)
        api.nvmlDeviceSetPowerManagementLimit = check
        s._raise_power()
        self.assertTrue(s.exit_registered)
        self.assertEqual(api.current, 367500)
        s.__exit__(None, None, None)
        self.assertEqual(api.current, 350000)
        self.assertFalse(s.exit_registered)
        self.assertEqual(list(self.state.glob("*.json")), [])

    def test_missing_identity_never_writes(self):
        s, api = self.session(identity=None)
        s._raise_power()
        self.assertEqual(api.writes, [])

    def test_journal_io_error_never_writes(self):
        s, api = self.session()
        with patch.object(g.os, 'fsync', side_effect=OSError('disk error')):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertEqual(list(self.state.glob("*.json")), [])

    def test_exit_registration_failure_never_writes(self):
        s, api = self.session()
        with patch.object(g.atexit, 'register', side_effect=RuntimeError('register failed')):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertEqual(list(self.state.glob("*.json")), [])

    def test_existing_recovery_file_blocks_write(self):
        s, api = self.session()
        path = self.state / (g.uuid.uuid5(g.uuid.NAMESPACE_OID, s.identity).hex + '.json')
        path.write_text('{}')
        s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertTrue(path.exists())

    def test_exit_reopens_nvml_after_failed_restore(self):
        s, api = self.session()
        api.nvmlInit = lambda: None
        api.nvmlShutdown = lambda: None
        api.nvmlDeviceGetHandleByUUID = lambda _: object()
        s.initialized = True
        s._raise_power()
        api.fail_restore = True
        s.__exit__(None, None, None)
        self.assertTrue(s.recovery_file.exists())
        self.assertTrue(s.exit_registered)
        api.fail_restore = False
        s._exit_restore()
        self.assertEqual(api.current, 350000)
        self.assertEqual(list(self.state.glob("*.json")), [])

    def test_exit_does_not_overwrite_external_limit(self):
        s, api = self.session()
        s.initialized = True
        api.nvmlShutdown = lambda: None
        s._raise_power()
        api.current = 300000
        s._exit_restore()
        self.assertEqual(api.current, 300000)
        self.assertEqual(list(self.state.glob("*.json")), [])

    def subprocess_power(self, hard):
        # Fake the driver with a file shared by both processes.
        driver = self.state / 'driver.txt'
        driver.write_text('350000')
        code = '''
import os, sys
from pathlib import Path
sys.path[:0] = sys.argv[3:5]
import torch
import GPUOptimizer as g
from test_gpu_optimizer_regression import NVML
state = Path(sys.argv[1])
g._power_state_dir = lambda: state / 'journal'
driver = state / 'driver.txt'
api = NVML()
api.nvmlDeviceGetPowerManagementLimit = lambda h: int(driver.read_text())
api.nvmlDeviceSetPowerManagementLimit = lambda h,v: driver.write_text(str(v))
s = g._NVMLSession(torch.device('cuda:0'), g._Settings('Optimize','Keep',False,5,78,False))
s.api, s.handle, s.identity, s.initialized = api, object(), 'test-gpu', True
s._raise_power()
assert driver.read_text() == '367500'
if sys.argv[2] == 'hard':
    os._exit(0)
'''
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join((str(NODE_DIR), str(Path(__file__).parent), env.get('PYTHONPATH', '')))
        result = subprocess.run([sys.executable, '-c', code, str(self.state), 'hard' if hard else 'normal',
                                 str(NODE_DIR), str(Path(__file__).parent)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return driver, list((self.state / 'journal').glob('*.json'))

    def test_actual_process_normal_exit(self):
        driver, records = self.subprocess_power(False)
        self.assertEqual(driver.read_text(), '350000')
        self.assertEqual(records, [])

    def test_actual_process_hard_exit_retains_record(self):
        driver, records = self.subprocess_power(True)
        self.assertEqual(driver.read_text(), '367500')
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads(records[0].read_text())['original_mw'], 350000)
        s, api = self.session(NVML(current=367500))
        # The dead owner is verified before restoring; do not raise again in this run.
        with patch.object(g, '_power_state_dir', return_value=self.state / 'journal'):
            s.settings = s.settings._replace(power_headroom=10)
            s._raise_power()
        if g._process_scope() is None:
            self.assertEqual(api.writes, [])
            self.assertTrue(records[0].exists())
        else:
            self.assertEqual(api.writes, [350000])
            self.assertFalse(records[0].exists())

    def pending(self, s, **changes):
        record = dict(gpu=s.identity, original_mw=350000, target_mw=367500,
                      pid=12345, scope='local-scope')
        record.update(changes)
        path = s._journal_path()
        path.write_text(json.dumps(record))
        return path

    def test_recover_dead_owner(self):
        s, api = self.session(NVML(current=367500))
        path = self.pending(s)
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True):
            s._raise_power()
        self.assertEqual(api.writes, [350000])
        self.assertFalse(path.exists())
        self.assertIsNone(s.applied)

    def test_live_or_reused_pid_blocks_recovery(self):
        s, api = self.session(NVML(current=367500))
        path = self.pending(s, pid=os.getpid())
        with patch.object(g, '_process_scope', return_value='local-scope'):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertTrue(path.exists())

    def test_other_scope_blocks_recovery(self):
        s, api = self.session(NVML(current=367500))
        path = self.pending(s, scope='other-host')
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True) as dead:
            s._raise_power()
        dead.assert_not_called()
        self.assertEqual(api.writes, [])
        self.assertTrue(path.exists())

    def test_external_power_change_preserved(self):
        s, api = self.session(NVML(current=360000))
        path = self.pending(s)
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertTrue(path.exists())

    def test_already_restored_clears_record_without_write(self):
        s, api = self.session()
        path = self.pending(s)
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertFalse(path.exists())

    def test_invalid_record_never_writes(self):
        s, api = self.session(NVML(current=367500))
        path = self.pending(s, original_mw=1)
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True):
            s._raise_power()
        self.assertEqual(api.writes, [])
        self.assertTrue(path.exists())

    def test_failed_recovery_keeps_record(self):
        s, api = self.session(NVML(current=367500))
        path = self.pending(s)
        api.fail_restore = True
        with patch.object(g, '_process_scope', return_value='local-scope'), patch.object(g, '_process_dead', return_value=True):
            s._raise_power()
        self.assertEqual(api.writes, [350000])
        self.assertEqual(api.current, 367500)
        self.assertTrue(path.exists())

    def test_file_lock_contention(self):
        path = self.state / '.locks' / 'gpu.lock'
        with g._lock_power_file(path):
            code = "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; import GPUOptimizer as g\ntry: g._lock_power_file(Path(sys.argv[2]))\nexcept OSError: sys.exit(0)\nsys.exit(1)"
            result = subprocess.run([sys.executable, '-c', code, str(NODE_DIR), str(path)], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
        with g._lock_power_file(path):
            self.assertTrue(path.exists())


if __name__ == '__main__':
    unittest.main()
