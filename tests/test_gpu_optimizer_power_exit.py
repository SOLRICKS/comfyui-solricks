# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import tempfile
import threading
import unittest
import sys
import types
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nodes'))
import GPUOptimizer as g


class PowerMigrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        override = patch.object(g.runtime, '_power_state_dir', return_value=self.state)
        override.start()
        self.addCleanup(override.stop)

    def test_pending_journal_warns_and_is_retained(self):
        record = self.state / 'legacy.json'
        data = b'{"original_mw":350000,"target_mw":385000}'
        record.write_bytes(data)
        with self.assertLogs(g.log, level='WARNING') as logs:
            message = g.runtime._warn_pending_power_recovery()
        self.assertIn('nvidia-smi', message)
        self.assertIn('README.md', message)
        self.assertNotIn('GPUOptimizer-UPGRADE.md', message)
        self.assertIn(message, ' '.join(logs.output))
        self.assertEqual(record.read_bytes(), data)

    def test_no_journal_no_warning(self):
        (self.state / '.locks').mkdir()
        with patch.object(g.log, 'warning') as warning:
            self.assertEqual(g.runtime._warn_pending_power_recovery(), '')
        warning.assert_not_called()

    def test_missing_directory_no_creation(self):
        directory = self.state / 'missing'
        with patch.object(g.runtime, '_power_state_dir', return_value=directory):
            g.runtime._warn_pending_power_recovery()
        self.assertFalse(directory.exists())

    def test_unreadable_directory_does_not_block_sampling(self):
        with patch.object(g.runtime, '_power_state_dir', side_effect=PermissionError('denied')):
            g.runtime._warn_pending_power_recovery()


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda:0')
        self.identity = uuid.uuid4()
        self.api = types.SimpleNamespace(
            nvmlInit=Mock(), nvmlShutdown=Mock(),
            nvmlDeviceGetHandleByUUID=Mock(return_value=object()),
            nvmlDeviceSetPowerManagementLimit=Mock(),
            nvmlDeviceGetPowerManagementLimit=Mock(return_value=385000),
            nvmlDeviceGetPowerUsage=Mock(return_value=190000),
            nvmlDeviceGetTemperature=Mock(return_value=60),
            nvmlDeviceGetUtilizationRates=Mock(return_value=types.SimpleNamespace(gpu=95)),
            nvmlDeviceGetClockInfo=Mock(return_value=1800),
            NVML_TEMPERATURE_GPU=0, NVML_CLOCK_SM=1,
        )
        self.session = g.runtime._NVMLSession(self.device, g.runtime._Settings('Monitor', 'Keep', True, False))

    def test_telemetry_never_writes_power(self):
        with patch.object(g.runtime, '_is_hip', return_value=False), patch.object(
                g.runtime.importlib, 'import_module', return_value=self.api), patch.object(
                torch.cuda, 'get_device_properties', return_value=types.SimpleNamespace(uuid=self.identity)):
            with self.session:
                self.assertEqual(self.session.sample_counts, [1, 1, 1, 1])
                self.assertEqual(self.session.sample_totals, [60, 95, 1800, 190])
        self.api.nvmlInit.assert_called_once()
        self.api.nvmlShutdown.assert_called_once()
        self.api.nvmlDeviceGetHandleByUUID.assert_called_once_with(('GPU-' + str(self.identity)).encode('ascii'))
        self.api.nvmlDeviceSetPowerManagementLimit.assert_not_called()
        self.api.nvmlDeviceGetPowerManagementLimit.assert_not_called()

    def test_partial_open_failure_closes_nvml(self):
        self.api.nvmlDeviceGetHandleByUUID.side_effect = OSError('unavailable')
        with patch.object(g.runtime, '_is_hip', return_value=False), patch.object(
                g.runtime.importlib, 'import_module', return_value=self.api), patch.object(
                torch.cuda, 'get_device_properties', return_value=types.SimpleNamespace(uuid=self.identity)):
            with self.session:
                self.assertIsNone(self.session.worker)
        self.api.nvmlShutdown.assert_called_once()
        self.api.nvmlDeviceSetPowerManagementLimit.assert_not_called()

    def test_missing_sensor_and_internal_error(self):
        self.session.api, self.session.handle = self.api, object()
        self.assertIsNone(self.session._read('missing_function'))
        self.api.nvmlDeviceGetTemperature.side_effect = AttributeError('internal bug')
        with self.assertRaisesRegex(AttributeError, 'internal bug'):
            self.session._temperature()

    def test_sampling_exception_closes_nvml(self):
        with patch.object(g.runtime, '_is_hip', return_value=False), patch.object(
                g.runtime.importlib, 'import_module', return_value=self.api), patch.object(
                torch.cuda, 'get_device_properties', return_value=types.SimpleNamespace(uuid=self.identity)):
            with self.assertRaisesRegex(RuntimeError, 'sampling failed'):
                with self.session:
                    raise RuntimeError('sampling failed')
        self.api.nvmlShutdown.assert_called_once()
        self.api.nvmlDeviceSetPowerManagementLimit.assert_not_called()

    def test_blocked_poll_defers_shutdown_without_waiting_forever(self):
        entered, release = threading.Event(), threading.Event()
        def blocked_read():
            entered.set()
            if not release.wait(5):
                raise TimeoutError('poll test timed out')
        session = self.session
        session.api, session.initialized = self.api, True
        with patch.object(session, '_poll', side_effect=blocked_read), patch.object(g.runtime, '_NVML_JOIN_TIMEOUT', 0.02):
            session.worker = threading.Thread(target=session._run, daemon=True)
            session.worker.start()
            try:
                self.assertTrue(entered.wait(3))
                with self.assertLogs(g.log, level='WARNING') as logs:
                    session.__exit__(None, None, None)
                self.assertIn('timed out', ' '.join(logs.output))
                self.assertTrue(session.worker.is_alive())
                self.api.nvmlShutdown.assert_not_called()
            finally:
                release.set()
                session.worker.join(5)
        self.assertFalse(session.worker.is_alive())
        self.api.nvmlShutdown.assert_called_once()
        session.__exit__(None, None, None)
        self.api.nvmlShutdown.assert_called_once()

    def test_shutdown_is_idempotent(self):
        self.session.api = self.api
        self.session.initialized = True
        self.session.__exit__(None, None, None)
        self.session.__exit__(None, None, None)
        self.api.nvmlShutdown.assert_called_once()
        self.api.nvmlDeviceSetPowerManagementLimit.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
