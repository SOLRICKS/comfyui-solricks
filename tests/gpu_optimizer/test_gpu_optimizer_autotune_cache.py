# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import sqlite3
from contextlib import closing
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

NODES = Path(__file__).resolve().parents[2] / "nodes"
sys.path.insert(0, str(NODES))
from gpu_optimizer import autotune_cache as cache
from gpu_optimizer import gpu_compute as compute
from gpu_optimizer import quantized_gemm as gemm
from gpu_optimizer.fusion import h3


class CacheFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "plans.sqlite3"
        self.device = torch.device("cpu")
        self.environment = patch.object(cache, "_environment", side_effect=lambda device, ns: "test-" + ns)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def store(self, ns="gemm"):
        return cache.PlanCache(self.device, ns, self.path)



class DiskCacheTests(CacheFixture):
    def test_roundtrip_across_instances_and_processes(self):
        key = ("shape", 4096, torch.float16, frozenset(("cuda", "triton")))
        plan = ("split", 2048)
        self.store().record(key, plan)
        self.assertEqual(self.store().lookup(key, (plan, ("split", 1024))), plan)
        script = '''import sys, torch
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from gpu_optimizer import autotune_cache as c
with patch.object(c, '_environment', return_value='test-gemm'):
    s = c.PlanCache(torch.device('cpu'), 'gemm', Path(sys.argv[2]))
    assert s.lookup(('shape', 4096, torch.float16, frozenset(('triton', 'cuda'))), (('split', 2048),)) == ('split', 2048)
'''
        result = subprocess.run([sys.executable, "-c", script, str(NODES), str(self.path)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_environment_shape_and_current_allowlist(self):
        self.store().record(("shape", 512), ("split", 256))
        self.assertIsNone(self.store().lookup(("shape", 513), (("split", 256),)))
        self.assertIsNone(self.store().lookup(("shape", 512), (("split", 128),)))
        self.assertIsNone(self.store("h3").lookup(("shape", 512), (("split", 256),)))
        with patch.object(cache, "_environment", return_value="updated-driver"):
            self.assertIsNone(self.store().lookup(("shape", 512), (("split", 256),)))

    def test_missing_fingerprint_never_creates_disk_file(self):
        with patch.object(cache, "_environment", return_value=None):
            self.store().record((1,), "flat")
        self.assertFalse(self.path.exists())

    def test_no_native_or_unknown_object_is_serialized(self):
        s = self.store()
        s.record(("missing",), None)
        s.record((torch.ones(1),), "flat")
        self.assertFalse(self.path.exists())

    def test_corrupt_database_and_permission_failure_are_optional(self):
        self.path.write_bytes(b"not a sqlite database")
        s = self.store()
        self.assertIsNone(s.lookup((1,), ("flat",)))
        s.record((1,), "flat")
        self.assertEqual(self.path.read_bytes(), b"not a sqlite database")
        with patch.object(cache.Path, "mkdir", side_effect=PermissionError("read-only")):
            self.store().record((1,), "flat")

    def test_locked_read_recovers_next_session(self):
        self.store().record((1,), "flat")
        reader = self.store()
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN EXCLUSIVE")
            self.assertIsNone(reader.lookup((1,), ("flat",)))
            self.assertFalse(reader._unavailable)
            self.assertFalse(reader.available())
            with patch.object(cache.sqlite3, "connect", side_effect=AssertionError("repeated timeout")):
                self.assertIsNone(reader.lookup((1,), ("flat",)))
                reader.record((2,), "flat")
                reader.discard((1,))
            conn.rollback()
        reader.begin_session()
        self.assertTrue(reader.available())
        self.assertEqual(reader.lookup((1,), ("flat",)), "flat")

    def test_locked_write_and_discard_recover_next_session(self):
        for operation in ("record", "discard"):
            with self.subTest(operation=operation):
                writer = self.store()
                writer.record((1,), "flat")
                with closing(sqlite3.connect(self.path)) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if operation == "record":
                        writer.record((2,), "flat")
                    else:
                        writer.discard((1,))
                    self.assertFalse(writer._unavailable)
                    self.assertFalse(writer.available())
                    self.assertEqual(writer.saved, 1)
                    with patch.object(writer, "_connect", side_effect=AssertionError("repeated timeout")):
                        writer.record((3,), "flat")
                        writer.discard((1,))
                    conn.rollback()
                writer.begin_session()
                self.assertEqual(writer.lookup((1,), ("flat",)), "flat")
                self.assertIsNone(writer.lookup((2,), ("flat",)))
                writer.record((2,), "flat")
                writer.discard((1,))
                self.assertEqual(writer.saved, 2)
                self.assertEqual(self.store().lookup((2,), ("flat",)), "flat")
                self.assertIsNone(self.store().lookup((1,), ("flat",)))
                self.store().discard((2,))

    def test_extended_lock_codes_and_permanent_errors(self):
        for code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED,
                     sqlite3.SQLITE_BUSY | 0x200, sqlite3.SQLITE_LOCKED | 0x100):
            store = self.store()
            error = sqlite3.OperationalError("test")
            error.sqlite_errorcode = code
            store._failed(error)
            self.assertFalse(store.available())
            store.begin_session()
            self.assertTrue(store.available())
        for error in (sqlite3.OperationalError("database is locked"),
                      sqlite3.OperationalError("database table is locked: plans")):
            store = self.store()
            store._failed(error)
            self.assertFalse(store.available())
            store.begin_session()
            self.assertTrue(store.available())
        for error in (sqlite3.DatabaseError("corrupt"), PermissionError("read-only"),
                      sqlite3.OperationalError("no such table: plans")):
            store = self.store()
            store._failed(error)
            store.begin_session()
            self.assertFalse(store.available())

    def test_eviction_and_discard(self):
        with patch.object(cache, "_MAX_ENTRIES", 3):
            s = self.store()
            for i in range(5):
                s.record((i,), "flat")
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0], 3)
        self.assertIsNone(self.store().lookup((0,), ("flat",)))
        self.assertEqual(self.store().lookup((4,), ("flat",)), "flat")
        self.store().discard((4,))
        self.assertIsNone(self.store().lookup((4,), ("flat",)))

    def test_concurrent_writers_preserve_independent_entries(self):
        self.store().record(("init",), "flat")
        barrier = threading.Barrier(4)
        def writer(i):
            barrier.wait()
            self.store().record((i,), ("split", i))
        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        for i in range(4):
            self.assertEqual(self.store().lookup((i,), (("split", i),)), ("split", i))


class FingerprintTests(unittest.TestCase):
    def test_driver_gpu_and_comfy_revision_invalidate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "comfy" / "ldm" / "modules" / "attention.py"
            upstream.parent.mkdir(parents=True)
            upstream.write_text("# attention", encoding="utf-8")
            (root / ".git").mkdir()
            head = root / ".git" / "HEAD"
            head.write_text("a" * 40, encoding="utf-8")
            mod = types.ModuleType("comfy.ldm.modules.attention")
            mod.__file__ = str(upstream)
            props = types.SimpleNamespace(name="GPU A", major=8, minor=6, total_memory=24*1024**3,
                                          multi_processor_count=82, uuid="GPU-1")
            device = torch.device("cuda:0")
            self.addCleanup(cache._environment.cache_clear)
            with (patch.dict(sys.modules, {mod.__name__: mod}),
                  patch.object(torch.cuda, "is_initialized", return_value=True),
                  patch.object(torch.cuda, "get_device_properties", return_value=props),
                  patch.object(cache, "_driver_version", return_value="driver-a") as driver,
                  patch.object(cache, "_version", return_value="test")):
                def fingerprint():
                    cache._environment.cache_clear()
                    return cache._environment(device, "attention")
                original = fingerprint()
                self.assertIsNotNone(original)
                self.assertEqual(fingerprint(), original)
                driver.return_value = "driver-b"
                self.assertNotEqual(fingerprint(), original)
                driver.return_value = "driver-a"
                props.uuid = "GPU-2"
                self.assertNotEqual(fingerprint(), original)
                props.uuid = "GPU-1"
                head.write_text("b" * 40, encoding="utf-8")
                self.assertNotEqual(fingerprint(), original)
                driver.return_value = None
                self.assertIsNone(fingerprint())



class IntegrationTests(CacheFixture):
    def new_tuner(self):
        tuner = gemm.GemmTuner(self.device, type(None), None, None)
        tuner.disk_cache = self.store()
        return tuner

    def test_gemm_cold_then_warm_validates_before_dispatch(self):
        x = torch.ones(8, 4)
        w = torch.ones(3, 4)
        native = torch.nn.functional.linear
        key, plan = ("float", None, None), ("split", 4)
        ref = native(x, w)
        cold = self.new_tuner()
        def probe(k, *args):
            cold.plans[k] = plan
            cold.probes += 1
            return plan
        with (patch.object(cold, "_layout", return_value=key),
              patch.object(cold, "_candidates", return_value=(plan,)),
              patch.object(cold, "_room", return_value=True),
              patch.object(cold, "_probe", side_effect=probe)):
            self.assertTrue(torch.equal(cold("layer", None, native, x, w, None), ref))
        self.assertEqual(cold.disk_cache.saved, 1)
        warm = self.new_tuner()
        with (patch.object(warm, "_layout", return_value=key),
              patch.object(warm, "_candidates", return_value=(plan,)),
              patch.object(warm, "_room", return_value=True),
              patch.object(warm, "_probe", side_effect=AssertionError("repeated full benchmark")),
              patch.object(warm, "_validate", wraps=warm._validate) as validate):
            self.assertTrue(torch.equal(warm("layer", None, native, x, w, None), ref))
            self.assertEqual(warm.calls, 0)
            self.assertEqual(warm.validations, 1)
            self.assertTrue(torch.equal(warm("layer", None, native, x, w, None), ref))
            self.assertEqual(warm.calls, 1)
            self.assertEqual(warm.probes, 0)
            self.assertEqual(warm.disk_cache.hits, 1)
            # A second layer with the same shape has to validate again.
            self.assertTrue(torch.equal(warm("other", None, native, x, w, None), ref))
            self.assertEqual(validate.call_count, 2)

    def test_gemm_restored_plan_respects_memory_and_exactness(self):
        key, plan = ("float", None, None), ("split", 4)
        self.store().record((False, key), plan)
        tuner = self.new_tuner()
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        native = torch.nn.functional.linear
        with (patch.object(tuner, "_layout", return_value=key),
              patch.object(tuner, "_candidates", return_value=(plan,)),
              patch.object(tuner, "_room", return_value=False) as room,
              patch.object(tuner, "_validate", return_value=False) as validate,
              patch.object(tuner, "_run", side_effect=AssertionError("unvalidated dispatch"))):
            self.assertTrue(torch.equal(tuner("layer", None, native, x, w, None), native(x, w)))
            validate.assert_not_called()
            room.return_value = True
            self.assertTrue(torch.equal(tuner("layer", None, native, x, w, None), native(x, w)))
            validate.assert_called_once()
            self.assertTrue(torch.equal(tuner("layer", None, native, x, w, None), native(x, w)))
            self.assertEqual(tuner.calls, 0)
        self.assertIsNone(self.store().lookup((False, key), (plan,)))

    def test_gemm_cache_miss_is_not_repeated_after_probe_budget(self):
        self.store().record(("other",), "flat")
        tuner = self.new_tuner()
        tuner.probes = gemm._MAX_PROBES
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        key = ("float", None, None)
        with (patch.object(tuner, "_layout", return_value=key),
              patch.object(tuner, "_candidates", return_value=(("split", 4),)) as candidates,
              patch.object(tuner.disk_cache, "lookup", wraps=tuner.disk_cache.lookup) as lookup):
            for _ in range(3):
                tuner("layer", None, torch.nn.functional.linear, x, w, None)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(candidates.call_count, 1)

    def test_gemm_measured_native_win_is_reused_but_expires(self):
        key, plan = ("float", None, None), ("split", 4)
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        native = torch.nn.functional.linear
        cold = self.new_tuner()
        timings = iter((1., 1., 1., 1.2))
        with (patch.object(cold, "_layout", return_value=key),
              patch.object(cold, "_candidates", return_value=(plan,)),
              patch.object(cold, "_room", return_value=True),
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(timings)))):
            self.assertTrue(torch.equal(cold("layer", None, native, x, w, None), native(x, w)))
        self.assertIn(key, cold.native_measured)
        self.assertEqual(cold.disk_cache.saved, 1)
        warm = self.new_tuner()
        with (patch.object(warm, "_layout", return_value=key),
              patch.object(warm, "_candidates", return_value=(plan,)),
              patch.object(warm, "_probe", side_effect=AssertionError("repeated losing benchmark"))):
            self.assertTrue(torch.equal(warm("layer", None, native, x, w, None), native(x, w)))
        self.assertEqual(warm.disk_cache.hits, 1)
        native_key = gemm._native_cache_key(False, key, (plan,))
        with patch.object(cache, "_NATIVE_TTL_NS", 0):
            self.assertIsNone(self.store().lookup(native_key, ("native",)))

    def test_gemm_inexact_or_partial_probe_does_not_save_native(self):
        key, plan = ("float", None, None), ("split", 4)
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        native = torch.nn.functional.linear
        cold = self.new_tuner()
        timings = iter((2., 2., 2., 1., 2.))
        with (patch.object(cold, "_layout", return_value=key),
              patch.object(cold, "_candidates", return_value=(plan,)),
              patch.object(cold, "_room", return_value=True),
              patch.object(cold, "_run", return_value=native(x, w) + 1),
              patch.object(gemm, "_timed", side_effect=lambda fn, d: (fn(), next(timings)))):
            self.assertTrue(torch.equal(cold("layer", None, native, x, w, None), native(x, w)))
        self.assertNotIn(key, cold.native_measured)
        self.assertEqual(cold.disk_cache.saved, 0)

    def test_h3_cold_and_warm_full_segment_validation(self):
        segment = torch.ones(32, 32, dtype=torch.float16)
        native = lambda t: t.add_(1)
        plan = (4, 256)
        candidates = [("flat", native), (plan, native)]
        for kind in ("modulation", "gate"):
            key = (kind, tuple(segment.shape), segment.dtype)
            cold = h3._H3Fusion(None, None, self.device)
            cold.disk_cache = self.store("h3")
            def measured(*args):
                cold.dispatch_reports.append((tuple(segment.shape), segment.dtype, 2., 1., plan))
                return plan
            with patch.object(cold, "_select_plan", side_effect=measured):
                self.assertEqual(cold._cached_plan(segment, native, candidates, "flat", key), plan)
            warm = h3._H3Fusion(None, None, self.device)
            warm.disk_cache = self.store("h3")
            with patch.object(warm, "_select_plan", side_effect=AssertionError("repeated full benchmark")):
                self.assertEqual(warm._cached_plan(segment, native, candidates, "flat", key), plan)
            self.assertEqual(warm.disk_cache.hits, 1)
            self.assertTrue(torch.equal(segment, torch.ones_like(segment)))

    def test_h3_native_decision_only_after_complete_measurements(self):
        x = torch.ones(32, 32, dtype=torch.float16)
        plan = (4, 256)
        key = ("gate", 1)
        fusion = h3._H3Fusion(None, None, self.device)
        fusion.disk_cache = self.store("h3")
        native = lambda t: t.add_(1)
        candidates = [(plan, native)]
        times = iter((1., 1., 2., 2., 1., 1.))
        with patch.object(h3, "_cuda_timed", side_effect=lambda fn, d: (fn(), next(times))[1]):
            self.assertEqual(fusion._cached_plan(x, native, candidates, "native", key), "native")
        self.assertEqual(fusion.disk_cache.saved, 1)
        warm = h3._H3Fusion(None, None, self.device)
        warm.disk_cache = self.store("h3")
        with patch.object(warm, "_select_plan", side_effect=AssertionError("repeated losing benchmark")):
            self.assertEqual(warm._cached_plan(x, native, candidates, "native", key), "native")
        self.assertEqual(warm.disk_cache.hits, 1)
        bad_key = ("gate", 2)
        times = iter((1., 1., 1., 1.))
        with patch.object(h3, "_cuda_timed", side_effect=lambda fn, d: (fn(), next(times))[1]):
            self.assertEqual(fusion._cached_plan(x, native, [(plan, lambda t: t.add_(2))], "native", bad_key), "native")
        self.assertIsNone(self.store("h3").lookup(bad_key, ("native",)))

    def test_h3_mismatch_never_launches_cached_plan_on_live_input(self):
        key, plan = ("gate", 1), (4, 256)
        self.store("h3").record(key, plan)
        fusion = h3._H3Fusion(None, None, self.device)
        fusion.disk_cache = self.store("h3")
        x = torch.ones(32, 32, dtype=torch.float16)
        with patch.object(fusion, "_select_plan", return_value="native") as probe:
            result = fusion._cached_plan(x, lambda t: t.add_(1), [(plan, lambda t: t.add_(2))], "native", key)
        self.assertEqual(result, "native")
        self.assertEqual(probe.call_count, 1)
        self.assertTrue(torch.equal(x, torch.ones_like(x)))
        self.assertIsNone(self.store("h3").lookup(key, (plan,)))

    def test_attention_reuses_validated_dense_plan_not_sparse(self):
        x = torch.ones(1, 2, 64, dtype=torch.float16)
        core = types.ModuleType("fixture")
        def original(*args, **kwargs):
            return x.clone()
        def candidate(*args, **kwargs):
            return x.clone()
        key = compute._signature(original, x, x, x, 1, False, False, None)
        choices = (("flash", candidate),)
        run = lambda fn: fn()
        for mode in ("Adaptive dense", compute.sparse_attention.MODE):
            cold = compute._Attention.__new__(compute._Attention)
            cold.mode, cold.device, cold.lock, cold.cache = mode, self.device, threading.Lock(), {}
            cold.disk_cache = self.store("attention")
            with patch.object(cold, "_benchmark", return_value=(candidate, 2., 1., "flash")):
                self.assertTrue(torch.equal(cold._run_probe(run, original, x, key, choices), x))
            warm = compute._Attention.__new__(compute._Attention)
            warm.mode, warm.device, warm.lock, warm.cache = mode, self.device, threading.Lock(), {}
            warm.disk_cache = self.store("attention")
            with patch.object(warm, "_benchmark", return_value=(candidate, 2., 1., "flash")) as benchmark:
                self.assertTrue(torch.equal(warm._run_probe(run, original, x, key, choices), x))
            self.assertEqual(benchmark.call_count, 0 if mode == "Adaptive dense" else 1)
            self.assertIs(warm.cache[key], candidate)
            self.assertEqual(warm.disk_cache.hits, 1 if mode == "Adaptive dense" else 0)



class CacheReuseRegressionTests(CacheFixture):
    def test_snapshot_reads_once_and_refreshes_next_session(self):
        writer, reader = self.store(), self.store()
        writer.record((1,), "native")
        with patch.object(cache.sqlite3, "connect", wraps=sqlite3.connect) as connect:
            self.assertEqual(reader.lookup((1,), ("native",)), "native")
            self.assertIsNone(reader.lookup((2,), ("native",)))
            self.assertEqual(reader.lookup((1,), ("native",)), "native")
            self.assertEqual(connect.call_count, 1)
        writer.record((2,), "native")
        reader.begin_session()
        self.assertEqual(reader.lookup((2,), ("native",)), "native")
        reader.discard((2,))
        self.assertIsNone(reader.lookup((2,), ("native",)))

    def test_sampler_refreshes_h3_and_dense_attention_without_clearing_ram(self):
        fusion = h3._H3Fusion(None, None, self.device)
        fusion.disk_cache = self.store("h3")
        attention = compute._Attention.__new__(compute._Attention)
        attention.mode = "Adaptive dense"
        attention.disk_cache = self.store("attention")
        attention.cache = {("existing",): object()}
        attention.probes = 2
        fusion.plans[("existing",)] = "flat"
        fusion.gate_plans[("existing",)] = "flat"
        options = {"transformer_options": {compute._OVERRIDE: attention}}
        patcher = types.SimpleNamespace(model_options=options)
        guider = types.SimpleNamespace(model_patcher=patcher, model_options=options)
        cfg = compute.runtime._Settings("Optimize", "Keep", False, False)
        sampler = compute.runtime._Sampler(cfg, self.device, fusion)
        with patch.object(sampler, "_device_changed", return_value=False):
            def lookup(*args):
                return tuple(s.lookup((1,), ("flat",)) for s in (fusion.disk_cache, attention.disk_cache))
            self.assertEqual(sampler(lookup, guider), (None, None))
            self.store("h3").record((1,), "flat")
            self.store("attention").record((1,), "flat")
            self.assertEqual(sampler(lookup, guider), ("flat", "flat"))
            self.assertEqual(fusion.plans, {("existing",): "flat"})
            self.assertEqual(fusion.gate_plans, {("existing",): "flat"})
            self.assertIn(("existing",), attention.cache)
            self.assertEqual(attention.probes, 2)
            del guider.model_options
            self.store("attention").discard((1,))
            self.assertEqual(sampler(lookup, guider), ("flat", None))

    def test_sampler_leaves_foreign_and_non_dense_attention_untouched(self):
        cfg = compute.runtime._Settings("Optimize", "Keep", False, False)
        sampler = compute.runtime._Sampler(cfg, self.device)
        foreign = types.SimpleNamespace(mode="Adaptive dense", disk_cache=self.store("attention"))
        owned = compute._Attention.__new__(compute._Attention)
        owned.mode = "Preserve"
        owned.disk_cache = self.store("attention")
        for attention in (foreign, owned):
            options = {"transformer_options": {compute._OVERRIDE: attention}}
            guider = types.SimpleNamespace(model_options=options)
            with patch.object(attention.disk_cache, "begin_session", side_effect=AssertionError("unexpected refresh")):
                self.assertEqual(sampler(lambda *args: 1, guider), 1)

    def test_native_candidate_order_and_ram_vs_disk_hits(self):
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        native = torch.nn.functional.linear
        key = ("int8_tensorwise", ("registry",), ("layout",), gemm._meta(x), gemm._meta(w), None, ("policy",))
        choices = (("backend", "cuda"), ("backend", "triton"))
        self.store().record(gemm._native_cache_key(True, key, choices), "native")
        tuner = gemm.GemmTuner(self.device, type(None), None, None)
        tuner.hardware_fast = True
        tuner.disk_cache = self.store()
        with (patch.object(tuner, "_layout", return_value=key),
              patch.object(tuner, "_candidates", return_value=choices[::-1]),
              patch.object(tuner, "_probe", side_effect=AssertionError("repeated benchmark"))):
            for run in range(2):
                summary = []
                with gemm.scope(tuner, summary):
                    for _ in range(3):
                        self.assertTrue(torch.equal(tuner("layer", None, native, x, w, None), native(x, w)))
                self.assertIn("0 probes", summary[0])
                self.assertIn("1 disk hits, 0 RAM plans reused" if run == 0 else
                              "0 disk hits, 1 RAM plans reused", summary[0])
        changed = key[:-1] + (("different precision",),)
        self.assertIsNone(self.store().lookup(gemm._native_cache_key(True, changed, choices), ("native",)))
        self.assertIsNone(self.store().lookup(gemm._native_cache_key(True, key, choices[:1]), ("native",)))

    def test_fresh_disk_record_after_previous_session_miss(self):
        x, w = torch.ones(8, 4), torch.ones(3, 4)
        native = torch.nn.functional.linear
        key, plan = ("float", None, None), ("split", 4)
        self.store().record(("unrelated",), "flat")
        tuner = gemm.GemmTuner(self.device, type(None), None, None)
        tuner.disk_cache = self.store()
        tuner.probes = gemm._MAX_PROBES
        with (patch.object(tuner, "_layout", return_value=key),
              patch.object(tuner, "_candidates", return_value=(plan,)),
              patch.object(tuner, "_probe", side_effect=AssertionError("budget exceeded"))):
            with gemm.scope(tuner):
                tuner("layer", None, native, x, w, None)
            self.store().record(gemm._native_cache_key(False, key, (plan,)), "native")
            with gemm.scope(tuner):
                tuner("layer", None, native, x, w, None)
            self.assertEqual(tuner.disk_cache.hits, 1)


class FingerprintImportOrderTests(unittest.TestCase):
    def test_gemm_fingerprint_does_not_depend_on_lazy_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {"comfy.ops": root / "comfy" / "ops.py",
                     "comfy.model_prefetch": root / "comfy" / "model_prefetch.py",
                     "comfy_kitchen": root / "comfy_kitchen" / "__init__.py",
                     "comfy_kitchen.registry": root / "comfy_kitchen" / "registry.py",
                     "comfy_kitchen.tensor.fp8": root / "comfy_kitchen" / "tensor" / "fp8.py"}
            modules = {}
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# fixture\n")
                modules[name] = types.ModuleType(name)
                modules[name].__file__ = str(path)
            props = types.SimpleNamespace(name="GPU A", major=8, minor=6, total_memory=24*1024**3,
                                          multi_processor_count=82, uuid="GPU-1")
            self.addCleanup(cache._environment.cache_clear)
            with (patch.dict(sys.modules, modules),
                  patch.object(torch.cuda, "is_initialized", return_value=True),
                  patch.object(torch.cuda, "get_device_properties", return_value=props),
                  patch.object(cache, "_driver_version", return_value="driver-a"),
                  patch.object(cache, "_version", return_value="test")):
                def fingerprint():
                    cache._environment.cache_clear()
                    return cache._environment(torch.device("cuda:0"), "gemm")
                before = fingerprint()
                self.assertIsNotNone(before)
                sys.modules.pop("comfy_kitchen.tensor.fp8")
                self.assertEqual(before, fingerprint())
                version_mod = types.ModuleType("comfyui_version")
                version_mod.__version__ = "late-import"
                sys.modules["comfyui_version"] = version_mod
                self.assertEqual(before, fingerprint())
                paths["comfy_kitchen.tensor.fp8"].write_text("# changed\n")
                self.assertNotEqual(before, fingerprint())


class H3RepatchRegressionTests(unittest.TestCase):
    def test_reconfiguring_loaded_root_rebinds_only_owned_verified_loop(self):
        from gpu_optimizer import h3_reuse as hr
        from gpu_optimizer import residual_reuse as reuse
        import functools
        if __package__:
            from .test_gpu_optimizer_legacy import fake_modules
        else:
            from test_gpu_optimizer_legacy import fake_modules

        class Block(torch.nn.Module):
            pass
        class Root(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(Block() for _ in range(12))
            def _run_blocks(self, h, t, segments, layout, options):
                return h
        root = Root()
        core = types.ModuleType("comfy.ldm.minimax.model")
        core.MiniMaxH3Model, core.DiTBlock = Root, Block
        mini = types.ModuleType("comfy.ldm.minimax")
        mini.model = core
        prefetch = types.ModuleType("comfy.model_prefetch")
        prefetch.make_prefetch_queue = lambda *a: None
        prefetch.prefetch_queue_pop = lambda *a: None
        modules = {**fake_modules, mini.__name__: mini, core.__name__: core, prefetch.__name__: prefetch}
        patcher = types.SimpleNamespace(model_options={}, object_patches={},
                    get_model_object=lambda name: root)
        patcher.add_object_patch = lambda name, fn: patcher.object_patches.__setitem__(name, fn)
        path = "diffusion_model._run_blocks"
        with (patch.dict(sys.modules, modules), patch.object(hr, "_h3_source_matches", return_value=True)):
            old, _ = hr.setup(patcher, torch.device("cpu"))
            self.assertIsNotNone(old)
            old_method = patcher.object_patches.pop(path)
            root._run_blocks = old_method
            new, status = hr.setup(patcher, torch.device("cpu"))
            self.assertIsNotNone(new, status)
            self.assertIsNot(old, new)
            self.assertIs(new.native.__func__, Root._run_blocks)
            self.assertIs(root._run_blocks, old_method)  # No mutation of live root.
            self.assertIs(getattr(patcher.object_patches[path].__func__, reuse._MARK), new)
            patcher.object_patches.clear()
            @functools.wraps(Root._run_blocks)
            def external(self, *args):
                return args[0]
            root._run_blocks = types.MethodType(external, root)
            policy, status = hr.setup(patcher, torch.device("cpu"))
            self.assertIsNone(policy)
            self.assertIn("already-patched", status)
            self.assertFalse(patcher.object_patches)


    def test_optimize_fast_transitions_on_shared_loaded_root(self):
        from gpu_optimizer import h3_reuse as hr
        from gpu_optimizer import residual_reuse as reuse
        import functools
        if __package__:
            from .test_gpu_optimizer_legacy import fake_modules
        else:
            from test_gpu_optimizer_legacy import fake_modules
        from gpu_optimizer.fusion import _FUSION_MARK

        class Block(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return args[0]

        class Root(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(Block() for _ in range(12))
            def _run_blocks(self, h, t, segments, layout, options):
                return h + 1

        root = Root()
        core = types.ModuleType("comfy.ldm.minimax.model")
        core.MiniMaxH3Model, core.DiTBlock = Root, Block
        core._mod_scale_shift = core._mod_gate = core._mod_row = lambda *a: None
        mini = types.ModuleType("comfy.ldm.minimax")
        mini.model = core
        prefetch = types.ModuleType("comfy.model_prefetch")
        prefetch.make_prefetch_queue = prefetch.prefetch_queue_pop = lambda *a: None
        modules = {**fake_modules, mini.__name__: mini, core.__name__: core,
                   prefetch.__name__: prefetch}
        path = "diffusion_model._run_blocks"
        device = torch.device("cpu")

        class Patcher:
            def __init__(self):
                self.object_patches = {}
                self.model_options = {}
            def get_model_object(self, name):
                if name in self.object_patches:
                    return self.object_patches[name]
                obj = root
                for item in name.split(".")[1:]:
                    obj = getattr(obj, item)
                return obj
            def add_object_patch(self, name, fn):
                self.object_patches[name] = fn
            def get_wrappers(self, *args):
                return []
            def remove_wrappers_with_key(self, *args):
                pass

        with (patch.dict(sys.modules, modules),
              patch.object(hr, "_h3_source_matches", return_value=True),
              patch.object(h3, "_h3_source_matches", return_value=True),
              patch.object(h3, "_installed", return_value=True),
              patch.object(h3, "_load_modulation_kernel", return_value=object())):
            # The actual fusion adapter installs the Optimize loop. ComfyUI's
            # clone cleanup removes patch entries but may leave a shared root live.
            optimize = Patcher()
            self.assertIsNotNone(h3._h3_setup(optimize, device)[0])
            old_fusion = optimize.object_patches[path]
            self.assertTrue(getattr(old_fusion.__func__, _FUSION_MARK))
            root._run_blocks = old_fusion
            fast = Patcher()
            self.assertIsNotNone(h3._h3_setup(fast, device)[0])
            self.assertNotIn(path, fast.object_patches)
            policy, status = hr.setup(fast, device)
            self.assertIsNotNone(policy, status)
            self.assertIs(policy.native.__func__, Root._run_blocks)
            self.assertIs(root._run_blocks, old_fusion)
            fast_method = fast.object_patches[path]
            root._run_blocks = fast_method
            # Optimize removes the Fast policy, which must not run reuse without
            # its sampler context even if the old bound method is still live.
            compute._clear_owned(fast, "sample", "apply")
            self.assertNotIn(path, fast.object_patches)
            self.assertEqual(root._run_blocks(1, None, [], None, {}), 2)
            self.assertIsNone(reuse._ACTIVE.get())
            self.assertIsNotNone(h3._h3_setup(fast, device)[0])
            again, status = hr.setup(fast, device)
            self.assertIsNotNone(again, status)
            self.assertIsNot(again, policy)
            self.assertIs(again.native.__func__, Root._run_blocks)
            self.assertIs(root._run_blocks, fast_method)

            # Fast can also have wrapped a freshly installed fusion loop.
            del root._run_blocks
            fresh = Patcher()
            self.assertIsNotNone(h3._h3_setup(fresh, device)[0])
            fresh_fusion = fresh.object_patches[path]
            old_policy, status = hr.setup(fresh, device)
            self.assertIsNotNone(old_policy, status)
            self.assertIs(old_policy.native, fresh_fusion)
            root._run_blocks = fresh.object_patches[path]
            next_policy, status = hr.setup(Patcher(), device)
            self.assertIsNotNone(next_policy, status)
            self.assertIs(next_policy.native.__func__, Root._run_blocks)

            # Even a wrapped callable is foreign unless ownership and binding
            # match the verified native implementation and the exact root.
            @functools.wraps(Root._run_blocks)
            def foreign(self, *args):
                return 99
            root._run_blocks = types.MethodType(foreign, root)
            self.assertIsNone(hr.setup(Patcher(), device)[0])
            setattr(foreign, _FUSION_MARK, True)
            root._run_blocks = types.MethodType(foreign, Root())
            self.assertIsNone(hr.setup(Patcher(), device)[0])
            foreign_patcher = Patcher()
            foreign_patcher.object_patches[path] = root._run_blocks
            self.assertIsNone(hr.setup(foreign_patcher, device)[0])



if __name__ == "__main__":
    unittest.main()
