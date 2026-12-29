import concurrent.futures
import importlib.util
from pathlib import Path
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
_gpu_lock_spec = importlib.util.spec_from_file_location(
    "gpu_lock",
    ROOT / "manga_translator" / "utils" / "gpu_lock.py",
)
_gpu_lock_mod = importlib.util.module_from_spec(_gpu_lock_spec)
_gpu_lock_spec.loader.exec_module(_gpu_lock_mod)
get_gpu_inference_lock = _gpu_lock_mod.get_gpu_inference_lock
gpu_inference_guard = _gpu_lock_mod.gpu_inference_guard


class TestQtCudaThreadSafety(unittest.TestCase):
    def test_gpu_inference_guard_serializes_threads_and_allows_reentry(self):
        active = 0
        max_active = 0
        state_lock = threading.Lock()

        def worker():
            nonlocal active, max_active
            with gpu_inference_guard():
                # Re-entrant acquisition on the same thread must not deadlock.
                with gpu_inference_guard():
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                    time.sleep(0.02)
                    with state_lock:
                        active -= 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker) for _ in range(8)]
            for future in futures:
                future.result()

        self.assertEqual(max_active, 1)
        self.assertIsInstance(get_gpu_inference_lock(), type(threading.RLock()))

    def test_share_and_pipeline_bootstrap_qt_before_workers(self):
        share_src = (ROOT / "manga_translator" / "mode" / "share.py").read_text(encoding="utf-8")
        self.assertIn("ensure_qt_runtime()", share_src)
        self.assertIn("set_font(DEFAULT_FONT_FAMILY)", share_src)

        pipeline_src = (ROOT / "manga_translator" / "utils" / "concurrent_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("ensure_qt_runtime()", pipeline_src)
        self.assertIn("threading.main_thread()", pipeline_src)

    def test_rendering_dispatch_uses_qt_render_lock(self):
        render_src = (ROOT / "manga_translator" / "rendering" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("with text_render.qt_render_lock:", render_src)

    def test_gpu_stages_use_gpu_inference_guard(self):
        translator_src = (ROOT / "manga_translator" / "manga_translator.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(translator_src.count("with gpu_inference_guard():"), 7)

        mangalens_src = (ROOT / "manga_translator" / "utils" / "mangalens_detector.py").read_text(encoding="utf-8")
        self.assertIn("with gpu_inference_guard():", mangalens_src)


if __name__ == "__main__":
    unittest.main()
