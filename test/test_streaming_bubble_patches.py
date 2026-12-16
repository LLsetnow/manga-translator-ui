import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from manga_translator.mode.share import MangaShare
from manga_translator.translators.openai import _extract_streamed_numbered_translations


def _parse_frames(raw_frames: list[bytes]) -> list[tuple[int, bytes]]:
    joined = b"".join(raw_frames)
    out = []
    pos = 0
    while pos < len(joined):
        status = joined[pos]
        length = int.from_bytes(joined[pos + 1:pos + 5], "big")
        out.append((status, joined[pos + 5:pos + 5 + length]))
        pos += 5 + length
    return out


class TestStreamingBubblePatches(unittest.TestCase):
    def test_incremental_numbered_json_parser(self):
        full = '{\n  "translations": [\n    {"id": 1, "translation": "你好，世界"},\n    {"id": 2, "translation": "第二句！"}\n  ]\n}'
        allowed = {1, 2}
        emitted = set()
        collected = []
        buf = ""
        for ch in full:
            buf += ch
            newly = _extract_streamed_numbered_translations(buf, allowed, emitted)
            collected.extend(newly)
        self.assertEqual(collected, [(1, "你好，世界"), (2, "第二句！")])
        # Calling again emits nothing new
        self.assertEqual(_extract_streamed_numbered_translations(buf, allowed, emitted), [])

    def test_stream_patch_frame_emitted_before_full_result(self):
        img = Image.new("RGB", (320, 480), (240, 240, 240))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        jpg = buf.getvalue()

        class _FakeManga:
            def __init__(self):
                self.verbose = False
                self.batch_concurrent = False
                self._stream_result_callback = None
                self._stream_patch_callback = None
                self._stream_progress_callback = None
                self._runtime_result_root = None

            async def translate_batch(self, images_with_configs, save_info=None):
                out_dir = Path(save_info["output_folder"])
                out_dir.mkdir(parents=True, exist_ok=True)
                ctxs = []
                for im, _cfg in images_with_configs:
                    out_file = out_dir / (Path(im.name).stem + ".jpg")
                    im.save(out_file, format="JPEG", quality=90)
                    ctx = SimpleNamespace(
                        image_name=im.name,
                        img_rgb=np.array(im),
                        result=im.copy(),
                        output_path=str(out_file),
                    )
                    if self._stream_patch_callback:
                        patch_rgb = np.full((80, 120, 3), 255, dtype=np.uint8)
                        self._stream_patch_callback(ctx, 0, 40, 60, 120, 80, patch_rgb)
                    if self._stream_result_callback:
                        self._stream_result_callback(ctx)
                    ctxs.append(ctx)
                return ctxs

        with tempfile.TemporaryDirectory() as tmp:
            svc = object.__new__(MangaShare)
            svc.manga = _FakeManga()
            svc.desktop_config = SimpleNamespace()
            svc.save_info = {"format": "jpg", "save_quality": 90, "overwrite": True}
            svc.progress_queue = asyncio.Queue()
            svc.lock = asyncio.Lock()
            svc._active_job = None
            svc._active_job_started_at = 0.0
            svc._lock_waiters = 0
            svc._resolve_output_folder = lambda _req="": Path(tmp)
            svc._release_lock = lambda: None

            payload = {
                "taskId": "task-patch-1",
                "runId": "run-patch",
                "sourceUrl": "https://example.com/ch1",
                "binaryResults": True,
                "streamPatches": True,
                "images": [
                    {"imageBytes": jpg, "filename": "01.jpg", "pageIndex": 0, "imageUrl": "https://example.com/01.jpg"},
                ],
            }
            asyncio.run(svc.run_batch_image_method(payload))

            raw_frames = []
            while not svc.progress_queue.empty():
                raw_frames.append(svc.progress_queue.get_nowait())
            frames = _parse_frames(raw_frames)
            statuses = [st for st, _ in frames]
            self.assertIn(5, statuses)
            self.assertIn(4, statuses)
            self.assertLess(statuses.index(5), statuses.index(4))

            patch_payload = next(p for st, p in frames if st == 5)
            ml = int.from_bytes(patch_payload[:4], "big")
            meta = json.loads(patch_payload[4:4 + ml].decode("utf-8"))
            patch_img = Image.open(io.BytesIO(patch_payload[4 + ml:]))
            self.assertEqual(meta["type"], "patch")
            self.assertEqual((meta["x"], meta["y"], meta["w"], meta["h"]), (40, 60, 120, 80))
            self.assertEqual(patch_img.size, (120, 80))


if __name__ == "__main__":
    unittest.main()
