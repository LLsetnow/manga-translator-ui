import asyncio
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from manga_translator.mode.share import (
    BATCH_BINARY_STREAM_VERSION,
    MangaShare,
    _build_binary_result_frame,
    _encode_stream_result_image,
    _prepare_batch_input_image,
)


def _make_jpeg_bytes(color=(120, 40, 200), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _parse_frames(raw_frames: list[bytes]) -> list[tuple[int, bytes]]:
    joined = b"".join(raw_frames)
    out = []
    pos = 0
    while pos < len(joined):
        status = joined[pos]
        length = int.from_bytes(joined[pos + 1:pos + 5], "big")
        payload = joined[pos + 5:pos + 5 + length]
        out.append((status, payload))
        pos += 5 + length
    return out


class TestSharedBackendTransportSpeed(unittest.TestCase):
    def test_prepare_batch_input_preserves_jpeg_bytes(self):
        jpg = _make_jpeg_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            img, out_path = _prepare_batch_input_image(jpg, Path(tmp), "p1.jpg")
            self.assertEqual(img.size, (64, 48))
            self.assertEqual(out_path.read_bytes(), jpg)

    def test_encode_stream_result_reuses_saved_jpeg(self):
        jpg = _make_jpeg_bytes((10, 20, 30))
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "page1.jpg"
            saved.write_bytes(jpg)
            ctx = SimpleNamespace(result=Image.new("RGB", (64, 48), (255, 0, 0)))
            raw, mime = _encode_stream_result_image(ctx, saved, {"format": "jpg", "save_quality": 90})
            self.assertEqual(mime, "image/jpeg")
            self.assertEqual(raw, jpg)

    def test_batch_binary_result_frame_and_isolation(self):
        jpg1 = _make_jpeg_bytes((10, 100, 200))
        out_jpg = _make_jpeg_bytes((200, 100, 10))

        class _FakeManga:
            def __init__(self):
                self.verbose = False
                self.batch_concurrent = False
                self._stream_result_callback = None
                self._stream_progress_callback = None
                self._runtime_result_root = None

            async def translate_batch(self, images_with_configs, save_info=None):
                out_dir = Path(save_info["output_folder"])
                out_dir.mkdir(parents=True, exist_ok=True)
                ctxs = []
                for img, _cfg in images_with_configs:
                    out_file = out_dir / (Path(img.name).stem + ".jpg")
                    out_file.write_bytes(out_jpg)
                    ctx = SimpleNamespace(
                        image_name=img.name,
                        result=img,
                        output_path=str(out_file),
                    )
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
                "taskId": "task-bin-1",
                "runId": "run-1",
                "sourceUrl": "https://example.com/ch1",
                "binaryResults": True,
                "images": [
                    {"imageBytes": jpg1, "filename": "01.jpg", "pageIndex": 0, "imageUrl": "https://example.com/01.jpg"},
                    {"imageBytes": b"not-an-image", "filename": "02.jpg", "pageIndex": 1, "imageUrl": "https://example.com/02.jpg"},
                ],
            }
            asyncio.run(svc.run_batch_image_method(payload))

            raw_frames = []
            while not svc.progress_queue.empty():
                raw_frames.append(svc.progress_queue.get_nowait())
            frames = _parse_frames(raw_frames)

            binary_results = [p for st, p in frames if st == 4]
            self.assertEqual(len(binary_results), 1)
            meta_len = int.from_bytes(binary_results[0][:4], "big")
            meta = json.loads(binary_results[0][4:4 + meta_len].decode("utf-8"))
            img_bytes = binary_results[0][4 + meta_len:]
            self.assertEqual(meta["type"], "result")
            self.assertEqual(meta["pageIndex"], 0)
            self.assertEqual(meta["mimeType"], "image/jpeg")
            self.assertEqual(img_bytes, out_jpg)

            # Corrupt second page must be isolated as a per-page error frame
            json_events = [json.loads(p.decode("utf-8")) for st, p in frames if st == 0]
            page_errors = [e for e in json_events if e.get("type") == "error" and e.get("pageIndex") == 1]
            self.assertEqual(len(page_errors), 1)

            done_frames = [json.loads(p.decode("utf-8")) for st, p in frames if st == 3]
            self.assertEqual(len(done_frames), 1)
            self.assertEqual(done_frames[0]["type"], "done")


if __name__ == "__main__":
    unittest.main()
