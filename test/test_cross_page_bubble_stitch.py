import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from manga_translator.mode.share import (
    MangaShare,
    _has_cross_page_bubble_seam,
)


def _make_sliced_bubble_pair(w=400, h1=220, h2=200):
    full = Image.new("RGB", (w, h1 + h2), (20, 20, 25))
    draw = ImageDraw.Draw(full)
    # Draw a white speech bubble crossing the cut line y=h1
    draw.ellipse((80, h1 - 90, 320, h1 + 90), fill=(252, 252, 252), outline=(10, 10, 10), width=4)
    # Draw dark text strokes above, across, and below the seam
    draw.rectangle((140, h1 - 35, 260, h1 - 15), fill=(15, 15, 15))
    draw.rectangle((150, h1 - 5, 250, h1 + 8), fill=(15, 15, 15))
    draw.rectangle((140, h1 + 20, 260, h1 + 40), fill=(15, 15, 15))
    return full.crop((0, 0, w, h1)), full.crop((0, h1, w, h1 + h2))


def _to_jpg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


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


class TestCrossPageBubbleStitch(unittest.TestCase):
    def test_detects_bubble_seam_and_ignores_uniform_margin(self):
        top, bot = _make_sliced_bubble_pair()
        self.assertTrue(_has_cross_page_bubble_seam(top, bot))

        black_a = Image.new("RGB", (400, 200), (0, 0, 0))
        black_b = Image.new("RGB", (400, 200), (0, 0, 0))
        self.assertFalse(_has_cross_page_bubble_seam(black_a, black_b))

        white_a = Image.new("RGB", (400, 200), (255, 255, 255))
        white_b = Image.new("RGB", (400, 200), (255, 255, 255))
        self.assertFalse(_has_cross_page_bubble_seam(white_a, white_b))

    def test_batch_stitches_translates_and_splits_back_cleanly(self):
        top, bot = _make_sliced_bubble_pair(400, 220, 200)
        standalone = Image.new("RGB", (400, 180), (10, 10, 10))
        seen_sizes = []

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
                    seen_sizes.append(img.size)
                    out_file = out_dir / (Path(img.name).stem + ".jpg")
                    img.save(out_file, format="JPEG", quality=90)
                    ctx = SimpleNamespace(
                        image_name=img.name,
                        result=img.copy(),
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
                "taskId": "task-stitch-1",
                "runId": "run-stitch",
                "sourceUrl": "https://example.com/ch1",
                "binaryResults": True,
                "images": [
                    {"imageBytes": _to_jpg_bytes(top), "filename": "01.jpg", "pageIndex": 0, "imageUrl": "https://example.com/01.jpg"},
                    {"imageBytes": _to_jpg_bytes(bot), "filename": "02.jpg", "pageIndex": 1, "imageUrl": "https://example.com/02.jpg"},
                    {"imageBytes": _to_jpg_bytes(standalone), "filename": "03.jpg", "pageIndex": 2, "imageUrl": "https://example.com/03.jpg"},
                ],
            }
            asyncio.run(svc.run_batch_image_method(payload))

            # Page 0 + Page 1 must be stitched into 400x420; Page 2 stays 400x180
            self.assertEqual(seen_sizes, [(400, 420), (400, 180)])

            raw_frames = []
            while not svc.progress_queue.empty():
                raw_frames.append(svc.progress_queue.get_nowait())
            frames = _parse_frames(raw_frames)
            bin_frames = [p for st, p in frames if st == 4]
            self.assertEqual(len(bin_frames), 3)

            returned = {}
            for payload_bytes in bin_frames:
                ml = int.from_bytes(payload_bytes[:4], "big")
                meta = json.loads(payload_bytes[4:4 + ml].decode("utf-8"))
                img = Image.open(io.BytesIO(payload_bytes[4 + ml:]))
                returned[meta["pageIndex"]] = img.size

            self.assertEqual(returned[0], (400, 220))
            self.assertEqual(returned[1], (400, 200))
            self.assertEqual(returned[2], (400, 180))


if __name__ == "__main__":
    unittest.main()
