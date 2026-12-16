import unittest
from unittest.mock import patch

import numpy as np

from manga_translator.utils.panel import get_panels_from_array
from manga_translator.utils.textblock import sort_regions


class _DummyRegion:
    def __init__(self, cx, cy):
        self.center = (cx, cy)
        self.xyxy = [cx - 10, cy - 10, cx + 10, cy + 10]
        self.panel_index = -1


class TestFastPanelSort(unittest.TestCase):
    def test_single_region_skips_panel_detection(self):
        img = np.zeros((1600, 1200, 3), dtype=np.uint8)
        r = _DummyRegion(100, 200)
        with patch("manga_translator.utils.textblock.get_panels_from_array") as mock_panels:
            out = sort_regions([r], right_to_left=True, img=img)
            self.assertEqual(out, [r])
            mock_panels.assert_not_called()

    def test_webtoon_strip_skips_panel_detection_and_sorts_top_to_bottom(self):
        img = np.zeros((2500, 720, 3), dtype=np.uint8)
        r_bottom = _DummyRegion(300, 2100)
        r_top = _DummyRegion(350, 300)
        with patch("manga_translator.utils.textblock.get_panels_from_array") as mock_panels:
            out = sort_regions([r_bottom, r_top], right_to_left=True, img=img)
            self.assertEqual(out, [r_top, r_bottom])
            mock_panels.assert_not_called()

    def test_get_panels_downscales_and_restores_coordinates(self):
        # Create a 1600x1600 page with 2 distinct black-bordered panels on white background
        img = np.full((1600, 1600, 3), 255, dtype=np.uint8)
        img[80:740, 80:1520] = 0
        img[100:720, 100:1500] = 200
        img[820:1520, 80:1520] = 0
        img[840:1500, 100:1500] = 180
        panels = get_panels_from_array(img, rtl=True)
        self.assertGreaterEqual(len(panels), 2)
        for x, y, w, h in panels:
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 1600)
            self.assertLessEqual(y + h, 1600)


if __name__ == "__main__":
    unittest.main()
