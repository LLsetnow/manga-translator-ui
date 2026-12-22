"""Regression tests for the placement of text in stitched speech bubbles."""
from pathlib import Path
import importlib.util

import cv2
import numpy as np

# Exercise the geometry without importing the model/runtime stack.
_spec = importlib.util.spec_from_file_location(
    'bubble_centering',
    Path(__file__).resolve().parents[1] / 'manga_translator/rendering/bubble_centering.py',
)
_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
center = _geometry.vertically_center_in_bubble


def _fixture():
    image = np.full((390, 520, 3), 15, dtype=np.uint8)
    cv2.ellipse(image, (256, 205), (145, 88), 0, 0, 360, (248, 248, 248), -1)
    cv2.rectangle(image, (187, 156), (320, 179), (25, 25, 25), -1)
    box = (179, 151, 330, 184)
    quad = np.array([[[179, 151], [330, 151], [330, 184], [179, 184]]], dtype=np.float32)
    return image, box, quad


def test_uses_complete_stitched_bubble_not_ocr_box():
    image, box, quad = _fixture()
    stitched = np.concatenate((image[:202], image[202:]), axis=0)
    moved = center(stitched, box, quad)
    assert np.allclose(moved[..., 0], quad[..., 0])
    assert abs(moved[..., 1].mean() - 205) < 1
    assert np.allclose(np.diff(moved, axis=1), np.diff(quad, axis=1))


def test_keeps_ocr_placement_for_cropped_bubble_and_white_panel():
    image, box, quad = _fixture()
    assert center(image[:202], box, quad) is quad
    assert center(np.full_like(image, 248), box, quad) is quad


def test_never_moves_to_a_collision_or_past_the_bubble_outline():
    image, box, quad = _fixture()
    neighbor = quad + (0, 38)
    assert center(image, box, quad, [neighbor]) is quad
    wide = quad.copy()
    wide[0, [0, 3], 0] = 46
    assert center(image, box, wide) is wide


def test_rich_text_body_center_is_preserved_separately_from_decoration():
    image, box, quad = _fixture()
    body_center_y = quad[..., 1].mean() + 6
    moved = center(image, box, quad, body_center_y=body_center_y)
    assert abs(moved[..., 1].mean() + 6 - 205) < 1
