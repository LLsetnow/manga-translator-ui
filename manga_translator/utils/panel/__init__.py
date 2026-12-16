import os
import tempfile

import cv2

from ..generic import imwrite_unicode
from .kumikolib import Kumiko

PANEL_DETECT_MAX_SIDE = 800


def get_panels_from_array(img_rgb, rtl=True, logger=None):
    orig_h, orig_w = img_rgb.shape[:2]
    max_side = max(orig_h, orig_w)
    scale = 1.0
    work_img = img_rgb
    if max_side > PANEL_DETECT_MAX_SIDE:
        scale = PANEL_DETECT_MAX_SIDE / float(max_side)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        work_img = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    tmp = tempfile.NamedTemporaryFile(suffix='.bmp', delete=False)
    path = tmp.name
    tmp.close()

    # Always use the unicode-safe writer.
    # If no logger is passed, create a default one.
    if not logger:
        import logging
        logger = logging.getLogger(__name__)
    try:
        imwrite_unicode(path, work_img, logger)
        k = Kumiko({'rtl': rtl})
        k.parse_image(path)
        infos = k.get_infos()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    panels = infos[0]['panels']
    if scale >= 1.0:
        return panels

    inv = 1.0 / scale
    scaled_panels = []
    for x, y, w, h in panels:
        sx = max(0, min(orig_w, int(round(x * inv))))
        sy = max(0, min(orig_h, int(round(y * inv))))
        sw = max(1, min(orig_w - sx, int(round(w * inv))))
        sh = max(1, min(orig_h - sy, int(round(h * inv))))
        scaled_panels.append([sx, sy, sw, sh])
    return scaled_panels
