"""Conservative positioning inside a complete, light speech bubble."""
import cv2
import numpy as np


def _closed_bubble_body(image: np.ndarray, text_box):
    """Return a local filled contour and its origin, not an OCR bounding box."""
    x0, y0, x1, y1 = map(int, text_box)
    width, height = x1 - x0, y1 - y0
    ih, iw = image.shape[:2]
    if width < 4 or height < 4 or not (0 <= x0 < x1 <= iw and 0 <= y0 < y1 <= ih):
        return None
    padding = min(512, max(32, int(max(width, height) * 0.8)))
    left, top = max(0, x0 - padding), max(0, y0 - padding)
    right, bottom = min(iw, x1 + padding), min(ih, y1 + padding)
    gray = cv2.cvtColor(image[top:bottom, left:right, :3], cv2.COLOR_RGB2GRAY)
    bright = (gray >= 225).astype(np.uint8)
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = (x0 + x1) / 2 - left, (y0 + y1) / 2 - top
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Panels, blank scroll gutters, and a bubble truncated by the input
        # boundary must not be treated as complete speech bubbles.
        if x == 0 or y == 0 or x + w == bright.shape[1] or y + h == bright.shape[0]:
            continue
        if w < width or h < height or w > width * 4 or h > height * 6:
            continue
        area = cv2.contourArea(contour)
        if area < 0.55 * w * h or cv2.pointPolygonTest(contour, (sx, sy), False) < 0:
            continue
        body = np.zeros_like(bright)
        cv2.drawContours(body, [contour], -1, 1, thickness=cv2.FILLED)
        text_area = body[y0 - top:y1 - top, x0 - left:x1 - left]
        if np.count_nonzero(text_area) < 0.9 * width * height:
            continue
        center_y = cv2.moments(contour)['m01'] / area + top
        return body, (left, top), center_y
    return None


def vertically_center_in_bubble(image, text_box, dst_points, neighbors=(), *, body_center_y=None):
    """Move an ordinary text quad vertically only when the full move is safe."""
    points = np.asarray(dst_points)
    if points.shape != (1, 4, 2) or not np.isfinite(points).all():
        return dst_points
    bubble = _closed_bubble_body(image, text_box)
    if bubble is None:
        return dst_points
    mask, origin, center_y = bubble
    if body_center_y is None:
        body_center_y = np.mean(points[0, :, 1])
    dy = center_y - body_center_y
    if abs(dy) < 1:
        return dst_points

    moved = points.astype(np.float32, copy=True)
    moved[..., 1] += dy
    local = np.rint(moved[0] - origin).astype(np.int32)
    if (local < 0).any() or (local[:, 0] >= mask.shape[1]).any() or (local[:, 1] >= mask.shape[0]).any():
        return dst_points
    footprint = np.zeros_like(mask)
    cv2.fillConvexPoly(footprint, local, 1)
    if np.any((footprint > 0) & (mask == 0)):
        return dst_points

    for other in neighbors:
        quad = np.asarray(other, dtype=np.float32)
        if quad.shape == (1, 4, 2) and np.isfinite(quad).all():
            overlap, _ = cv2.intersectConvexConvex(moved[0], quad[0])
            if overlap > 0:
                return dst_points
    return moved
