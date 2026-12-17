"""Pixel, COCO and normalized YOLO / NDJSON coordinate conventions."""

from math import isfinite
from typing import NamedTuple


class PixelBox(NamedTuple):
    """Pixel-coordinate bounding box (top-left, bottom-right)."""

    x_tl: float
    y_tl: float
    x_br: float
    y_br: float


class YoloBox(NamedTuple):
    """YOLO normalized bounding box (center x, center y, width, height)."""

    xc: float
    yc: float
    w: float
    h: float


class CocoBox(NamedTuple):
    """COCO bounding box (top-left x, top-left y, width, height) in pixels."""

    x: float
    y: float
    w: float
    h: float


def pixel_to_yolo(box: PixelBox, img_w: int, img_h: int) -> YoloBox:
    """Convert pixel bbox (top-left, bottom-right) to YOLO normalized (xc, yc, w, h)."""
    xc = ((box.x_tl + box.x_br) / 2.0) / img_w
    yc = ((box.y_tl + box.y_br) / 2.0) / img_h
    w = (box.x_br - box.x_tl) / img_w
    h = (box.y_br - box.y_tl) / img_h
    return YoloBox(xc, yc, w, h)


def yolo_to_pixel(box: YoloBox, img_w: int, img_h: int) -> PixelBox:
    """Convert YOLO normalized (xc, yc, w, h) to pixel bbox (x_tl, y_tl, x_br, y_br)."""
    x_tl = (box.xc - box.w / 2) * img_w
    y_tl = (box.yc - box.h / 2) * img_h
    x_br = (box.xc + box.w / 2) * img_w
    y_br = (box.yc + box.h / 2) * img_h
    return PixelBox(x_tl, y_tl, x_br, y_br)


def pixel_to_coco(box: PixelBox) -> CocoBox:
    """Convert pixel bbox (top-left, bottom-right) to COCO (x, y, w, h)."""
    return CocoBox(box.x_tl, box.y_tl, box.x_br - box.x_tl, box.y_br - box.y_tl)


def clip_to_image(box: PixelBox, img_w: int, img_h: int) -> PixelBox:
    """Clamp every corner of *box* into ``[0, img_w] x [0, img_h]``."""
    return PixelBox(
        min(max(box.x_tl, 0.0), img_w),
        min(max(box.y_tl, 0.0), img_h),
        min(max(box.x_br, 0.0), img_w),
        min(max(box.y_br, 0.0), img_h),
    )


def fit_to_image(box: PixelBox, img_w: int, img_h: int) -> PixelBox | None:
    """Clip *box* to the image, or return ``None`` when it is then under 1 px wide or high.

    A side is measured rounded to two decimals, the precision of CSV
    coordinates, so a 1 px box at fractional coordinates is not lost to
    floating-point error.
    """
    clipped = clip_to_image(box, img_w, img_h)
    if round(clipped.x_br - clipped.x_tl, 2) < 1 or round(clipped.y_br - clipped.y_tl, 2) < 1:
        return None
    return clipped


def normalized_box(box: YoloBox, *, tolerance: float = 0.0) -> bool:
    """Check normalized extents. Native YOLO allows small rounding overshoots."""
    return box.w > 0 and box.h > 0 and all(-tolerance <= value <= 1 + tolerance for value in box)


def detection_fields(fields: list[float]) -> bool:
    """cveta2 accepts five detection fields and optional confidence or extra values."""
    return (
        len(fields) >= 5
        and fields[0] >= 0
        and fields[0].is_integer()
        and normalized_box(YoloBox(*fields[1:5]))
        and (len(fields) < 6 or 0 <= fields[5] <= 1)
        and all(isfinite(value) for value in fields[6:])
    )
