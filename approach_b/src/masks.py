"""Phase 2: isolate each tomato's pixels from its polygon annotation.

Pipeline for one instance: polygon mask -> erode -> drop glare/shadow pixels
-> count the survivors. A bounding-box variant (no polygon, no erosion) is
also provided for the mask-vs-box comparison in Phase 5.

Chosen defaults (tuned by eye on a handful of training crops, not on test
data) and why:
  - EROSION_KERNEL_SIZE = 5: a 5x5 kernel pulls the mask in by ~2px, enough to
    drop the blurry polygon edge (background/leaf bleed) without eating a
    meaningful chunk of small tomatoes.
  - GLARE_V_MIN = 240, GLARE_S_MAX = 40: specular highlights are both very
    bright and nearly colorless; requiring both avoids flagging saturated red
    highlights as glare.
  - SHADOW_V_MAX = 25: near-black pixels carry essentially no hue signal in
    HSV (hue becomes noise as V -> 0).
  - MIN_COUNTED_PIXELS = 150: below this, the mask is mostly noise/edge pixels
    and the %red estimate is unreliable; such tomatoes are flagged rather
    than silently scored.
These are placeholders to be revisited once real crops are inspected; Phase 2
records how many instances each setting flags so the choice is auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

EROSION_KERNEL_SIZE = 5
GLARE_V_MIN = 240
GLARE_S_MAX = 40
SHADOW_V_MAX = 25
MIN_COUNTED_PIXELS = 150


def load_image_bgr(path: str | Path, expected_width: int | None = None, expected_height: int | None = None) -> np.ndarray:
    """Load an image as a BGR array with EXIF orientation applied.

    Plain cv2.imread() ignores EXIF orientation and returns the raw sensor
    pixel layout. LaboroTomato's polygons are authored against the
    EXIF-corrected (displayed) size, so loading with cv2.imread alone
    produces a pixel array whose shape disagrees with the mask for any
    rotated phone photo (see Phase 1's check_rotation). Always go through
    PIL + exif_transpose instead so the array always matches the COCO
    width/height used to build the mask.
    """
    with Image.open(path) as im:
        corrected = ImageOps.exif_transpose(im)
        rgb = np.array(corrected.convert("RGB"))
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    if expected_width is not None and expected_height is not None:
        h, w = bgr.shape[:2]
        if (w, h) != (expected_width, expected_height):
            raise ValueError(
                f"{path}: loaded size {(w, h)} does not match expected COCO size "
                f"{(expected_width, expected_height)} even after EXIF correction."
            )
    return bgr


def polygon_to_mask(segmentation: list[list[float]], height: int, width: int) -> np.ndarray:
    """Rasterize a COCO polygon segmentation (list of [x1,y1,x2,y2,...]) to a uint8 0/255 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    polys = []
    for poly in segmentation:
        pts = np.array(poly, dtype=np.float64).reshape(-1, 2)
        polys.append(np.round(pts).astype(np.int32))
    cv2.fillPoly(mask, polys, 255)
    return mask


def bbox_to_mask(bbox: tuple[float, float, float, float], height: int, width: int) -> np.ndarray:
    """Rectangle mask from a COCO bbox (x, y, w, h), for the box-only comparison."""
    x, y, w, h = bbox
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1, y1 = min(width, int(round(x + w))), min(height, int(round(y + h)))
    mask[y0:y1, x0:x1] = 255
    return mask


def erode_mask(mask: np.ndarray, kernel_size: int = EROSION_KERNEL_SIZE) -> np.ndarray:
    """Shrink a mask at the edges so border leaf/background pixels drop out."""
    if kernel_size <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.erode(mask, kernel)


def glare_shadow_mask(
    image_bgr: np.ndarray,
    region_mask: np.ndarray,
    glare_v_min: int = GLARE_V_MIN,
    glare_s_max: int = GLARE_S_MAX,
    shadow_v_max: int = SHADOW_V_MAX,
) -> np.ndarray:
    """Within region_mask, flag glare and shadow pixels (255 = unreliable)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    glare = (v >= glare_v_min) & (s <= glare_s_max)
    shadow = v <= shadow_v_max
    unreliable = (glare | shadow) & (region_mask > 0)
    return (unreliable.astype(np.uint8)) * 255


@dataclass
class CleanedMask:
    counted_mask: np.ndarray  # 255 where pixels are trusted and counted
    ignored_mask: np.ndarray  # 255 where pixels were dropped (edge/glare/shadow)
    n_counted: int
    too_small: bool


def clean_mask(
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    erosion_kernel_size: int = EROSION_KERNEL_SIZE,
    glare_v_min: int = GLARE_V_MIN,
    glare_s_max: int = GLARE_S_MAX,
    shadow_v_max: int = SHADOW_V_MAX,
    min_counted_pixels: int = MIN_COUNTED_PIXELS,
) -> CleanedMask:
    """Full Phase 2 pipeline: erode, then drop glare/shadow pixels."""
    eroded = erode_mask(raw_mask, erosion_kernel_size)
    unreliable = glare_shadow_mask(image_bgr, eroded, glare_v_min, glare_s_max, shadow_v_max)
    counted = np.where((eroded > 0) & (unreliable == 0), 255, 0).astype(np.uint8)
    ignored = np.where((raw_mask > 0) & (counted == 0), 255, 0).astype(np.uint8)
    n_counted = int(np.count_nonzero(counted))
    return CleanedMask(
        counted_mask=counted,
        ignored_mask=ignored,
        n_counted=n_counted,
        too_small=n_counted < min_counted_pixels,
    )
