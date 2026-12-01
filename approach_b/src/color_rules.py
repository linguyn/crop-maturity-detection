"""Phase 3: three competing rules for "is this pixel red/pink", plus the
shared %red coverage formula.

All thresholds are function parameters, not constants baked into the logic:
Phase 4 grid-searches over them on the training set only, so nothing here
should be tuned by hand ahead of that.

OpenCV conventions used below:
  - HSV: H in [0, 179], S and V in [0, 255]. Red sits at both ends of the hue
    wheel (H near 0 and H near 179), so the HSV rule must wrap around.
  - Lab: L in [0, 255], a* and b* in [0, 255] with 128 as the neutral midpoint
    (OpenCV's Lab is offset/scaled from the textbook -128..127 range). Higher
    a* = more red/magenta, lower a* = more green.
  - RGB rule is the naive baseline: just compare the red and green channels.
"""

from __future__ import annotations

import cv2
import numpy as np


def hsv_redness_components(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hue, sat, val) arrays, the raw inputs to the HSV rule.

    Split out from `is_red_hsv` so Phase 4's threshold search can convert an
    image to HSV once per instance and then sweep `sat_min` cheaply, instead
    of re-running cv2.cvtColor for every candidate threshold.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def lab_a_star(image_bgr: np.ndarray) -> np.ndarray:
    """Return the Lab a* (green<->red) channel, the raw input to the Lab rule."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    return lab[..., 1]


def rgb_red_green_diff(image_bgr: np.ndarray) -> np.ndarray:
    """Return (red - green) per pixel, the raw input to the RGB rule."""
    b, g, r = image_bgr[..., 0].astype(np.int16), image_bgr[..., 1].astype(np.int16), image_bgr[..., 2].astype(np.int16)
    return r - g


def is_red_hsv(
    image_bgr: np.ndarray,
    hue_max_red: int = 10,
    hue_min_red: int = 170,
    sat_min: int = 60,
    val_min: int = 60,
) -> np.ndarray:
    """Red/pink mask via hue, wrapping around both ends of the hue circle.

    A pixel counts as red/pink if hue <= hue_max_red OR hue >= hue_min_red,
    and it is saturated/bright enough that its hue is trustworthy.
    """
    h, s, v = hsv_redness_components(image_bgr)
    hue_is_red = (h <= hue_max_red) | (h >= hue_min_red)
    trustworthy = (s >= sat_min) & (v >= val_min)
    return (hue_is_red & trustworthy).astype(np.uint8) * 255


def is_red_lab(image_bgr: np.ndarray, a_thresh: int = 150) -> np.ndarray:
    """Red/pink mask via the Lab a* (green<->red) channel."""
    a = lab_a_star(image_bgr)
    return (a >= a_thresh).astype(np.uint8) * 255


def is_red_rgb(image_bgr: np.ndarray, rg_diff_thresh: int = 20) -> np.ndarray:
    """Naive RGB baseline: red channel clearly larger than green."""
    return (rgb_red_green_diff(image_bgr) >= rg_diff_thresh).astype(np.uint8) * 255


COLOR_RULES = {
    "hsv": is_red_hsv,
    "lab": is_red_lab,
    "rgb": is_red_rgb,
}


def percent_red(red_mask: np.ndarray, counted_mask: np.ndarray) -> float:
    """% red = red/pink pixels / counted pixels * 100, restricted to counted_mask.

    Returns NaN if counted_mask has no pixels (caller should have already
    flagged the instance as too small via masks.CleanedMask.too_small).
    """
    counted = counted_mask > 0
    n_counted = int(np.count_nonzero(counted))
    if n_counted == 0:
        return float("nan")
    n_red = int(np.count_nonzero((red_mask > 0) & counted))
    return 100.0 * n_red / n_counted


def pixel_values_for_distribution(image_bgr: np.ndarray, counted_mask: np.ndarray) -> dict:
    """Return the raw HSV-hue and Lab-a* values for counted pixels of one instance.

    Used to build the training-set pixel distribution figure (Phase 3).
    """
    counted = counted_mask > 0
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    return {
        "hue": hsv[..., 0][counted],
        "a_star": lab[..., 1][counted],
    }
