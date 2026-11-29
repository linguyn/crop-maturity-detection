"""Phase 6: synthetic lighting conditions + a simple correction.

Four conditions simulate common lighting changes a camera could see at
deployment; gray-world white balance is the one correction we test, applied
to both train (before re-tuning thresholds) and test (before re-measuring).
"""

from __future__ import annotations

import cv2
import numpy as np

LIGHTING_CONDITIONS = ("darker", "brighter", "warmer", "cooler")


def _clip_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def make_darker(image_bgr: np.ndarray, factor: float = 0.6) -> np.ndarray:
    """Scale brightness down in HSV's V channel."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 2] *= factor
    return cv2.cvtColor(_clip_u8(hsv), cv2.COLOR_HSV2BGR)


def make_brighter(image_bgr: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """Scale brightness up in HSV's V channel."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 2] *= factor
    return cv2.cvtColor(_clip_u8(hsv), cv2.COLOR_HSV2BGR)


def make_warmer(image_bgr: np.ndarray, r_gain: float = 1.25, b_gain: float = 0.8) -> np.ndarray:
    """Shift toward yellow/orange: boost red, cut blue."""
    out = image_bgr.astype(np.float32)
    out[..., 2] *= r_gain  # R
    out[..., 0] *= b_gain  # B
    return _clip_u8(out)


def make_cooler(image_bgr: np.ndarray, r_gain: float = 0.8, b_gain: float = 1.25) -> np.ndarray:
    """Shift toward blue: cut red, boost blue."""
    out = image_bgr.astype(np.float32)
    out[..., 2] *= r_gain  # R
    out[..., 0] *= b_gain  # B
    return _clip_u8(out)


LIGHTING_FNS = {
    "darker": make_darker,
    "brighter": make_brighter,
    "warmer": make_warmer,
    "cooler": make_cooler,
}


def gray_world_white_balance(image_bgr: np.ndarray) -> np.ndarray:
    """Rescale each channel so its mean matches the overall gray mean.

    Assumes the average scene color should be neutral gray; cheap and
    commonly used as a baseline correction for color-cast lighting.
    """
    img = image_bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)  # B, G, R
    gray_mean = means.mean()
    gains = np.where(means > 0, gray_mean / means, 1.0)
    out = img * gains[np.newaxis, np.newaxis, :]
    return _clip_u8(out)
