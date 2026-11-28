"""Shared figure helpers for Phases 2 and 3 report figures."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def plot_tomato_cutouts(samples: list[dict], save_path: str | Path, red_masks: list | None = None) -> None:
    """Visual-check figure: original crop | counted pixels | ignored pixels (| red pixels).

    Each entry in `samples` needs: crop_bgr, counted_mask, ignored_mask, title.
    Pass `red_masks` (same length/order as samples) to add the Phase 4 third
    column showing which counted pixels were classified red/pink.
    """
    n = len(samples)
    n_cols = 4 if red_masks is not None else 3
    fig, axes = plt.subplots(n, n_cols, figsize=(3 * n_cols, 3 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    col_titles = ["crop", "counted pixels", "ignored pixels"] + (["red/pink pixels"] if red_masks is not None else [])

    for row, sample in enumerate(samples):
        crop_rgb = _bgr_to_rgb(sample["crop_bgr"])
        axes[row, 0].imshow(crop_rgb)
        axes[row, 0].set_ylabel(sample["title"], fontsize=9)

        counted_overlay = crop_rgb.copy()
        counted_overlay[sample["counted_mask"] == 0] = 0
        axes[row, 1].imshow(counted_overlay)

        ignored_overlay = crop_rgb.copy()
        ignored_overlay[sample["ignored_mask"] == 0] = 0
        axes[row, 2].imshow(ignored_overlay)

        if red_masks is not None:
            red_overlay = crop_rgb.copy()
            red_overlay[red_masks[row] == 0] = 0
            axes[row, 3].imshow(red_overlay)

        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_pixel_distributions(values_by_class: dict[str, dict[str, np.ndarray]], save_path: str | Path) -> None:
    """Hue and a* histograms, one line per true class, for Phase 3.

    `values_by_class` maps stage_name -> {"hue": array, "a_star": array}, as
    produced by concatenating color_rules.pixel_values_for_distribution
    across many training instances of that class.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"green": "tab:green", "half_ripened": "tab:orange", "fully_ripened": "tab:red"}

    for stage_name, values in values_by_class.items():
        color = colors.get(stage_name, None)
        axes[0].hist(values["hue"], bins=60, range=(0, 180), histtype="step", density=True, label=stage_name, color=color)
        axes[1].hist(values["a_star"], bins=60, range=(0, 255), histtype="step", density=True, label=stage_name, color=color)

    axes[0].set_title("HSV hue (OpenCV 0-179 scale)")
    axes[0].set_xlabel("hue")
    axes[0].legend()

    axes[1].set_title("Lab a* (green <-> red)")
    axes[1].set_xlabel("a*")
    axes[1].legend()

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
