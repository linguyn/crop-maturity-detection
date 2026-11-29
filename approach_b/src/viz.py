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


def plot_coverage_histograms(
    pct_red_by_class: dict[str, np.ndarray],
    c1: float,
    c2: float,
    save_path: str | Path,
    title: str | None = None,
) -> None:
    """Phase 4: one %red histogram per true class, with the two tuned cutoffs drawn as lines."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"green": "tab:green", "half_ripened": "tab:orange", "fully_ripened": "tab:red"}

    for stage_name, values in pct_red_by_class.items():
        ax.hist(
            values, bins=40, range=(0, 100), alpha=0.5, density=True,
            label=stage_name, color=colors.get(stage_name),
        )

    ax.axvline(c1, color="black", linestyle="--", linewidth=1.5, label=f"c1 = {c1:.0f}")
    ax.axvline(c2, color="black", linestyle=":", linewidth=1.5, label=f"c2 = {c2:.0f}")
    ax.set_xlabel("% red")
    ax.set_ylabel("density")
    ax.set_title(title or "Coverage (% red) by true class")
    ax.legend()

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    confusion_by_color_space: dict[str, np.ndarray],
    class_names: list[str],
    save_path: str | Path,
) -> None:
    """Phase 5: one confusion-matrix heatmap per color space, side by side."""
    n = len(confusion_by_color_space)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (color_space, cm) in zip(axes, confusion_by_color_space.items()):
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(color_space)
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_lighting_robustness(results_df, save_path: str | Path) -> None:
    """Phase 6: grouped bar chart of macro-F1 per lighting condition per color space.

    `results_df` needs columns: condition, color_space, corrected (bool), macro_f1.
    Corrected and uncorrected bars for the same (condition, color_space) are
    drawn side by side.
    """
    conditions = list(results_df["condition"].unique())
    color_spaces = list(results_df["color_space"].unique())
    n_groups = len(conditions)
    n_bars = len(color_spaces) * 2  # corrected / uncorrected per color space
    width = 0.8 / n_bars

    fig, ax = plt.subplots(figsize=(1.8 * n_groups + 2, 5))
    x = np.arange(n_groups)
    hatches = {False: "", True: "//"}

    bar_i = 0
    for color_space in color_spaces:
        for corrected in (False, True):
            subset = results_df[(results_df["color_space"] == color_space) & (results_df["corrected"] == corrected)]
            heights = [
                subset[subset["condition"] == c]["macro_f1"].values[0] if c in subset["condition"].values else 0
                for c in conditions
            ]
            offset = (bar_i - n_bars / 2 + 0.5) * width
            label = f"{color_space} ({'corrected' if corrected else 'raw'})"
            ax.bar(x + offset, heights, width=width, label=label, hatch=hatches[corrected])
            bar_i += 1

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("macro-F1")
    ax.set_title("Lighting robustness: macro-F1 per condition, with/without gray-world correction")
    ax.legend(fontsize=8, ncol=2)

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
