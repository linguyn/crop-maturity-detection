"""Phase 4/5: turn %red into a class, and score how good that classification is.

Kept dependency-free (plain numpy) so the grid search in Phase 4 -- which
evaluates macro-F1 thousands of times -- stays fast, and so this module can
be sanity-checked without the dataset or pandas.
"""

from __future__ import annotations

import numpy as np

STAGE_NAMES = ("green", "half_ripened", "fully_ripened")
N_CLASSES = len(STAGE_NAMES)
STAGE_TO_ID = {name: i for i, name in enumerate(STAGE_NAMES)}


def classify_pct_red(pct_red: np.ndarray, c1: float, c2: float) -> np.ndarray:
    """green if %red < c1, half ripened if c1 <= %red < c2, fully ripened if %red >= c2."""
    pct_red = np.asarray(pct_red)
    stage = np.zeros(pct_red.shape, dtype=np.int64)
    stage[pct_red >= c1] = 1
    stage[pct_red >= c2] = 2
    return stage


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Confusion matrix cm[i, j] = count of true class i predicted as class j."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    idx = y_true * n_classes + y_pred
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> float:
    return float(f1_per_class(confusion_counts(y_true, y_pred, n_classes)).mean())


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def always_green_baseline(y_true: np.ndarray) -> dict:
    """The "predict green every time" baseline every results table should include."""
    y_pred = np.zeros_like(np.asarray(y_true))
    return evaluate(y_true, y_pred)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """One results-table row's worth of metrics for a given (y_true, y_pred)."""
    cm = confusion_counts(y_true, y_pred)
    f1 = f1_per_class(cm)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(f1.mean()),
        "f1_green": float(f1[0]),
        "f1_half": float(f1[1]),
        "f1_full": float(f1[2]),
        "confusion_matrix": cm,
    }


def search_cutoffs(pct_red: np.ndarray, y_true: np.ndarray, cutoff_grid: np.ndarray) -> tuple[float, float, float]:
    """Best (c1, c2, macro_f1) for one fixed %red array, scanning cutoff_grid x cutoff_grid (c1 < c2)."""
    cutoff_grid = np.asarray(cutoff_grid)
    best_c1, best_c2, best_f1 = float(cutoff_grid[0]), float(cutoff_grid[-1]), -1.0
    for i, c1 in enumerate(cutoff_grid):
        for c2 in cutoff_grid[i + 1:]:
            y_pred = classify_pct_red(pct_red, c1, c2)
            f1 = macro_f1(y_true, y_pred)
            if f1 > best_f1:
                best_c1, best_c2, best_f1 = float(c1), float(c2), f1
    return best_c1, best_c2, best_f1
