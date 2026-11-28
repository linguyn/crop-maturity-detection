"""Phase 1: load LaboroTomato COCO annotations and merge the 6 dataset
categories into the 3 ripeness stages used by Approach B.

LaboroTomato categories follow the pattern ``<size>_<stage>``, e.g.
``b_green``, ``l_half_ripened``. ``size`` is the tomato size tag used by the
dataset ('b' = normal, 'l' = cherry); ``stage`` is one of green /
half_ripened / fully_ripened. We keep size as a separate field rather than
folding it into the label, per the project plan.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

STAGE_TO_ID = {"green": 0, "half_ripened": 1, "fully_ripened": 2}
ID_TO_STAGE = {v: k for k, v in STAGE_TO_ID.items()}

# Dataset's own size prefixes -> human-readable label.
SIZE_LABELS = {"b": "normal", "l": "cherry"}

_CATEGORY_RE = re.compile(r"^(?P<size>[a-zA-Z]+)_(?P<stage>green|half_ripened|fully_ripened)$")


@dataclass
class CocoSplit:
    """A loaded COCO annotation split plus the image directory it refers to."""

    json_path: Path
    images_dir: Path
    raw: dict


def find_annotation_file(split_dir: Path) -> Path:
    """Locate the COCO-style *.json annotation file for a split directory.

    LaboroTomato's release layout keeps images and annotations separate:
    ``laboro_tomato/{train,test}/`` hold only images, while
    ``laboro_tomato/annotations/{train,test}.json`` hold the COCO labels. We
    also fall back to a *.json sitting directly inside split_dir, in case a
    different mirror/release bundles them together.
    """
    split_dir = Path(split_dir)
    sibling_annotations = split_dir.parent / "annotations" / f"{split_dir.name}.json"
    if sibling_annotations.is_file():
        return sibling_annotations

    candidates = sorted(split_dir.glob("*.json"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(
            f"Expected exactly one .json annotation file in {split_dir}, found: {candidates}"
        )
    raise FileNotFoundError(
        f"No annotation file found. Checked {sibling_annotations} and for a *.json inside {split_dir}."
    )


def load_split(split_dir: Path) -> CocoSplit:
    """Load one split (train/ or test/) of the LaboroTomato dataset."""
    split_dir = Path(split_dir)
    json_path = find_annotation_file(split_dir)
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return CocoSplit(json_path=json_path, images_dir=split_dir, raw=raw)


def _parse_category(name: str) -> tuple[int, str, str]:
    """Map a raw category name to (stage_id, stage_name, size_label)."""
    m = _CATEGORY_RE.match(name)
    if not m:
        raise ValueError(
            f"Unrecognized category name '{name}'. Expected '<size>_<stage>' where "
            f"stage is one of {sorted(STAGE_TO_ID)}."
        )
    size_tag = m.group("size")
    stage = m.group("stage")
    size_label = SIZE_LABELS.get(size_tag, size_tag)
    return STAGE_TO_ID[stage], stage, size_label


def build_annotation_table(split: CocoSplit) -> pd.DataFrame:
    """Flatten a COCO split into one row per tomato instance.

    Columns: image_id, file_name, width, height, ann_id, category_id,
    category_name, stage_id, stage_name, size, bbox, segmentation, area.
    """
    images_by_id = {img["id"]: img for img in split.raw["images"]}
    categories_by_id = {}
    for cat in split.raw["categories"]:
        stage_id, stage_name, size = _parse_category(cat["name"])
        categories_by_id[cat["id"]] = (cat["name"], stage_id, stage_name, size)

    rows = []
    for ann in split.raw["annotations"]:
        img = images_by_id[ann["image_id"]]
        category_name, stage_id, stage_name, size = categories_by_id[ann["category_id"]]
        rows.append(
            {
                "image_id": ann["image_id"],
                "file_name": img["file_name"],
                "width": img["width"],
                "height": img["height"],
                "ann_id": ann["id"],
                "category_id": ann["category_id"],
                "category_name": category_name,
                "stage_id": stage_id,
                "stage_name": stage_name,
                "size": size,
                "bbox": tuple(ann["bbox"]),
                "segmentation": ann["segmentation"],
                "area": ann.get("area"),
            }
        )
    return pd.DataFrame(rows)


def class_count_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-stage instance counts and share of total, ordered green/half/full."""
    counts = df["stage_id"].value_counts().reindex(sorted(STAGE_TO_ID.values()), fill_value=0)
    out = pd.DataFrame(
        {
            "stage_id": counts.index,
            "stage_name": [ID_TO_STAGE[i] for i in counts.index],
            "count": counts.values,
        }
    )
    out["share"] = out["count"] / out["count"].sum()
    return out


def size_count_table(df: pd.DataFrame) -> pd.Series:
    """Normal vs. cherry tomato counts."""
    return df["size"].value_counts()


def check_images_exist(df: pd.DataFrame, images_dir: Path) -> list[str]:
    """Return the list of file_names referenced in annotations but missing on disk."""
    images_dir = Path(images_dir)
    missing = []
    for file_name in df["file_name"].unique():
        if not (images_dir / file_name).is_file():
            missing.append(file_name)
    return missing


def check_rotation(df: pd.DataFrame, images_dir: Path) -> pd.DataFrame:
    """Flag images whose on-disk (EXIF-aware) size disagrees with the COCO record.

    For each unique image we compare the COCO-recorded (width, height) against:
      * the raw PIL size (no EXIF applied)
      * the EXIF-corrected size (PIL.ImageOps.exif_transpose)
    If the raw size matches COCO but the EXIF-corrected size doesn't (or vice
    versa), the image's EXIF orientation flag disagrees with how the
    annotations were authored, so the polygons would land in the wrong place
    unless we handle that rotation explicitly when loading.
    """
    images_dir = Path(images_dir)
    rows = []
    for _, img_row in df.drop_duplicates("file_name").iterrows():
        file_name = img_row["file_name"]
        path = images_dir / file_name
        if not path.is_file():
            continue
        with Image.open(path) as im:
            raw_size = im.size  # (w, h), no EXIF applied
            corrected = ImageOps.exif_transpose(im)
            corrected_size = corrected.size if corrected is not None else raw_size

        coco_size = (img_row["width"], img_row["height"])
        raw_matches = raw_size == coco_size
        corrected_matches = corrected_size == coco_size
        if not raw_matches or not corrected_matches or raw_size != corrected_size:
            rows.append(
                {
                    "file_name": file_name,
                    "coco_size": coco_size,
                    "raw_pil_size": raw_size,
                    "exif_corrected_size": corrected_size,
                    "raw_matches_coco": raw_matches,
                    "exif_corrected_matches_coco": corrected_matches,
                }
            )
    return pd.DataFrame(rows)
