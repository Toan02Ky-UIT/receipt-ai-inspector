"""Prepare CORD-v2 dataset into Ultralytics YOLO format and generate EDA summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from datasets import DatasetDict, load_dataset
from PIL import Image, ImageOps
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HF_DATASET_ID = "naver-clova-ix/cord-v2"

DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cord_v2"
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / ".hf_cache"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "cord_yolo"
DEFAULT_DATASET_YAML = PROJECT_ROOT / "configs" / "dataset.yaml"
DEFAULT_EDA_SUMMARY = PROJECT_ROOT / "data" / "processed" / "eda_summary.json"

SPLIT_MAPPING: dict[str, str] = {
    "train": "train",
    "validation": "val",
    "test": "test",
}

CLASS_NAMES: dict[int, str] = {
    0: "item_name",
    1: "item_qty",
    2: "item_price",
    3: "subtotal_tax",
    4: "total_price",
}

CATEGORY_TO_CLASS_ID: dict[str, int] = {
    "menu.nm": 0,
    "menu.cnt": 1,
    "menu.price": 2,
    "sub_total.subtotal_price": 3,
    "sub_total.tax_price": 3,
    "sub_total.service_price": 3,
    "sub_total.discount_price": 3,
    "total.total_price": 4,
}


def _clamp01(value: float) -> float:
    """Clamp a floating-point coordinate to [0.0, 1.0]."""
    return min(max(float(value), 0.0), 1.0)


def merge_quads_to_yolo_bbox(
    quads: Sequence[dict[str, Any]],
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float] | None:
    """Merge word quadrilateral dicts into one normalized, clamped YOLO bbox.

    Args:
        quads: Sequence of CORD quad dictionaries containing x1..x4 and y1..y4.
        img_width: Image width in pixels (must be > 0).
        img_height: Image height in pixels (must be > 0).

    Returns:
        Tuple ``(x_center, y_center, width, height)`` normalized and clamped to
        ``[0.0, 1.0]``, or ``None`` if no valid positive-area box remains.
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({img_width}, {img_height})."
        )
    if not quads:
        return None

    xs: list[float] = []
    ys: list[float] = []
    for quad in quads:
        if not isinstance(quad, dict):
            continue
        for x_key in ("x1", "x2", "x3", "x4"):
            if x_key in quad and quad[x_key] is not None:
                xs.append(float(quad[x_key]))
        for y_key in ("y1", "y2", "y3", "y4"):
            if y_key in quad and quad[y_key] is not None:
                ys.append(float(quad[y_key]))

    if not xs or not ys:
        return None

    x_min = _clamp01(min(xs) / float(img_width))
    y_min = _clamp01(min(ys) / float(img_height))
    x_max = _clamp01(max(xs) / float(img_width))
    y_max = _clamp01(max(ys) / float(img_height))

    width = _clamp01(x_max - x_min)
    height = _clamp01(y_max - y_min)
    if width <= 0.0 or height <= 0.0:
        return None

    x_center = _clamp01((x_min + x_max) / 2.0)
    y_center = _clamp01((y_min + y_max) / 2.0)
    return (x_center, y_center, width, height)


def valid_line_to_yolo_bbox(
    valid_line: dict[str, Any],
    img_width: int,
    img_height: int,
) -> tuple[int, float, float, float, float] | None:
    """Convert one CORD-v2 ``valid_line`` entry into a 5-class YOLO annotation tuple.

    Returns:
        ``(class_id, x_center, y_center, width, height)`` or ``None`` if the category
        is ignored or the merged bounding box has non-positive width/height.
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({img_width}, {img_height})."
        )
    if not isinstance(valid_line, dict):
        return None

    category = valid_line.get("category")
    if category not in CATEGORY_TO_CLASS_ID:
        return None

    words = valid_line.get("words") or []
    quads = [
        word["quad"]
        for word in words
        if isinstance(word, dict) and isinstance(word.get("quad"), dict)
    ]
    merged = merge_quads_to_yolo_bbox(quads, img_width=img_width, img_height=img_height)
    if merged is None:
        return None

    class_id = CATEGORY_TO_CLASS_ID[category]
    x_center, y_center, width, height = merged
    return (class_id, x_center, y_center, width, height)


def extract_yolo_annotations(
    ground_truth: str | dict[str, Any],
    img_width: int,
    img_height: int,
) -> list[tuple[int, float, float, float, float]]:
    """Parse CORD-v2 ground_truth JSON and return all valid YOLO bounding boxes."""
    gt_data = (
        json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    )
    valid_lines = gt_data.get("valid_line") or []

    annotations: list[tuple[int, float, float, float, float]] = []
    for line in valid_lines:
        yolo_box = valid_line_to_yolo_bbox(line, img_width=img_width, img_height=img_height)
        if yolo_box is not None:
            annotations.append(yolo_box)
    return annotations


def load_cord_dataset(
    dataset_id: str = HF_DATASET_ID,
    local_raw_dir: Path | None = DEFAULT_RAW_DIR,
    cache_dir: Path | None = DEFAULT_HF_CACHE_DIR,
) -> DatasetDict:
    """Load CORD-v2 splits (train, validation, test) via HuggingFace datasets."""
    cache_path = str(cache_dir) if cache_dir is not None else None
    if local_raw_dir is not None and (local_raw_dir / "data").is_dir():
        parquet_files = list((local_raw_dir / "data").glob("*.parquet"))
        if parquet_files:
            return load_dataset(str(local_raw_dir), cache_dir=cache_path)

    return load_dataset(dataset_id, cache_dir=cache_path)


def _align_image_with_meta(image: Image.Image, gt_data: dict[str, Any]) -> Image.Image:
    """Align PIL image orientation with CORD meta.image_size if EXIF rotated, and ensure RGB."""
    meta_size = gt_data.get("meta", {}).get("image_size", {})
    meta_w = meta_size.get("width")
    meta_h = meta_size.get("height")

    if meta_w and meta_h and image.size != (meta_w, meta_h):
        transposed = ImageOps.exif_transpose(image)
        if transposed.size == (meta_w, meta_h):
            image = transposed

    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def write_dataset_yaml(
    yaml_path: Path = DEFAULT_DATASET_YAML,
    dataset_root: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    """Generate Ultralytics YOLO dataset configuration file."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_path = dataset_root.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = dataset_root.resolve().as_posix()

    payload = {
        "path": rel_path,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {int(k): v for k, v in CLASS_NAMES.items()},
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def prepare_cord_yolo(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_yaml_path: Path = DEFAULT_DATASET_YAML,
    eda_summary_path: Path = DEFAULT_EDA_SUMMARY,
    local_raw_dir: Path | None = DEFAULT_RAW_DIR,
    cache_dir: Path | None = DEFAULT_HF_CACHE_DIR,
) -> dict[str, Any]:
    """Convert CORD-v2 splits into YOLO dataset structure, dataset.yaml, and eda_summary.json."""
    dataset = load_cord_dataset(local_raw_dir=local_raw_dir, cache_dir=cache_dir)

    overall_class_counts: dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
    splits_summary: dict[str, Any] = {}
    total_images = 0
    total_unlabeled_images = 0
    total_bboxes = 0

    for hf_split, yolo_split in SPLIT_MAPPING.items():
        if hf_split not in dataset:
            raise KeyError(f"Expected split '{hf_split}' not found in loaded dataset.")

        img_dir = output_dir / "images" / yolo_split
        lbl_dir = output_dir / "labels" / yolo_split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        split_class_counts: dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
        split_images = 0
        split_unlabeled = 0
        split_bboxes = 0

        for idx, sample in enumerate(dataset[hf_split]):
            gt_data = (
                json.loads(sample["ground_truth"])
                if isinstance(sample["ground_truth"], str)
                else sample["ground_truth"]
            )
            pil_img = _align_image_with_meta(sample["image"], gt_data)
            img_w, img_h = pil_img.size

            boxes = extract_yolo_annotations(gt_data, img_width=img_w, img_height=img_h)

            stem = f"{yolo_split}_{idx:05d}"
            img_path = img_dir / f"{stem}.jpg"
            lbl_path = lbl_dir / f"{stem}.txt"

            pil_img.save(img_path, format="JPEG", quality=95)

            label_lines = [
                f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                for cls_id, xc, yc, bw, bh in boxes
            ]
            lbl_path.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )

            split_images += 1
            if not boxes:
                split_unlabeled += 1
            else:
                split_bboxes += len(boxes)
                for cls_id, *_ in boxes:
                    cls_name = CLASS_NAMES[cls_id]
                    split_class_counts[cls_name] += 1
                    overall_class_counts[cls_name] += 1

        splits_summary[yolo_split] = {
            "total_images": split_images,
            "unlabeled_images": split_unlabeled,
            "total_bboxes": split_bboxes,
            "class_counts": split_class_counts,
        }
        total_images += split_images
        total_unlabeled_images += split_unlabeled
        total_bboxes += split_bboxes

    write_dataset_yaml(yaml_path=dataset_yaml_path, dataset_root=output_dir)

    eda_summary: dict[str, Any] = {
        "total_images": total_images,
        "unlabeled_images": total_unlabeled_images,
        "total_bboxes": total_bboxes,
        "class_counts": overall_class_counts,
        "splits": splits_summary,
    }
    eda_summary_path.parent.mkdir(parents=True, exist_ok=True)
    with eda_summary_path.open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    return eda_summary


def main() -> None:
    """CLI entrypoint for preparing CORD-v2 YOLO dataset."""
    parser = argparse.ArgumentParser(
        description="Convert CORD-v2 dataset to Ultralytics YOLO format."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for YOLO images and labels.",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=Path,
        default=DEFAULT_DATASET_YAML,
        help="Output path for Ultralytics dataset.yaml.",
    )
    parser.add_argument(
        "--eda-summary",
        type=Path,
        default=DEFAULT_EDA_SUMMARY,
        help="Output path for EDA summary JSON.",
    )
    parser.add_argument(
        "--from-hub",
        action="store_true",
        help="Force loading directly from HuggingFace Hub instead of local data/raw/cord_v2.",
    )
    args = parser.parse_args()

    raw_dir = None if args.from_hub else DEFAULT_RAW_DIR
    summary = prepare_cord_yolo(
        output_dir=args.output_dir,
        dataset_yaml_path=args.dataset_yaml,
        eda_summary_path=args.eda_summary,
        local_raw_dir=raw_dir,
    )
    print(
        f"Prepared CORD-v2 YOLO dataset: {summary['total_images']} images, "
        f"{summary['total_bboxes']} bboxes, "
        f"{summary['unlabeled_images']} unlabeled images."
    )


if __name__ == "__main__":
    main()
