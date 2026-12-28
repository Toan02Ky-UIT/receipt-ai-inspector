"""Unit tests for CORD-v2 quad merging, class mapping, and YOLO bbox conversion."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_cord import (
    CATEGORY_TO_CLASS_ID,
    CLASS_NAMES,
    extract_yolo_annotations,
    merge_quads_to_yolo_bbox,
    valid_line_to_yolo_bbox,
)


def _make_quad(x_min: float, y_min: float, x_max: float, y_max: float) -> dict[str, float]:
    """Build a CORD-style axis-aligned quad dictionary."""
    return {
        "x1": x_min,
        "y1": y_min,
        "x2": x_max,
        "y2": y_min,
        "x3": x_max,
        "y3": y_max,
        "x4": x_min,
        "y4": y_max,
    }


def test_class_mapping_matches_spec() -> None:
    """Verify the 5 target classes and all mapped raw CORD categories match SPEC.md."""
    assert CLASS_NAMES == {
        0: "item_name",
        1: "item_qty",
        2: "item_price",
        3: "subtotal_tax",
        4: "total_price",
    }
    assert CATEGORY_TO_CLASS_ID == {
        "menu.nm": 0,
        "menu.cnt": 1,
        "menu.price": 2,
        "sub_total.subtotal_price": 3,
        "sub_total.tax_price": 3,
        "sub_total.service_price": 3,
        "sub_total.discount_price": 3,
        "total.total_price": 4,
    }


def test_valid_line_merges_multiple_word_quads() -> None:
    """Multiple words in one valid_line should merge into one normalized YOLO bbox."""
    valid_line = {
        "category": "menu.nm",
        "words": [
            {"quad": _make_quad(100, 200, 180, 240), "text": "ICED"},
            {"quad": _make_quad(195, 196, 300, 244), "text": "AMERICANO"},
        ],
    }
    result = valid_line_to_yolo_bbox(valid_line, img_width=400, img_height=800)

    assert result is not None
    cls_id, xc, yc, bw, bh = result
    assert cls_id == 0
    # Merged pixel box: x in [100, 300], y in [196, 244] on 400x800
    assert xc == pytest.approx(0.50)
    assert yc == pytest.approx(220.0 / 800.0)
    assert bw == pytest.approx(0.50)
    assert bh == pytest.approx(48.0 / 800.0)


def test_valid_line_negative_and_overflow_coordinates_are_clamped() -> None:
    """Negative and out-of-border quad coordinates must be clamped to [0.0, 1.0]."""
    valid_line = {
        "category": "total.total_price",
        "words": [
            {"quad": _make_quad(-40, -25, 120, 60), "text": "TOTAL"},
            {"quad": _make_quad(140, 10, 260, 530), "text": "205,000"},
        ],
    }
    # Image is 200x500 -> clamped box becomes x in [0, 200], y in [0, 500] -> full [0.0, 1.0]
    result = valid_line_to_yolo_bbox(valid_line, img_width=200, img_height=500)

    assert result is not None
    cls_id, xc, yc, bw, bh = result
    assert cls_id == 4
    assert 0.0 <= xc <= 1.0
    assert 0.0 <= yc <= 1.0
    assert 0.0 < bw <= 1.0
    assert 0.0 < bh <= 1.0
    assert xc == pytest.approx(0.5)
    assert yc == pytest.approx(0.5)
    assert bw == pytest.approx(1.0)
    assert bh == pytest.approx(1.0)


def test_partial_overflow_clamps_geometrically_within_bounds() -> None:
    """Partially overflowing box clamps to visible region without exceeding [0.0, 1.0]."""
    valid_line = {
        "category": "menu.price",
        "words": [{"quad": _make_quad(-20, 100, 40, 200), "text": "45,000"}],
    }
    # Visible region on 100x400 image: x in [0, 40] -> [0.0, 0.4], y in [100, 200] -> [0.25, 0.5]
    result = valid_line_to_yolo_bbox(valid_line, img_width=100, img_height=400)

    assert result is not None
    cls_id, xc, yc, bw, bh = result
    assert cls_id == 2
    assert xc == pytest.approx(0.20)
    assert bw == pytest.approx(0.40)
    assert yc == pytest.approx(0.375)
    assert bh == pytest.approx(0.25)
    assert xc - bw / 2.0 >= 0.0
    assert xc + bw / 2.0 <= 1.0


@pytest.mark.parametrize(
    "quad",
    [
        _make_quad(-80, 10, -10, 50),   # completely left of image -> clamped w == 0
        _make_quad(10, 600, 80, 700),   # completely below image -> clamped h == 0
        _make_quad(50, 20, 50, 80),     # zero width
        _make_quad(20, 40, 90, 40),     # zero height
    ],
)
def test_degenerate_or_completely_outside_boxes_are_skipped(quad: dict[str, float]) -> None:
    """Boxes with w <= 0 or h <= 0 after clamping must be discarded."""
    assert merge_quads_to_yolo_bbox([quad], img_width=100, img_height=500) is None

    valid_line = {"category": "menu.cnt", "words": [{"quad": quad}]}
    assert valid_line_to_yolo_bbox(valid_line, img_width=100, img_height=500) is None


@pytest.mark.parametrize(
    "ignored_category",
    [
        "menu.num",
        "menu.unitprice",
        "menu.sub.nm",
        "sub_total.etc",
        "total.cashprice",
        "total.changeprice",
        "total.creditcardprice",
        "void_menu.nm",
        "unknown.category",
        None,
    ],
)
def test_non_target_categories_are_ignored(ignored_category) -> None:
    """Categories outside the 5 target classes must return None."""
    valid_line = {
        "category": ignored_category,
        "words": [{"quad": _make_quad(10, 20, 80, 50), "text": "IGNORED"}],
    }
    assert valid_line_to_yolo_bbox(valid_line, img_width=200, img_height=400) is None


def test_extract_yolo_annotations_filters_and_maps_subtotal_variants() -> None:
    """All 4 subtotal/tax/service/discount categories map to class 3 while non-targets are skipped."""
    gt = {
        "valid_line": [
            {"category": "sub_total.subtotal_price", "words": [{"quad": _make_quad(10, 10, 50, 30)}]},
            {"category": "sub_total.tax_price", "words": [{"quad": _make_quad(10, 40, 50, 60)}]},
            {"category": "sub_total.service_price", "words": [{"quad": _make_quad(10, 70, 50, 90)}]},
            {"category": "sub_total.discount_price", "words": [{"quad": _make_quad(10, 100, 50, 120)}]},
            {"category": "total.cashprice", "words": [{"quad": _make_quad(10, 130, 50, 150)}]},
        ]
    }
    boxes = extract_yolo_annotations(gt, img_width=100, img_height=200)
    assert len(boxes) == 4
    assert all(box[0] == 3 for box in boxes)
