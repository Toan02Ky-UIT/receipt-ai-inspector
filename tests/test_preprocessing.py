"""Unit tests for receipt preprocessing modules (quality & deskew)."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import DEFAULT_CONFIG_PATH, load_preprocessing_config
from src.preprocessing.deskew import deskew_image
from src.preprocessing.quality import check_blur


def _create_synthetic_receipt(width: int = 800, height: int = 1000) -> np.ndarray:
    """Generate a sharp synthetic BGR receipt image with horizontal text lines."""
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    scale = width / 800.0

    lines = [
        "RECEIPT AI INSPECTOR CAFE",
        "123 Nguyen Hue, District 1",
        "------------------------------------",
        "1x Espresso                45,000",
        "2x Croissant               70,000",
        "1x Matcha Latte            55,000",
        "1x Mineral Water           20,000",
        "------------------------------------",
        "SUBTOTAL                  190,000",
        "VAT (8%)                   15,200",
        "TOTAL                     205,200",
    ]

    y = int(round(120 * scale))
    x = int(round(80 * scale))
    line_step = int(round(75 * scale))
    thickness = max(1, int(round(2 * scale)))

    for idx, text in enumerate(lines):
        base_font = 1.0 if idx in (0, len(lines) - 1) else 0.85
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            base_font * scale,
            (20, 20, 20),
            thickness,
            cv2.LINE_AA,
        )
        y += line_step

    return canvas


def _rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate synthetic receipt around its center with replicated borders."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def test_load_preprocessing_config() -> None:
    """Verify required preprocessing thresholds are loaded from YAML."""
    config = load_preprocessing_config(DEFAULT_CONFIG_PATH)
    assert set(config.keys()) >= {
        "blur_threshold",
        "target_width",
        "min_angle",
        "max_angle",
    }
    assert config["blur_threshold"] > 0
    assert config["target_width"] > 0
    assert 0 <= config["min_angle"] <= config["max_angle"]


def test_check_blur_sharp_synthetic_image() -> None:
    """Sharp synthetic receipt image should be classified as not blurry."""
    sharp_img = _create_synthetic_receipt()
    result = check_blur(sharp_img)

    assert set(result.keys()) == {"is_blurry", "blur_score", "threshold"}
    assert isinstance(result["is_blurry"], bool)
    assert isinstance(result["blur_score"], float)
    assert isinstance(result["threshold"], float)
    assert result["is_blurry"] is False
    assert result["blur_score"] >= result["threshold"]


def test_check_blur_heavily_blurred_image() -> None:
    """Heavily Gaussian-blurred receipt image should be classified as blurry."""
    sharp_img = _create_synthetic_receipt()
    blurred_img = cv2.GaussianBlur(sharp_img, (31, 31), sigmaX=12.0)

    sharp_result = check_blur(sharp_img)
    blur_result = check_blur(blurred_img)

    assert blur_result["is_blurry"] is True
    assert blur_result["blur_score"] < blur_result["threshold"]
    assert blur_result["blur_score"] < sharp_result["blur_score"]


def test_check_blur_resolution_invariance() -> None:
    """Resizing to target_width keeps blur scores consistent across input scales."""
    high_res_img = _create_synthetic_receipt(width=1600, height=2000)
    std_res_img = _create_synthetic_receipt(width=800, height=1000)

    res_high = check_blur(high_res_img, target_width=800)
    res_std = check_blur(std_res_img, target_width=800)

    assert res_high["is_blurry"] is False
    assert res_std["is_blurry"] is False
    assert res_high["blur_score"] == pytest.approx(res_std["blur_score"], rel=0.25)


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        "not_an_image",
        [1, 2, 3],
        np.array([]),
        np.zeros((0, 100, 3), dtype=np.uint8),
        np.zeros((100,), dtype=np.uint8),
        np.zeros((100, 100, 2), dtype=np.uint8),
    ],
)
def test_preprocessing_invalid_inputs_raise_value_error(invalid_input) -> None:
    """Empty or non-image inputs must raise ValueError in both modules."""
    with pytest.raises(ValueError):
        check_blur(invalid_input)

    with pytest.raises(ValueError):
        deskew_image(invalid_input)


def test_deskew_straight_synthetic_image() -> None:
    """Straight synthetic text image should remain unchanged with applied_angle == 0.0."""
    straight_img = _create_synthetic_receipt()
    output_img, applied_angle = deskew_image(straight_img)

    assert applied_angle == 0.0
    assert np.array_equal(output_img, straight_img)


@pytest.mark.parametrize("input_rotation", [7.0, -7.0])
def test_deskew_rotated_synthetic_image_within_tolerance(input_rotation: float) -> None:
    """Rotated synthetic receipt (e.g., ±7 deg) should be detected and corrected within ±2 deg."""
    straight_img = _create_synthetic_receipt()
    skewed_img = _rotate_image(straight_img, input_rotation)

    corrected_img, applied_angle = deskew_image(skewed_img)
    expected_correction = -input_rotation

    assert corrected_img.shape == skewed_img.shape
    assert abs(applied_angle - expected_correction) <= 2.0

    # Corners should use replicated light background rather than black (0, 0, 0) artifacts
    corners = [
        corrected_img[0, 0],
        corrected_img[0, -1],
        corrected_img[-1, 0],
        corrected_img[-1, -1],
    ]
    for corner in corners:
        assert int(np.mean(corner)) > 200

    # Re-running deskew on the corrected image should find negligible skew (0.0 applied)
    _, residual_angle = deskew_image(corrected_img)
    assert residual_angle == 0.0


def test_deskew_out_of_bounds_angles_return_unchanged() -> None:
    """Angles smaller than min_angle or larger than max_angle should not be rotated."""
    straight_img = _create_synthetic_receipt()

    tiny_skew = _rotate_image(straight_img, 0.3)
    out_small, angle_small = deskew_image(tiny_skew, min_angle=1.0, max_angle=15.0)
    assert angle_small == 0.0
    assert np.array_equal(out_small, tiny_skew)

    extreme_skew = _rotate_image(straight_img, 25.0)
    out_large, angle_large = deskew_image(extreme_skew, min_angle=1.0, max_angle=15.0)
    assert angle_large == 0.0
    assert np.array_equal(out_large, extreme_skew)


def test_deskew_straight_receipt_on_textured_background_no_moire_aliasing() -> None:
    """Straight receipt surrounded by dense background texture must not alias to ±45 deg."""
    rng = np.random.default_rng(123)
    textured_bg = rng.integers(80, 210, size=(1100, 900, 3), dtype=np.uint8)
    textured_bg = cv2.GaussianBlur(textured_bg, (5, 5), 0)
    receipt = _create_synthetic_receipt(width=600, height=800)
    textured_bg[150:950, 150:750] = receipt

    out_img, applied_angle = deskew_image(textured_bg)
    assert applied_angle == 0.0
    assert np.array_equal(out_img, textured_bg)
