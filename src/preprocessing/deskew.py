"""Receipt image skew estimation and correction module."""

import cv2
import numpy as np

from src.preprocessing import load_preprocessing_config

_CONFIG = load_preprocessing_config()
_DEFAULT_MIN_ANGLE = float(_CONFIG["min_angle"])
_DEFAULT_MAX_ANGLE = float(_CONFIG["max_angle"])

_ESTIMATION_MAX_DIM = 600
_MAX_SAMPLE_POINTS = 15000
_SEARCH_BOUND_DEG = 45.0


def _validate_image(image: np.ndarray) -> None:
    """Validate that input is a non-empty 2D or 3D image ndarray."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a numpy.ndarray.")
    if image.size == 0:
        raise ValueError("Input image cannot be empty.")
    if image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"Invalid image dimensions: {image.shape}.")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {image.shape[2]}.")


def _to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert input image to a uint8 2D grayscale array."""
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    if gray.dtype == np.uint8:
        return gray
    if np.issubdtype(gray.dtype, np.floating) and float(gray.max()) <= 1.0:
        return np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return np.clip(gray, 0, 255).astype(np.uint8)


_SMOOTH_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0


def _best_projection_angle(xs: np.ndarray, ys: np.ndarray, angles_deg: np.ndarray) -> float:
    """Find rotation angle maximizing smoothed horizontal projection profile transitions."""
    best_angle = 0.0
    best_score = -1.0

    for angle in angles_deg:
        rad = np.deg2rad(angle)
        y_rot = np.rint(-xs * np.sin(rad) + ys * np.cos(rad)).astype(np.int32)
        y_rot -= int(y_rot.min())
        hist = np.bincount(y_rot).astype(np.float64)
        if hist.size < 5:
            continue
        # Binomial low-pass filter suppresses discrete pixel-grid Moire aliasing (e.g., at ±45 deg)
        smoothed = np.convolve(hist, _SMOOTH_KERNEL, mode="valid")
        if smoothed.size < 2:
            continue
        score = float(np.sum(np.diff(smoothed) ** 2))
        if score > best_score or (score == best_score and abs(angle) < abs(best_angle)):
            best_score = score
            best_angle = float(angle)

    return best_angle


def estimate_skew_angle(image: np.ndarray) -> float:
    """Estimate the corrective rotation angle (in degrees) needed to make receipt text horizontal.

    The returned angle uses OpenCV's ``cv2.getRotationMatrix2D`` sign convention
    (positive = counter-clockwise, negative = clockwise).
    """
    _validate_image(image)
    gray = _to_uint8_grayscale(image)

    height, width = gray.shape[:2]
    max_dim = max(height, width)
    if max_dim > _ESTIMATION_MAX_DIM:
        scale = _ESTIMATION_MAX_DIM / float(max_dim)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if int(gray.max()) - int(gray.min()) < 10:
        return 0.0

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)
    if np.count_nonzero(edges) < 50:
        normalized = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
        edges = cv2.Canny(normalized, 50, 150)

    ys, xs = np.nonzero(edges)
    if xs.size < 20:
        return 0.0

    if xs.size > _MAX_SAMPLE_POINTS:
        stride = max(1, xs.size // _MAX_SAMPLE_POINTS)
        xs = xs[::stride]
        ys = ys[::stride]

    xs_f = xs.astype(np.float32)
    ys_f = ys.astype(np.float32)

    coarse_angles = np.arange(-_SEARCH_BOUND_DEG, _SEARCH_BOUND_DEG + 1e-9, 1.0)
    coarse_best = _best_projection_angle(xs_f, ys_f, coarse_angles)

    fine_low = max(-_SEARCH_BOUND_DEG, coarse_best - 1.0)
    fine_high = min(_SEARCH_BOUND_DEG, coarse_best + 1.0)
    fine_angles = np.arange(fine_low, fine_high + 1e-9, 0.1)
    fine_best = _best_projection_angle(xs_f, ys_f, fine_angles)

    return round(float(fine_best), 2)


def deskew_image(
    image: np.ndarray,
    min_angle: float = _DEFAULT_MIN_ANGLE,
    max_angle: float = _DEFAULT_MAX_ANGLE,
) -> tuple[np.ndarray, float]:
    """Detect and correct skew on a receipt image within [min_angle, max_angle].

    Args:
        image: Input receipt image as a non-empty numpy.ndarray.
        min_angle: Minimum absolute skew angle (degrees) required to trigger rotation.
        max_angle: Maximum absolute skew angle (degrees) allowed for automatic correction.

    Returns:
        Tuple of ``(output_image, applied_angle)``. If ``abs(angle) < min_angle`` or
        ``abs(angle) > max_angle``, returns ``(image, 0.0)`` unchanged.
    """
    _validate_image(image)
    if min_angle < 0 or max_angle < min_angle:
        raise ValueError(
            f"Invalid angle bounds: min_angle={min_angle}, max_angle={max_angle}."
        )

    applied_angle = estimate_skew_angle(image)
    if abs(applied_angle) < min_angle or abs(applied_angle) > max_angle:
        return image, 0.0

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    rotation_matrix = cv2.getRotationMatrix2D(center, applied_angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, float(applied_angle)
