"""Image blur/quality inspection module using resolution-invariant Laplacian variance."""

import cv2
import numpy as np

from src.preprocessing import load_preprocessing_config

_CONFIG = load_preprocessing_config()
_DEFAULT_BLUR_THRESHOLD = float(_CONFIG["blur_threshold"])
_DEFAULT_TARGET_WIDTH = int(_CONFIG["target_width"])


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


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D BGR(A) or single-channel image to 2D grayscale."""
    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)


def check_blur(
    image: np.ndarray,
    threshold: float = _DEFAULT_BLUR_THRESHOLD,
    target_width: int = _DEFAULT_TARGET_WIDTH,
) -> dict:
    """Evaluate whether a receipt image is blurry via Laplacian variance.

    Args:
        image: Input receipt image as a non-empty numpy.ndarray (grayscale, BGR, or BGRA).
        threshold: Laplacian variance cutoff below which an image is marked blurry.
        target_width: Target width in pixels for proportional resizing before scoring.

    Returns:
        Dictionary with keys ``is_blurry`` (bool), ``blur_score`` (float), and ``threshold`` (float).
    """
    _validate_image(image)
    if target_width <= 0:
        raise ValueError(f"target_width must be positive, got {target_width}.")
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}.")

    height, width = image.shape[:2]
    if width != target_width:
        scale = target_width / float(width)
        target_height = max(1, int(round(height * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
    else:
        resized = image

    gray = _to_grayscale(resized)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    threshold_val = float(threshold)

    return {
        "is_blurry": bool(blur_score < threshold_val),
        "blur_score": blur_score,
        "threshold": threshold_val,
    }
