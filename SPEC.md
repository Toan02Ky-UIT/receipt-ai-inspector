# SPEC.md — Receipt AI Inspector (Phase 1: Data & Preprocessing)

## 1. Project Overview
End-to-end Document AI pipeline for receipt quality checking, deskewing, and key region detection (for bill splitting & expense tracking).
- **Database:** PostgreSQL (configured in Phase 3 via Docker Compose)
- **Dataset:** CORD-v2 (`naver-clova-ix/cord-v2` from HuggingFace)

## 2. Class Mapping (CORD-v2 -> YOLO Format)
Map raw CORD-v2 categories into 5 target classes; ignore all other categories:
- `0`: `item_name` <- `menu.nm`
- `1`: `item_qty` <- `menu.cnt`
- `2`: `item_price` <- `menu.price`
- `3`: `subtotal_tax` <- `sub_total.subtotal_price`, `sub_total.tax_price`, `sub_total.service_price`, `sub_total.discount_price`
- `4`: `total_price` <- `total.total_price`

Output format: Standard YOLO TXT (`class_id x_center y_center width height`, normalized `[0, 1]`), plus `configs/dataset.yaml`.

## 3. Module Specification: `src/preprocessing/`

### 3.1. `src/preprocessing/quality.py`
- Function: `check_blur(image: np.ndarray, threshold: float = 100.0, target_width: int = 800) -> dict`
- Behavior:
  1. Validate input is a non-empty `np.ndarray` (raise `ValueError` otherwise).
  2. Resize image proportionally to `target_width` (if width != target_width) so Laplacian variance is resolution-invariant.
  3. Convert to grayscale and compute `cv2.Laplacian(gray, cv2.CV_64F).var()`.
  4. Return `{"is_blurry": bool, "blur_score": float, "threshold": float}`.

### 3.2. `src/preprocessing/deskew.py`
- Function: `deskew_image(image: np.ndarray, min_angle: float = 1.0, max_angle: float = 15.0) -> tuple[np.ndarray, float]`
- Behavior:
  1. Estimate skew angle in degrees from text/receipt structure.
  2. If `abs(angle) < min_angle` or `abs(angle) > max_angle`, return original image unchanged and `0.0`.
  3. Otherwise, rotate around image center with border replication (`cv2.BORDER_REPLICATE`) to avoid black artifacts, and return `(rotated_image, applied_angle)`.

### 3.3. Configuration
- All thresholds (`blur_threshold`, `target_width`, `min_angle`, `max_angle`) must be loaded from `configs/preprocessing.yaml` (no magic numbers hardcoded in pipeline).

## 4. Verification Requirements (`tests/test_preprocessing.py`)
Write `pytest` unit tests covering:
- Sharp synthetic image -> `is_blurry == False`.
- Heavily Gaussian-blurred image -> `is_blurry == True`.
- Empty/invalid input -> raises `ValueError`.
- Straight synthetic text image -> `deskew_image` returns `applied_angle == 0.0`.
- Rotated synthetic image (e.g., 7 degrees) -> `deskew_image` detects and corrects angle within ±2 degrees tolerance.