from __future__ import annotations

import numpy as np


def create_synthetic_phantom(size: int = 256) -> np.ndarray:
    """Create a simple synthetic QA phantom for demo purposes when no file is uploaded.

    Modeled after real imaging QA phantoms (e.g. ACR-style test objects): a large,
    intentionally near-homogeneous field (so the "Normal" case reads as uniform) with
    a few thin resolution rings and small low-contrast inserts layered on top. Deliberately
    NOT a disc-on-a-very-different-background design - that geometry alone would dominate
    the uniformity/banding metrics below and make even the unmodified phantom look
    "non-uniform", independent of any simulated defect.
    """

    y, x = np.ogrid[:size, :size]
    cy, cx = size / 2, size / 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    base_level = 110.0
    phantom = np.full((size, size), base_level, dtype=np.float32)

    # Faint edge falloff so the phantom still reads visually as a round object,
    # without introducing a large flat-background step.
    edge_radius = size * 0.47
    outside = r > edge_radius
    phantom[outside] -= 15.0

    # Thin resolution rings (low area fraction -> small effect on block/column means).
    for i, radius_frac in enumerate([0.35, 0.27, 0.19, 0.11]):
        ring_r = size * radius_frac
        band = (r >= ring_r - 2) & (r <= ring_r + 2)
        phantom[band] = base_level + 20.0 + i * 8.0

    # Small low-contrast inserts at fixed offsets from center.
    insert_specs = [
        (cx - 60, cy - 40, 10, base_level - 20.0),
        (cx + 60, cy - 40, 10, base_level + 25.0),
        (cx - 60, cy + 50, 10, base_level + 40.0),
        (cx + 60, cy + 50, 10, base_level - 35.0),
    ]

    for ix, iy, ir, val in insert_specs:
        mask = (x - ix) ** 2 + (y - iy) ** 2 <= ir ** 2
        phantom[mask] = val

    return phantom


def _reduce_contrast(image: np.ndarray, factor: float = 0.35) -> np.ndarray:
    mean = float(image.mean())
    return mean + (image - mean) * factor


def _add_gaussian_noise(image: np.ndarray, sigma: float = 18.0) -> np.ndarray:
    rng = np.random.default_rng()
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    return image + noise


def _motion_blur(image: np.ndarray, ksize: int = 15) -> np.ndarray:
    import cv2

    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    kernel /= ksize

    # Filter directly on float32 so we don't clip/lose dynamic range here -
    # any windowing/clipping happens later, only for display.
    blurred = cv2.filter2D(image.astype(np.float32), -1, kernel)
    return blurred


def _apply_nonuniformity(image: np.ndarray) -> np.ndarray:
    rows, cols = image.shape
    y, x = np.mgrid[0:rows, 0:cols]

    cy, cx = rows / 2, cols / 2
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2) or 1.0

    shading = 1.0 - 0.5 * (dist / max_dist)  # 1.0 at center -> 0.5 at edges

    return image * shading


def _apply_band_artifact(image: np.ndarray, amplitude: float = 20.0) -> np.ndarray:
    rows, cols = image.shape
    band = amplitude * np.sin(np.linspace(0, 8 * np.pi, cols))
    return image + band[np.newaxis, :].astype(np.float32)


CASE_FUNCTIONS = {
    "Normal": lambda img: img,
    "Contrast scăzut": _reduce_contrast,
    "Zgomot crescut": _add_gaussian_noise,
    "Blur / mișcare": _motion_blur,
    "Neuniformitate": _apply_nonuniformity,
    "Artefact bandă": _apply_band_artifact,
}


def apply_case(image: np.ndarray, case: str) -> np.ndarray:
    """Apply a simulated image-quality issue to a 2D array, for demo/QA-training purposes.

    Falls back to the identity ("Normal") transform for an unrecognized case name,
    instead of raising, so a stale/renamed case never crashes the app.
    """

    func = CASE_FUNCTIONS.get(case, CASE_FUNCTIONS["Normal"])
    return func(np.asarray(image, dtype=np.float32))
