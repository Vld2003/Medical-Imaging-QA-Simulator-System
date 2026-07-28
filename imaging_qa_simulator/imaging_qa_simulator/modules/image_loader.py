from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image


def _load_dicom(file_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a DICOM file and return a 2D float32 array (auto-windowed to ~0-255) + metadata."""

    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Citirea fișierelor DICOM necesită pachetul 'pydicom'. "
            "Instalează-l cu: pip install pydicom"
        ) from exc

    dataset = pydicom.dcmread(io.BytesIO(file_bytes))
    image = dataset.pixel_array.astype(np.float32)

    # Collapse non-2D pixel data (multi-frame cine, or RGB ultrasound) to a single 2D frame.
    if image.ndim == 3:
        if image.shape[-1] in (3, 4):
            image = image.mean(axis=-1)
        else:
            image = image[0]
    elif image.ndim == 4:
        image = image[0].mean(axis=-1)

    # Apply manufacturer rescale (e.g. CT Hounsfield Units) when present.
    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    image = image * slope + intercept

    # Simple auto-window: clip outlier percentiles then stretch to ~0-255.
    # This keeps downstream metrics/case-simulation on a consistent scale
    # regardless of the original modality's native intensity range.
    p_low, p_high = np.percentile(image, [0.5, 99.5])
    if p_high > p_low:
        image = np.clip(image, p_low, p_high)
        image = (image - p_low) / (p_high - p_low) * 255.0

    metadata = {
        "Modality": getattr(dataset, "Modality", "N/A"),
        "Rows": int(getattr(dataset, "Rows", image.shape[0])),
        "Columns": int(getattr(dataset, "Columns", image.shape[1])),
        "Bits Stored": getattr(dataset, "BitsStored", "N/A"),
        "Manufacturer": getattr(dataset, "Manufacturer", "N/A"),
    }

    return image, metadata


def _load_standard_image(file_bytes: bytes, name: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a standard raster image (png/jpg/bmp/tif...) as grayscale float32."""

    pil_image = Image.open(io.BytesIO(file_bytes)).convert("L")
    image = np.array(pil_image).astype(np.float32)

    metadata = {
        "Format": pil_image.format or name.split(".")[-1].upper(),
        "Rows": image.shape[0],
        "Columns": image.shape[1],
    }

    return image, metadata


def load_uploaded_image(uploaded_file) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an image or DICOM file uploaded through Streamlit's file_uploader.

    Returns a 2D float32 numpy array (grayscale, roughly in the 0-255 range)
    plus a metadata dict describing the source file.
    """

    name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if name.endswith(".dcm") or name.endswith(".dicom"):
        image, metadata = _load_dicom(file_bytes)
    else:
        image, metadata = _load_standard_image(file_bytes, name)

    metadata["File name"] = uploaded_file.name
    metadata["File size (KB)"] = round(len(file_bytes) / 1024, 1)

    return image, metadata


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """Min-max stretch an arbitrary-range 2D array to uint8 (0-255).

    Used before contrast-enhancement (CLAHE), where re-stretching the full
    dynamic range first is exactly what we want.
    """

    arr = np.asarray(img, dtype=np.float32)

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    lo, hi = float(finite.min()), float(finite.max())

    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)

    normalized = (arr - lo) / (hi - lo)
    normalized = np.clip(normalized, 0.0, 1.0)

    return (normalized * 255).astype(np.uint8)


def clip_to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip (not stretch) an array to the [0, 255] range and cast to uint8.

    Used to display the raw/simulated image as-is: unlike normalize_to_uint8,
    this does NOT rescale, so a simulated low-contrast or non-uniform case
    still looks the way it should instead of being stretched back to full range.
    """

    arr = np.nan_to_num(np.asarray(img, dtype=np.float32))
    return np.clip(arr, 0, 255).astype(np.uint8)
