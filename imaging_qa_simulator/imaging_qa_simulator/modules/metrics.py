from __future__ import annotations

import cv2
import numpy as np


def _estimate_noise(image: np.ndarray) -> float:
    """Fast noise-sigma estimator (Immerkaer, 1996).

    Convolves with a Laplacian-like kernel that has zero response on smooth
    gradients, so it stays fairly insensitive to contrast/shading changes and
    responds mainly to genuine high-frequency (grain-like) noise.
    """

    h, w = image.shape
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(image.astype(np.float32), -1, kernel)

    denom = 6 * (w - 2) * (h - 2)
    if denom <= 0:
        return 0.0

    sigma = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / denom
    return float(sigma)


def _sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian - a common focus/blur proxy (higher = sharper)."""

    lap = cv2.Laplacian(image.astype(np.float32), cv2.CV_32F)
    return float(lap.var())


def _block_uniformity(image: np.ndarray, grid: int = 4) -> float:
    """Uniformity score (0-100, higher = more uniform) from large-scale block means.

    Unlike a plain global std/mean ratio, this specifically targets slow,
    large-scale shading (e.g. coil/detector non-uniformity) rather than
    reacting to overall contrast or pixel-level noise.
    """

    h, w = image.shape
    bh, bw = max(h // grid, 1), max(w // grid, 1)

    block_means = []
    for i in range(grid):
        for j in range(grid):
            block = image[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            if block.size:
                block_means.append(float(block.mean()))

    block_means = np.array(block_means)
    overall_mean = float(np.mean(block_means)) if block_means.size else 0.0

    if abs(overall_mean) <= 1e-6:
        return 0.0

    cov = float(np.std(block_means)) / abs(overall_mean)
    return float(max(0.0, 100.0 * (1.0 - cov)))


def _banding_index(image: np.ndarray) -> float:
    """Column/row mean variation - flags periodic banding/striping artifacts."""

    col_variation = float(np.std(image.mean(axis=0)))
    row_variation = float(np.std(image.mean(axis=1)))
    return float(max(col_variation, row_variation))


def calculate_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute a small set of simple, mostly-orthogonal image-quality metrics."""

    img = np.asarray(image, dtype=np.float32)
    noise = _estimate_noise(img)
    mean = float(np.mean(img))

    metrics = {
        "Mean Intensity": mean,
        "Std Deviation": float(np.std(img)),
        "Estimated Noise (sigma)": noise,
        "SNR": (mean / noise) if noise > 1e-6 else float(np.inf),
        "Sharpness (Laplacian var)": _sharpness(img),
        "Uniformity (%)": _block_uniformity(img),
        "Banding Index": _banding_index(img),
    }

    return metrics


def interpret_metrics(metrics: dict[str, float]) -> tuple[str, list[str], list[str]]:
    """Heuristic, rule-based interpretation of the metrics above.

    Thresholds are tuned for this demo's synthetic phantom / typical 8-bit-like
    image scale. This is intentionally simple and orientative - not a substitute
    for real QA protocols, calibrated phantoms, or manufacturer tolerances
    (see the disclaimer shown in the app and in the exported report).
    """

    observations: list[str] = []
    recommendations: list[str] = []
    flags = 0

    std = metrics.get("Std Deviation", 0.0)
    if std < 8:
        observations.append(f"Contrast global scăzut (deviație standard = {std:.1f}).")
        recommendations.append("Verifică parametrii de achiziție care influențează contrastul (ex. kVp, window/level, gain).")
        flags += 1
    else:
        observations.append(f"Contrast global în interval acceptabil (deviație standard = {std:.1f}).")

    noise = metrics.get("Estimated Noise (sigma)", 0.0)
    if noise > 5:
        observations.append(f"Zgomot estimat ridicat (σ ≈ {noise:.1f}).")
        recommendations.append("Verifică doza/gain-ul de achiziție și ia în calcul filtrare sau repetarea scanării unui phantom de referință.")
        flags += 1
    else:
        observations.append(f"Zgomot estimat în interval acceptabil (σ ≈ {noise:.1f}).")

    sharpness = metrics.get("Sharpness (Laplacian var)", 0.0)
    # Raw Laplacian variance scales with overall image contrast (a linear contrast
    # reduction shrinks it too, even with zero blur), so normalize by Std Deviation^2
    # before thresholding - this keeps the check specific to actual blur.
    relative_sharpness = sharpness / (std ** 2 + 1e-6)
    if relative_sharpness < 0.25:
        observations.append(f"Claritate scăzută (varianță Laplacian = {sharpness:.0f}) — posibil blur/mișcare.")
        recommendations.append("Verifică mișcarea pacientului în timpul achiziției sau calibrarea/focusul sistemului.")
        flags += 1
    else:
        observations.append(f"Claritate în interval acceptabil (varianță Laplacian = {sharpness:.0f}).")

    uniformity = metrics.get("Uniformity (%)", 100.0)
    if uniformity < 90:
        observations.append(f"Uniformitate scăzută ({uniformity:.1f}%) — posibilă neuniformitate de semnal (shading).")
        recommendations.append("Rulează testul de uniformitate conform protocolului QA al producătorului.")
        flags += 1
    else:
        observations.append(f"Uniformitate în interval acceptabil ({uniformity:.1f}%).")

    banding = metrics.get("Banding Index", 0.0)
    if banding > 8:
        observations.append(f"Variație periodică pe rânduri/coloane detectată (indice = {banding:.1f}) — posibil artefact de bandă.")
        recommendations.append("Verifică integritatea detectorului/bobinei și cablajele asociate; recalibrează dacă artefactul persistă.")
        flags += 1

    if not recommendations:
        recommendations.append("Nicio acțiune corectivă necesară pe baza acestor metrici orientative.")

    if flags == 0:
        status = "Toate metricile sunt în intervale acceptabile (orientativ)."
    elif flags <= 2:
        status = "Una sau mai multe metrici indică o posibilă problemă — recomandăm verificare suplimentară."
    else:
        status = "Mai multe metrici indică probleme — recomandăm verificare tehnică amănunțită."

    return status, observations, recommendations
