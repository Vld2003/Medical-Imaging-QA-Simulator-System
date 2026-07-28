from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.image_loader import clip_to_uint8, load_uploaded_image, normalize_to_uint8
from modules.metrics import calculate_metrics, interpret_metrics
from modules.report import build_html_report
from modules.simulator import apply_case, create_synthetic_phantom


st.set_page_config(
    page_title="Medical Imaging Service Case Simulator",
    page_icon="🩻",
    layout="wide",
)


def enhance_contrast_clahe(img: np.ndarray) -> np.ndarray:
    """Contrast enhancement using CLAHE."""
    arr = normalize_to_uint8(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(arr)


def plot_histogram(img: np.ndarray):
    """Generate histogram figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(img.ravel(), bins=64)
    ax.set_title("Intensity Histogram")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixel Count")
    return fig


def metrics_to_dataframe(metrics: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Metric": key, "Value": round(value, 3) if np.isfinite(value) else value}
            for key, value in metrics.items()
        ]
    )


st.title("🩻 Medical Imaging Service Case Simulator")

st.caption(
    "Aplicație educațională pentru analiză simplă de calitate a imaginii și generare raport QA-style. "
    "Nu este un instrument clinic validat."
)


with st.sidebar:

    st.header("Input")

    input_mode = st.radio(
        "Alege sursa imaginii:",
        [
            "Încarcă imagine / DICOM",
            "Folosește phantom demo",
        ],
    )

    uploaded_file = None
    selected_case = "Normal"

    cases = [
        "Normal",
        "Contrast scăzut",
        "Zgomot crescut",
        "Blur / mișcare",
        "Neuniformitate",
        "Artefact bandă",
    ]

    if input_mode == "Încarcă imagine / DICOM":

        uploaded_file = st.file_uploader(
            "Încarcă fișier",
            type=[
                "dcm",
                "dicom",
                "png",
                "jpg",
                "jpeg",
                "bmp",
                "tif",
                "tiff",
            ],
        )

        selected_case = st.selectbox(
            "Simulează o problemă peste imagine:",
            cases,
        )

    else:

        selected_case = st.selectbox(
            "Alege scenariul demonstrativ:",
            cases,
        )

    st.divider()

    st.markdown("### Praguri euristice")

    st.write(
        "Interpretarea este orientativă. "
        "Pentru QA real se folosesc phantom, protocoale, toleranțe și documentația producătorului."
    )


# ===========================
# IMAGE LOADING
# ===========================

image = None
metadata = {}
file_name = selected_case

if input_mode == "Încarcă imagine / DICOM":

    if uploaded_file is not None:

        try:

            image, metadata = load_uploaded_image(uploaded_file)

            image = apply_case(image, selected_case)

            file_name = uploaded_file.name

            metadata["Simulated case"] = selected_case

        except Exception as exc:

            st.error(f"Eroare la încărcare:\n{exc}")

    else:

        st.info("Încarcă o imagine sau un fișier DICOM.")

else:

    image = create_synthetic_phantom()

    image = apply_case(image, selected_case)

    metadata = {
        "Source": "Synthetic Phantom",
        "Simulated case": selected_case,
        "Rows": image.shape[0],
        "Columns": image.shape[1],
    }

if image is not None:

    metrics = calculate_metrics(image)

    status, observations, recommendations = interpret_metrics(metrics)

    enhanced = enhance_contrast_clahe(image)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Imagine analizată")

        st.image(
            clip_to_uint8(image),
            caption=file_name,
            clamp=True,
        )

    with col2:

        st.subheader("Contrast Enhancement (CLAHE)")

        st.image(
            enhanced,
            caption="CLAHE",
            clamp=True,
        )

    st.divider()

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Metrici")

        df = metrics_to_dataframe(metrics)

        st.dataframe(
            df,
            hide_index=True,
        )

    with col4:

        st.subheader("Histogramă")

        fig = plot_histogram(image)

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    st.subheader("Interpretare")

    st.success(status)

    st.markdown("### Observații")

    for obs in observations:
        st.write(f"• {obs}")

    st.markdown("### Recomandări")

    for rec in recommendations:
        st.write(f"• {rec}")

    st.divider()

    with st.expander("Metadata"):

        st.json(metadata)

    report_html = build_html_report(
        file_name=file_name,
        metadata=metadata,
        metrics=metrics,
        status=status,
        observations=observations,
        recommendations=recommendations,
    )

    st.download_button(
        "Descarcă raport HTML",
        data=report_html,
        file_name="medical_imaging_qa_report.html",
        mime="text/html",
    )

    st.warning(
        "Aplicația este destinată exclusiv scopurilor educaționale și de portofoliu. "
        "Nu reprezintă un dispozitiv medical și nu trebuie utilizată pentru diagnostic."
    )
