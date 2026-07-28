# Medical Imaging Service Case Simulator

Educational Streamlit app that simulates common image-quality issues (low
contrast, noise, blur, non-uniformity, banding) on a synthetic phantom or an
uploaded image/DICOM file, computes simple QA-style metrics, and exports an
HTML report.

## What was fixed / built

The file you pasted (`app.py`) imports four functions from a `modules/`
package that wasn't included:

- `modules.image_loader` — `load_uploaded_image`, `normalize_to_uint8`
- `modules.metrics` — `calculate_metrics`, `interpret_metrics`
- `modules.report` — `build_html_report`
- `modules.simulator` — `apply_case`, `create_synthetic_phantom`

Those didn't exist yet, so the app couldn't run at all. All four were built
from scratch to match what `app.py` expects. While building/testing them,
two real bugs turned up and were fixed:

1. **Raw image display could crash or look wrong.** `st.image(image, ...)`
   was passed the raw float array directly. After simulating noise or a
   banding artifact, pixel values can fall outside `[0, 255]`, which Streamlit
   doesn't render correctly even with `clamp=True`. Fixed by adding a
   `clip_to_uint8()` helper (clip, not stretch — see below) and using it for
   the display call.

2. **Metric thresholds weren't just guessed — they were tested against real
   output and two of them were wrong at first pass:**
   - Raw Laplacian variance (the sharpness proxy) scales with overall
     contrast, so a pure contrast reduction was *also* flagged as "blur" even
     with zero actual blur. Fixed by normalizing sharpness by `Std²` before
     thresholding, which cancels out under a linear contrast change (verified
     empirically: baseline and low-contrast cases land on nearly the same
     ratio, while true blur drops ~20x below both).
   - The first phantom design (flat background + large uniform disc) made
     the uniformity/banding metrics fire on the *unmodified* "Normal" case,
     just from the disc-on-background geometry — nothing to do with a
     simulated artifact. Redesigned the phantom to be homogeneous overall
     (closer to how real QA uniformity phantoms are built) and re-tuned every
     threshold against the actual measured values for all 6 cases.

   Current calibration (see `test_calibration.py`), each case correctly
   isolates its own metric with the "Normal" case clean:

   | Case | Flags |
   |---|---|
   | Normal | none |
   | Contrast scăzut | Std Deviation |
   | Zgomot crescut | Estimated Noise |
   | Blur / mișcare | Relative sharpness |
   | Neuniformitate | Uniformity **and** Banding (a smooth radial gradient legitimately shows up in both — see note below) |
   | Artefact bandă | Banding |

## Notable design choices

- **`clip_to_uint8` vs `normalize_to_uint8`** — two different helpers on
  purpose. `normalize_to_uint8` min-max stretches an image, which is what you
  want right before CLAHE (contrast enhancement should start from the full
  range). But using it for the *raw* image display would rescale a
  low-contrast simulated case back to full range, undoing the very problem
  you're trying to show. `clip_to_uint8` just clips to `[0, 255]` and casts,
  preserving the actual simulated brightness/contrast for an honest "before"
  panel next to the CLAHE "after" panel.
- **Noise estimation** uses Immerkær's fast noise-variance estimator (a
  Laplacian-of-Gaussian-like kernel whose expected response is ~0 on smooth
  content), so it stays fairly decoupled from contrast/shading changes and
  responds mainly to true high-frequency noise.
- **DICOM loading** applies `RescaleSlope`/`RescaleIntercept` (relevant for
  CT Hounsfield units) and then a percentile-based auto-window (clip to the
  0.5–99.5 percentile, then stretch) so a real DICOM file lands on a
  comparable intensity scale to the synthetic phantom and to regular photos —
  otherwise the fixed thresholds above (tuned near a 0–255 scale) wouldn't
  transfer to raw CT/MR values.
- The "Neuniformitate" case tripping both the uniformity *and* banding flags
  is left as-is rather than force-separated: a smooth large-scale gradient
  genuinely does show up as a column/row-mean trend too, and the app already
  labels this interpretation as heuristic/orientative throughout the UI and
  the exported report.

## Known limitation of this environment

I built and tested this in a sandbox with **no internet access**, so
`streamlit` and `pydicom` couldn't be installed here. Everything that could
be tested without them was tested directly (see `test_calibration.py`):
phantom generation, all 6 simulated cases, all metrics, threshold
calibration, the standard-image loading path (PNG/JPG), the CLAHE/histogram/
dataframe helpers, and the HTML report generator. The DICOM-loading branch
and the live Streamlit UI itself are implemented against their standard,
well-documented APIs but weren't execution-tested — worth a smoke test on
your machine, especially with a real `.dcm` file.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
app.py                     # Streamlit UI
modules/
  image_loader.py          # file/DICOM loading, uint8 display helpers
  simulator.py              # synthetic phantom + the 6 simulated cases
  metrics.py                # metric calculation + heuristic interpretation
  report.py                 # HTML report generation
test_calibration.py        # standalone script used to verify/tune thresholds
requirements.txt
```
