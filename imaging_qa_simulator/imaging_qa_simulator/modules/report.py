from __future__ import annotations

from datetime import datetime
from html import escape


def _rows_from_dict(d: dict) -> str:
    rows = []
    for key, value in d.items():
        rows.append(f"<tr><td>{escape(str(key))}</td><td>{escape(str(value))}</td></tr>")
    return "\n".join(rows)


def _list_items(items: list[str]) -> str:
    return "\n".join(f"<li>{escape(item)}</li>" for item in items)


def build_html_report(
    file_name: str,
    metadata: dict,
    metrics: dict,
    status: str,
    observations: list[str],
    recommendations: list[str],
) -> str:
    """Build a simple, self-contained HTML QA report string for download."""

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    display_metrics = {
        k: (round(v, 3) if isinstance(v, float) and np_isfinite(v) else v)
        for k, v in metrics.items()
    }

    metrics_rows = _rows_from_dict(display_metrics)
    metadata_rows = _rows_from_dict(metadata)

    html = f"""<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="UTF-8">
<title>Medical Imaging QA Report - {escape(file_name)}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; color: #1f2933; }}
  h1 {{ font-size: 20px; }}
  h2 {{ font-size: 16px; margin-top: 28px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; }}
  td, th {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; font-size: 13px; }}
  .status {{ font-size: 15px; font-weight: bold; margin-top: 10px; }}
  .disclaimer {{ margin-top: 30px; font-size: 11px; color: #6b7280; border-top: 1px solid #d0d7de; padding-top: 10px; }}
</style>
</head>
<body>
  <h1>Medical Imaging Service Case Simulator &mdash; QA Report</h1>
  <p><strong>Fisier:</strong> {escape(file_name)}<br>
     <strong>Generat la:</strong> {generated_at}</p>

  <h2>Metadata</h2>
  <table>{metadata_rows}</table>

  <h2>Metrici</h2>
  <table>{metrics_rows}</table>

  <h2>Interpretare</h2>
  <p class="status">{escape(status)}</p>

  <h3>Observatii</h3>
  <ul>{_list_items(observations)}</ul>

  <h3>Recomandari</h3>
  <ul>{_list_items(recommendations)}</ul>

  <p class="disclaimer">
    Acest raport este generat automat, in scop educational si de portofoliu.
    Nu reprezinta un raport QA oficial si nu trebuie utilizat pentru decizii
    clinice sau de intretinere a echipamentelor medicale reale.
  </p>
</body>
</html>
"""

    return html


def np_isfinite(value: float) -> bool:
    """Local helper so this module doesn't need a hard numpy dependency just for this check."""

    try:
        return value == value and value not in (float("inf"), float("-inf"))
    except TypeError:  # pragma: no cover - defensive
        return True
