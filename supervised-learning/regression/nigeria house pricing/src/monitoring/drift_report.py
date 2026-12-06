"""Generate a simple drift report with Evidently when reference/current data are supplied."""
from pathlib import Path
import pandas as pd

def create_drift_report(reference_csv: str, current_csv: str, output_html: str = "artifacts/reports/drift.html"):
    reference = pd.read_csv(reference_csv)
    current = pd.read_csv(current_csv)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        report = Report([DataDriftPreset()])
        result = report.run(reference_data=reference, current_data=current)
        output = Path(output_html)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(output))
        return str(output)
    except ImportError as exc:
        raise RuntimeError("Install the evidently dependency to create drift reports") from exc
