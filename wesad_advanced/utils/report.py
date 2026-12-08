"""Report values: every number an analysis contributes to the final report.

Each analysis writes ``results/<analysis>/report_values.csv`` with one row per
number (unrounded), so any value in the report can be traced to one row:

    ref, item, value
    Table 5, "advanced - baseline_lr [bvp] mean_delta", 0.1196...
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class ReportValues:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, ref: str, item: str, value) -> None:
        if hasattr(value, "item"):  # numpy scalar -> python scalar
            value = value.item()
        self.rows.append({"ref": ref, "item": item, "value": value})

    def add_many(self, ref: str, prefix: str, values: dict) -> None:
        for k, v in values.items():
            self.add(ref, f"{prefix} {k}", v)

    def write(self, out: Path) -> Path:
        path = Path(out) / "report_values.csv"
        pd.DataFrame(self.rows, columns=["ref", "item", "value"]).to_csv(path, index=False)
        return path
