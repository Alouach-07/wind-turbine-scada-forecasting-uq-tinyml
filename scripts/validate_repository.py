"""Lightweight integrity checks for the public research repository."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "notebooks/01_eda_and_data_quality.ipynb",
    "notebooks/02_forecasting_and_uq.ipynb",
    "notebooks/03_explainability.ipynb",
    "results/forecasting/model_comparison.csv",
    "results/forecasting/fastkan_uq_methods_comparison.csv",
    "models/tinyml/xgboost_fastkan_uq_tinyml/model_int8.tflite",
    "models/tinyml/gru_fastkan_uq_tinyml/model_int8.tflite",
]

PRIVATE_DATA_SUFFIXES = {".csv", ".parquet", ".feather", ".h5"}


def check_required_files() -> None:
    missing = [path for path in REQUIRED if not (ROOT / path).is_file()]
    if missing:
        raise AssertionError(f"Missing required files: {missing}")


def check_notebooks() -> None:
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        with path.open("r", encoding="utf-8") as stream:
            notebook = json.load(stream)
        if notebook.get("nbformat") != 4:
            raise AssertionError(f"Unsupported notebook format: {path}")
        if not notebook.get("cells"):
            raise AssertionError(f"Notebook contains no cells: {path}")
        stale_outputs = [
            index
            for index, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code" and cell.get("outputs")
        ]
        if stale_outputs:
            raise AssertionError(f"Notebook contains stale outputs in cells {stale_outputs}: {path}")


def check_private_data() -> None:
    for folder in (ROOT / "data" / "raw", ROOT / "data" / "processed"):
        files = [p for p in folder.rglob("*") if p.is_file() and p.name != ".gitkeep"]
        forbidden = [p for p in files if p.suffix.lower() in PRIVATE_DATA_SUFFIXES]
        if forbidden:
            raise AssertionError(f"Private data must not be committed: {forbidden}")


def read_header(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return set(next(csv.reader(stream)))


def check_result_schemas() -> None:
    model_cols = read_header(ROOT / "results/forecasting/model_comparison.csv")
    if not {"Model", "MAE", "RMSE", "R2"}.issubset(model_cols):
        raise AssertionError("Unexpected model-comparison schema")
    uq_cols = read_header(ROOT / "results/forecasting/fastkan_uq_methods_comparison.csv")
    required_uq = {"Model", "Coverage_95", "IntervalWidth_95", "Gaussian_NLL", "CRPS_Gaussian"}
    if not required_uq.issubset(uq_cols):
        raise AssertionError("Unexpected UQ-comparison schema")


def check_tinyml_models() -> None:
    expected_bytes = 80_056
    for model in (
        ROOT / "models/tinyml/xgboost_fastkan_uq_tinyml/model_int8.tflite",
        ROOT / "models/tinyml/gru_fastkan_uq_tinyml/model_int8.tflite",
    ):
        payload = model.read_bytes()
        if len(payload) != expected_bytes:
            raise AssertionError(f"Unexpected TinyML size for {model}: {len(payload)}")
        if payload[4:8] != b"TFL3":
            raise AssertionError(f"Invalid TensorFlow Lite flatbuffer signature: {model}")


def main() -> None:
    check_required_files()
    check_notebooks()
    check_private_data()
    check_result_schemas()
    check_tinyml_models()
    print("Repository validation passed.")


if __name__ == "__main__":
    main()
