"""Diagnose validation errors and freeze the 11 selected classical baselines.

This script reads validation predictions only. It does not open test files.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_classical_baselines import (  # noqa: E402
    LABEL_NAMES, evaluate, file_sha256, write_csv, write_json_atomic,
)


def diagnostic_row(program, model, input_id, frame):
    result = evaluate(frame["true_label"].to_numpy(), frame[f"pred_{model}"].to_numpy())
    confusion = result["confusion_matrix"]
    return {
        "program": program, "model": model, "input": input_id,
        "rows": result["rows"], "macro_f1": result["macro_f1"],
        "true_Masked": result["per_class"]["Masked"]["support"],
        "true_SDC": result["per_class"]["SDC"]["support"],
        "true_DUE": result["per_class"]["DUE"]["support"],
        "recall_DUE": result["per_class"]["DUE"]["recall"],
        "DUE_as_Masked": confusion[2][0], "DUE_as_SDC": confusion[2][1],
        "SDC_as_Masked": confusion[1][0], "SDC_as_DUE": confusion[1][2],
        "missing_true_classes": [name for name in LABEL_NAMES.values()
                                 if result["per_class"][name]["support"] == 0],
        "confusion_matrix": confusion,
    }


def freeze(config_path, results_root, preprocessing_root, split_root):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    programs = config["programs"]
    if "lud" in programs or len(programs) != 11:
        raise ValueError("Expected the fixed 11-program split with lud excluded")
    summary = json.loads((results_root / "validation_summary.json").read_text(encoding="utf-8"))
    if set(summary) != set(programs):
        raise ValueError("Validation summary must contain exactly the configured programs")

    rows = []
    frozen = {}
    for program in programs:
        directory = results_root / program
        model_path = directory / "selected_model.joblib"
        report_path = directory / "validation_metrics.json"
        predictions_path = directory / "validation_predictions.csv"
        state = json.loads((directory / "run_state.json").read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        chosen = summary[program]["selected_model"]
        if (state["status"] != "complete" or state["selected_model"] != chosen
                or report["selected_model"] != chosen
                or report["selection_metric"] != "pooled_validation_macro_f1"):
            raise ValueError(f"{program}: selection is incomplete or inconsistent")
        bundle = joblib.load(model_path)
        if bundle["program"] != program or bundle["model_name"] != chosen:
            raise ValueError(f"{model_path}: selected model differs from validation report")
        frame = pd.read_csv(predictions_path, usecols=["input", "true_label", f"pred_{chosen}"])
        expected_inputs = {f"{program}_{i}" for i in config["splits"]["validation"]["input_numbers"]}
        if set(frame["input"]) != expected_inputs or len(frame) != report["validation_rows"]:
            raise ValueError(f"{predictions_path}: validation inputs or row count differ")
        if not set(frame["true_label"]).issubset({0, 1, 2}) or not set(frame[f"pred_{chosen}"]).issubset({0, 1, 2}):
            raise ValueError(f"{predictions_path}: invalid labels")
        pooled = diagnostic_row(program, chosen, "all", frame)
        if abs(pooled["macro_f1"] - report["selected_macro_f1"]) > 1e-12:
            raise ValueError(f"{program}: saved predictions disagree with validation report")
        rows.append(pooled)
        for input_id in sorted(expected_inputs, key=lambda value: int(value.rsplit("_", 1)[1])):
            rows.append(diagnostic_row(program, chosen, input_id, frame.loc[frame["input"] == input_id]))
        preprocessor_path = preprocessing_root / program / "preprocessor.joblib"
        manifest_path = preprocessing_root / program / "feature_manifest.json"
        if not preprocessor_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"{program}: missing preprocessing artifact")
        for split in ("train", "validation"):
            source = split_root / program / f"{split}.csv"
            if file_sha256(source) != report[f"{split}_sha256"]:
                raise ValueError(f"{source}: changed since training")
        if file_sha256(preprocessor_path) != report["preprocessor_sha256"]:
            raise ValueError(f"{program}: preprocessor changed since training")
        frozen[program] = {
            "selected_model": chosen,
            "validation_macro_f1": report["selected_macro_f1"],
            "model_sha256": file_sha256(model_path),
            "preprocessor_sha256": file_sha256(preprocessor_path),
            "feature_manifest_sha256": file_sha256(manifest_path),
            "train_sha256": report["train_sha256"],
            "validation_sha256": report["validation_sha256"],
            "validation_report_sha256": file_sha256(report_path),
            "validation_predictions_sha256": file_sha256(predictions_path),
        }

    diagnostics_path = results_root / "validation_diagnostics.json"
    write_json_atomic(diagnostics_path, {
        "label_order": list(LABEL_NAMES.values()),
        "note": "Per-input Macro-F1 includes zero for absent true classes; inspect class supports.",
        "rows": rows,
    })
    csv_rows = [{key: value for key, value in row.items()
                 if key not in ("missing_true_classes", "confusion_matrix")}
                for row in rows]
    write_csv(results_root / "validation_diagnostics.csv", csv_rows)
    write_json_atomic(results_root / "frozen_manifest.json", {
        "schema_version": 1,
        "selection_rule": "highest pooled validation Macro-F1 among four fixed classifiers",
        "input_split_config_sha256": file_sha256(config_path),
        "validation_diagnostics_sha256": file_sha256(diagnostics_path),
        "programs": frozen,
    })
    print(f"Diagnosed and froze {len(frozen)} programs; no test data read")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--results-root", type=Path, default=Path("results/classical_baselines"))
    parser.add_argument("--preprocessing-root", type=Path, default=Path("results/classical_preprocessing"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    args = parser.parse_args()
    freeze(args.config, args.results_root, args.preprocessing_root, args.split_root)


if __name__ == "__main__":
    main()
