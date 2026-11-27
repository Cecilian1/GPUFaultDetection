"""Evaluate frozen classical models once on held-out inputs 16-30, in chunks."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.classical_features import LABEL_NAMES, prepare_rows  # noqa: E402
from scripts.train_classical_baselines import (  # noqa: E402
    evaluate_confusion, file_sha256, write_csv, write_json_atomic,
)


def preflight(config_path, frozen_path, results_root, preprocessing_root, split_root):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if ("lud" in config["programs"] or set(frozen["programs"]) != set(config["programs"])
            or frozen["input_split_config_sha256"] != file_sha256(config_path)
            or frozen["validation_diagnostics_sha256"] != file_sha256(results_root / "validation_diagnostics.json")):
        raise ValueError("Frozen manifest differs from the configured validation experiment")
    for program, record in frozen["programs"].items():
        files = {
            "model_sha256": results_root / program / "selected_model.joblib",
            "preprocessor_sha256": preprocessing_root / program / "preprocessor.joblib",
            "feature_manifest_sha256": preprocessing_root / program / "feature_manifest.json",
            "validation_report_sha256": results_root / program / "validation_metrics.json",
            "validation_predictions_sha256": results_root / program / "validation_predictions.csv",
        }
        for key, path in files.items():
            if file_sha256(path) != record[key]:
                raise ValueError(f"{path}: changed after model freeze")
        for split in ("train", "validation"):
            path = split_root / program / f"{split}.csv"
            if file_sha256(path) != record[f"{split}_sha256"]:
                raise ValueError(f"{path}: changed after model freeze")
    return config, frozen


def evaluate_program(program, record, config, test_path, audit, results_root, output_root, chunk_size):
    expected = {f"{program}_{i}" for i in config["splits"]["test"]["input_numbers"]}
    expected_rows = audit["programs"][program]["splits"]["test"]["rows"]
    test_sha256 = file_sha256(test_path)
    if test_sha256 != audit["programs"][program]["splits"]["test"]["output_sha256"]:
        raise ValueError(f"{test_path}: differs from audited frozen split")
    directory = output_root / program
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "test_metrics.json"
    state_path = directory / "run_state.json"
    if report_path.exists() and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") == "complete":
            old = json.loads(report_path.read_text(encoding="utf-8"))
            if (old["test_sha256"] != test_sha256 or old["model_sha256"] != record["model_sha256"]
                    or old["input_split_config_sha256"] != file_sha256(Path(config["_path"]))):
                raise ValueError(f"{report_path}: completed test differs from frozen model or data")
            print(f"{program}: reused completed final test", flush=True)
            return old

    write_json_atomic(state_path, {"program": program, "status": "running",
                                   "model_sha256": record["model_sha256"], "test_sha256": test_sha256})
    bundle = joblib.load(results_root / program / "selected_model.joblib")
    if bundle["program"] != program or bundle["model_name"] != record["selected_model"]:
        raise ValueError(f"{program}: selected model bundle differs from freeze")
    model, preprocessor = bundle["estimator"], bundle["preprocessor"]
    confusion = np.zeros((3, 3), dtype=np.int64)
    by_input = {input_id: np.zeros((3, 3), dtype=np.int64) for input_id in expected}
    seen = set()
    unseen = {"kernel_name": 0, "instruction_site": 0}
    for chunk in pd.read_csv(test_path, dtype="string", keep_default_na=False, chunksize=chunk_size):
        features, labels, ids = prepare_rows(chunk, test_path, program,
                                             set(config["splits"]["test"]["input_numbers"]))
        seen.update(ids)
        for key, count in preprocessor.unseen_counts(features).items():
            unseen[key] += count
        matrix = preprocessor.transform(features, scaled_numeric=bundle["scaled_numeric"])
        predictions = model.predict(matrix)
        confusion += confusion_matrix(labels, predictions, labels=[0, 1, 2])
        row_inputs = chunk["input"].to_numpy()
        for input_id in ids:
            mask = row_inputs == input_id
            by_input[input_id] += confusion_matrix(labels[mask], predictions[mask], labels=[0, 1, 2])
    if seen != expected or int(confusion.sum()) != expected_rows:
        raise ValueError(f"{test_path}: expected {expected_rows} rows and inputs {sorted(expected)}, "
                         f"got {int(confusion.sum())} rows and {sorted(seen)}")
    if not np.array_equal(confusion, sum(by_input.values())):
        raise ValueError(f"{program}: per-input confusion matrices do not sum to overall matrix")
    overall = evaluate_confusion(confusion)
    per_input = {name: evaluate_confusion(by_input[name]) for name in sorted(expected, key=lambda s: int(s.rsplit('_', 1)[1]))}
    report = {
        "program": program, "model": record["selected_model"],
        "test_sha256": test_sha256, "model_sha256": record["model_sha256"],
        "input_split_config_sha256": file_sha256(Path(config["_path"])),
        "validation_macro_f1": record["validation_macro_f1"],
        "test": overall, "per_input": per_input, "unseen_categories": unseen,
        "policy": "frozen model; inputs 16-30; no fit, tune, or reselection",
    }
    write_json_atomic(report_path, report)
    rows = []
    for input_id, metrics in (("all", overall), *per_input.items()):
        row = {"program": program, "input": input_id, "rows": metrics["rows"],
               "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]}
        for label in LABEL_NAMES.values():
            row[f"support_{label}"] = metrics["per_class"][label]["support"]
            row[f"recall_{label}"] = metrics["per_class"][label]["recall"]
        rows.append(row)
    write_csv(directory / "per_input_metrics.csv", rows)
    write_json_atomic(state_path, {"program": program, "status": "complete",
                                   "model_sha256": record["model_sha256"], "test_sha256": test_sha256})
    print(f"{program}: test Macro-F1={overall['macro_f1']:.4f}, rows={overall['rows']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--frozen", type=Path, default=Path("results/classical_baselines/frozen_manifest.json"))
    parser.add_argument("--results-root", type=Path, default=Path("results/classical_baselines"))
    parser.add_argument("--preprocessing-root", type=Path, default=Path("results/classical_preprocessing"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--audit", type=Path, default=Path("results/input_split_audit.json"))
    parser.add_argument("--output-root", type=Path, default=Path("results/classical_test"))
    parser.add_argument("--chunk-size", type=int, default=50000)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    config, frozen = preflight(args.config, args.frozen, args.results_root,
                               args.preprocessing_root, args.split_root)
    config["_path"] = str(args.config)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    reports = {}
    for program in config["programs"]:
        reports[program] = evaluate_program(
            program, frozen["programs"][program], config,
            args.split_root / program / "test.csv", audit, args.results_root,
            args.output_root, args.chunk_size,
        )
    summary = {
        "programs": {program: {"model": report["model"],
                                "validation_macro_f1": report["validation_macro_f1"],
                                "test_macro_f1": report["test"]["macro_f1"],
                                "test_rows": report["test"]["rows"]}
                     for program, report in reports.items()},
        "mean_validation_macro_f1": float(np.mean([r["validation_macro_f1"] for r in reports.values()])),
        "mean_test_macro_f1": float(np.mean([r["test"]["macro_f1"] for r in reports.values()])),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_root / "summary.json", summary)
    print(f"Final test complete for {len(reports)} programs")


if __name__ == "__main__":
    main()
