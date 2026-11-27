"""Train four three-class baselines per program and select on validation only.

Run from the project root:
    uv run --locked python scripts/train_classical_baselines.py --program 2mm
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.classical_features import LABEL_NAMES, load_split  # noqa: E402


LABELS = tuple(LABEL_NAMES)
SEED = 42
MODEL_ORDER = ("linear_svm", "decision_tree", "random_forest", "adaboost")
CHECKPOINT_VERSION = 1


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, data):
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_signature(program, name, estimator, scaled, train_sha256, validation_sha256, preprocessor_sha256, feature_count):
    identity = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "program": program,
        "model": name,
        "model_class": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "parameters": estimator.get_params(deep=False),
        "scaled_numeric": scaled,
        "train_sha256": train_sha256,
        "validation_sha256": validation_sha256,
        "preprocessor_sha256": preprocessor_sha256,
        "feature_count": feature_count,
        "sklearn_version": sklearn.__version__,
    }
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_checkpoint(path, signature, expected_estimator, x_validation):
    """Return a fitted model and its predictions only for an intact matching run."""
    if not path.is_file():
        return None
    try:
        saved = joblib.load(path)
        model = saved["estimator"]
        predictions = np.asarray(saved["predictions"])
        if (
            saved["signature"] != signature
            or type(model) is not type(expected_estimator)
            or model.get_params(deep=False) != expected_estimator.get_params(deep=False)
            or predictions.shape != (x_validation.shape[0],)
            or not np.isin(predictions, LABELS).all()
            or not np.array_equal(model.predict(x_validation), predictions)
        ):
            return None
        return model, predictions, float(saved["fit_seconds"])
    except (OSError, ValueError, TypeError, KeyError, EOFError, AttributeError):
        return None


def write_joblib_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        joblib.dump(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, signature, estimator, predictions, fit_seconds):
    write_joblib_atomic(path, {
        "signature": signature,
        "estimator": estimator,
        "predictions": predictions,
        "fit_seconds": fit_seconds,
    })


def model_specs():
    """Fixed first-pass settings; no test-driven or validation grid search."""
    return (
        ("linear_svm", LinearSVC(C=1.0, dual=False, class_weight="balanced", max_iter=10000, random_state=SEED), True),
        ("decision_tree", DecisionTreeClassifier(min_samples_leaf=5, class_weight="balanced", random_state=SEED), False),
        ("random_forest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=4, random_state=SEED), False),
        ("adaboost", AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED), False),
    )


def evaluate(y_true, y_pred):
    """Use the same fixed three-label denominator for every model and input."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    result = {
        "rows": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "per_class": {
            LABEL_NAMES[label]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }
    return result


def evaluate_confusion(matrix):
    """Compute the same fixed-label metrics from accumulated 3x3 counts."""
    counts = np.asarray(matrix, dtype=np.int64)
    if counts.shape != (3, 3) or (counts < 0).any() or counts.sum() == 0:
        raise ValueError("Expected a nonempty nonnegative 3x3 confusion matrix")
    supports = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    correct = counts.diagonal()
    recall = np.divide(correct, supports, out=np.zeros(3, dtype=float), where=supports != 0)
    precision = np.divide(correct, predicted, out=np.zeros(3, dtype=float), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(3, dtype=float), where=precision + recall != 0)
    return {
        "rows": int(counts.sum()),
        "accuracy": float(correct.sum() / counts.sum()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "per_class": {
            LABEL_NAMES[label]: {"precision": float(precision[label]),
                                 "recall": float(recall[label]),
                                 "f1": float(f1[label]),
                                 "support": int(supports[label])}
            for label in LABELS
        },
        "confusion_matrix": counts.tolist(),
    }


def metrics_row(program, model, metrics, *, input_id="all"):
    row = {
        "program": program,
        "model": model,
        "input": input_id,
        "rows": metrics["rows"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }
    for label_name in LABEL_NAMES.values():
        row[f"recall_{label_name}"] = metrics["per_class"][label_name]["recall"]
        row[f"f1_{label_name}"] = metrics["per_class"][label_name]["f1"]
    return row


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_preprocessor(program, train_path, validation_path, preprocessing_root):
    directory = preprocessing_root / program
    audit_path = directory / "audit.json"
    manifest_path = directory / "feature_manifest.json"
    model_path = directory / "preprocessor.joblib"
    for path in (audit_path, manifest_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run prepare_classical_features.py first")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if audit["program"] != program or audit["fit_on"] != "train only" or audit["test_accessed"]:
        raise ValueError(f"{audit_path}: incompatible preprocessing audit")
    if manifest["program"] != program or manifest["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"{manifest_path}: program or scikit-learn version changed; rerun preprocessing")
    for split_name, path in (("train", train_path), ("validation", validation_path)):
        if audit[split_name]["sha256"] != file_sha256(path):
            raise ValueError(f"{path}: data changed since preprocessing; rerun prepare_classical_features.py")
    preprocessor = joblib.load(model_path)
    if list(preprocessor.feature_names()) != manifest["feature_names"]:
        raise ValueError(f"{model_path}: feature names differ from the manifest")
    return preprocessor, file_sha256(model_path), audit


def train_program(program, split_root, preprocessing_root, output_root, split_config):
    train_path = split_root / program / "train.csv"
    validation_path = split_root / program / "validation.csv"
    preprocessor, preprocessor_sha256, audit = checked_preprocessor(
        program, train_path, validation_path, preprocessing_root
    )
    train_features, y_train, train_inputs = load_split(
        train_path, program, set(split_config["train"]["input_numbers"])
    )
    validation_features, y_validation, validation_inputs = load_split(
        validation_path, program, set(split_config["validation"]["input_numbers"])
    )
    if set(y_train) != set(LABELS):
        raise ValueError(f"{program}: all three classes must occur in training data")
    if len(y_train) != audit["train"]["rows"] or len(y_validation) != audit["validation"]["rows"]:
        raise ValueError(f"{program}: row count differs from preprocessing audit")

    x_train_tree = preprocessor.transform(train_features)
    x_validation_tree = preprocessor.transform(validation_features)
    x_train_svm = preprocessor.transform(train_features, scaled_numeric=True)
    x_validation_svm = preprocessor.transform(validation_features, scaled_numeric=True)
    if x_train_tree.shape[1] != audit["feature_count"] or x_validation_tree.shape[1] != audit["feature_count"]:
        raise ValueError(f"{program}: feature count differs from preprocessing audit")

    # Re-read only the input column to preserve each validation row's group ID.
    validation_row_inputs = pd.read_csv(validation_path, usecols=["input"], dtype="string")["input"].to_numpy()
    if len(validation_row_inputs) != len(y_validation):
        raise ValueError(f"{validation_path}: input IDs are not aligned with validation labels")

    output = output_root / program
    output.mkdir(parents=True, exist_ok=True)
    specs = model_specs()
    signatures = {
        name: checkpoint_signature(
            program, name, estimator, scaled,
            audit["train"]["sha256"], audit["validation"]["sha256"],
            preprocessor_sha256, x_train_tree.shape[1],
        )
        for name, estimator, scaled in specs
    }
    run_identity = hashlib.sha256(
        json.dumps(signatures, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_state_path = output / "run_state.json"
    run_state = {
        "program": program,
        "status": "running",
        "run_identity": run_identity,
        "completed_models": [],
    }
    write_json_atomic(run_state_path, run_state)
    metrics = {}
    summary_rows = []
    per_input_rows = []
    prediction_columns = {"input": validation_row_inputs, "true_label": y_validation}
    restored_models = []
    best_name = None
    best_model = None
    best_scaled = False
    best_score = -1.0

    for name, estimator, scaled in specs:
        x_train = x_train_svm if scaled else x_train_tree
        x_validation = x_validation_svm if scaled else x_validation_tree
        checkpoint_path = output / "checkpoints" / f"{name}.joblib"
        restored = load_checkpoint(checkpoint_path, signatures[name], estimator, x_validation)
        if restored is None:
            start = time.perf_counter()
            estimator.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
            predictions = estimator.predict(x_validation)
            save_checkpoint(checkpoint_path, signatures[name], estimator, predictions, fit_seconds)
            status = "trained"
        else:
            estimator, predictions, fit_seconds = restored
            restored_models.append(name)
            status = "restored"
        result = evaluate(y_validation, predictions)
        result["fit_seconds"] = fit_seconds
        result["parameters"] = estimator.get_params(deep=False)
        metrics[name] = result
        summary_rows.append(metrics_row(program, name, result))
        prediction_columns[f"pred_{name}"] = predictions
        for input_id in validation_inputs:
            mask = validation_row_inputs == input_id
            per_input_rows.append(metrics_row(
                program, name, evaluate(y_validation[mask], predictions[mask]), input_id=input_id
            ))
        # Stable tie-break: first model in MODEL_ORDER wins.
        if result["macro_f1"] > best_score:
            best_name, best_model, best_scaled, best_score = name, estimator, scaled, result["macro_f1"]
        run_state["completed_models"].append(name)
        write_json_atomic(run_state_path, run_state)
        print(f"{program} {name}: {status}, macro_f1={result['macro_f1']:.4f}, fit={fit_seconds:.1f}s", flush=True)

    selected = {
        "program": program,
        "model_name": best_name,
        "estimator": best_model,
        "preprocessor": preprocessor,
        "scaled_numeric": best_scaled,
        "label_names": LABEL_NAMES,
    }
    write_joblib_atomic(output / "selected_model.joblib", selected)
    report = {
        "program": program,
        "policy": "train inputs only for fitting; pooled validation macro-F1 for selection; test not accessed",
        "selection_metric": "pooled_validation_macro_f1",
        "tie_break_order": list(MODEL_ORDER),
        "selected_model": best_name,
        "selected_macro_f1": best_score,
        "train_inputs": train_inputs,
        "validation_inputs": validation_inputs,
        "train_rows": len(y_train),
        "validation_rows": len(y_validation),
        "feature_count": x_train_tree.shape[1],
        "train_sha256": file_sha256(train_path),
        "validation_sha256": file_sha256(validation_path),
        "preprocessor_sha256": preprocessor_sha256,
        "sklearn_version": sklearn.__version__,
        "checkpoint_version": CHECKPOINT_VERSION,
        "restored_models": restored_models,
        "models": metrics,
    }
    (output / "validation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output / "validation_metrics.csv", summary_rows)
    write_csv(output / "per_input_metrics.csv", per_input_rows)
    pd.DataFrame(prediction_columns).to_csv(output / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    run_state["status"] = "complete"
    run_state["selected_model"] = best_name
    write_json_atomic(run_state_path, run_state)
    return {"selected_model": best_name, "macro_f1": best_score, "train_rows": len(y_train), "validation_rows": len(y_validation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="2mm", help="Program in input_split.json, or all")
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--preprocessing-root", type=Path, default=Path("results/classical_preprocessing"))
    parser.add_argument("--output-root", type=Path, default=Path("results/classical_baselines"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    programs = config["programs"]
    if "lud" in programs:
        raise ValueError("lud is excluded until new fault-injection labels are audited")
    if args.program != "all" and args.program not in programs:
        parser.error(f"unknown program {args.program!r}; choose one of {programs}")
    selected_programs = programs if args.program == "all" else [args.program]
    summary = {}
    for program in selected_programs:
        summary[program] = train_program(
            program, args.split_root, args.preprocessing_root, args.output_root, config["splits"]
        )
    (args.output_root / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved validation results for {len(summary)} program(s) to {args.output_root}")


if __name__ == "__main__":
    main()
