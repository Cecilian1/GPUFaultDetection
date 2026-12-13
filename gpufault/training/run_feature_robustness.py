"""Four input-group folds and independent validation for three feature sets.

This experiment only reads training inputs 1-12 and validation inputs 13-15.
It never loads the frozen final test split or modifies existing baselines.
"""
from __future__ import annotations
from gpufault.io import source_module_path

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from gpufault.data.audit_instruction_mapping import read_instructions, sha256  # noqa: E402
from gpufault.data.classical_features import ClassicalFeaturePreprocessor, load_split  # noqa: E402
from gpufault.data.opcode_features import OpcodeFeaturePreprocessor  # noqa: E402
from gpufault.training.train_classical_baselines import LABEL_NAMES, evaluate, model_specs  # noqa: E402


FOLDS = ((1, 5, 9), (2, 6, 10), (3, 7, 11), (4, 8, 12))
VARIANTS = ("v1", "v1_opcode", "opcode_no_site")
COMPARISONS = (("v1_opcode", "v1"), ("opcode_no_site", "v1_opcode"))
METRICS = ("macro_f1", "balanced_accuracy", "accuracy")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flat_metrics(metrics):
    row = {"rows": metrics["rows"], **{key: metrics[key] for key in METRICS}}
    for label in LABEL_NAMES.values():
        for key in ("precision", "recall", "f1", "support"):
            row[f"{key}_{label}"] = metrics["per_class"][label][key]
    row["confusion_matrix"] = json.dumps(metrics["confusion_matrix"], separators=(",", ":"))
    return row


def processor_for(variant, instruction_mapping):
    if variant == "v1":
        return ClassicalFeaturePreprocessor()
    return OpcodeFeaturePreprocessor(
        instruction_mapping, include_instruction_site=variant == "v1_opcode"
    )


def experiment_signature(identity, stage, fold, variant, model_name, parameters):
    content = {**identity, "stage": stage, "fold": fold, "variant": variant,
               "model": model_name, "parameters": parameters}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def run_program(program, config, split_root, source_root, output_root, historical_root):
    train_path = split_root / program / "train.csv"
    validation_path = split_root / program / "validation.csv"
    instruction_path = source_root / program / "pc_extraction.txt"
    train_x, train_y, train_inputs = load_split(
        train_path, program, set(config["splits"]["train"]["input_numbers"])
    )
    validation_x, validation_y, validation_inputs = load_split(
        validation_path, program, set(config["splits"]["validation"]["input_numbers"])
    )
    train_groups = pd.read_csv(train_path, usecols=["input"], dtype="string")["input"].to_numpy()
    validation_groups = pd.read_csv(validation_path, usecols=["input"], dtype="string")["input"].to_numpy()
    if len(train_groups) != len(train_y) or len(validation_groups) != len(validation_y):
        raise ValueError(f"{program}: input groups do not align with labels")
    if set(train_groups) & set(validation_groups):
        raise ValueError(f"{program}: train and validation inputs overlap")
    if set(train_y) != {0, 1, 2}:
        raise ValueError(f"{program}: training labels do not include all classes")
    mapping = read_instructions(instruction_path)
    directory = output_root / program
    identity = {
        "program": program,
        "train_sha256": sha256(train_path),
        "validation_sha256": sha256(validation_path),
        "instruction_sha256": sha256(instruction_path),
        "config_sha256": sha256(Path(config["_path"])),
        "code_sha256": {name: sha256(source_module_path(name)) for name in
                        ("run_feature_robustness.py", "classical_features.py",
                         "opcode_features.py", "train_classical_baselines.py")},
        "sklearn_version": sklearn.__version__,
        "seed": 42,
        "labels": {str(key): value for key, value in LABEL_NAMES.items()},
        "train_inputs": train_inputs,
        "validation_inputs": validation_inputs,
        "folds": [[f"{program}_{number}" for number in fold] for fold in FOLDS],
        "test_labels_accessed": False,
    }
    write_json(directory / "identity.json", identity)
    records = []
    for stage, fold, fit_x, fit_y, eval_x, eval_y, eval_groups in jobs(
        program, train_x, train_y, train_groups, validation_x, validation_y, validation_groups
    ):
        for variant in VARIANTS:
            processor = processor_for(variant, mapping).fit(fit_x)
            matrix_tree = processor.transform(fit_x)
            matrix_eval_tree = processor.transform(eval_x)
            matrix_svm = processor.transform(fit_x, scaled_numeric=True)
            matrix_eval_svm = processor.transform(eval_x, scaled_numeric=True)
            for model_name, estimator, scaled in model_specs():
                signature = experiment_signature(
                    identity, stage, fold, variant, model_name, estimator.get_params(deep=False)
                )
                record_path = directory / "records" / f"{stage}_{fold}_{variant}_{model_name}.json"
                if record_path.is_file():
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    if record.get("signature") == signature:
                        records.append(record)
                        continue
                x_fit = matrix_svm if scaled else matrix_tree
                x_eval = matrix_eval_svm if scaled else matrix_eval_tree
                start = time.perf_counter()
                estimator.fit(x_fit, fit_y)
                fit_seconds = time.perf_counter() - start
                predictions = estimator.predict(x_eval)
                by_input = {}
                for input_id in sorted(set(eval_groups), key=lambda x: int(x.rsplit("_", 1)[1])):
                    mask = eval_groups == input_id
                    by_input[input_id] = evaluate(eval_y[mask], predictions[mask])
                record = {
                    "signature": signature, "program": program, "stage": stage,
                    "fold": fold, "variant": variant, "model": model_name,
                    "fit_inputs": sorted(set(train_groups if stage == "validation" else
                                             train_groups[~np.isin(train_groups, [f"{program}_{i}" for i in FOLDS[fold-1]])])),
                    "eval_inputs": list(by_input), "fit_rows": len(fit_y),
                    "feature_count": x_fit.shape[1],
                    "categorical_columns": list(getattr(processor, "categorical_columns", ("kernel_name", "instruction_site"))),
                    "feature_names": [str(name) for name in processor.feature_names()],
                    "fit_seconds": fit_seconds,
                    "metrics": evaluate(eval_y, predictions), "per_input": by_input,
                }
                write_json(record_path, record)
                records.append(record)
                print(f"{program} {stage}{fold} {variant} {model_name}: "
                      f"MF1={record['metrics']['macro_f1']:.4f} fit={fit_seconds:.1f}s", flush=True)
    audit_historical(program, records, historical_root, directory)
    return records


def jobs(program, train_x, train_y, train_groups, validation_x, validation_y, validation_groups):
    for fold_number, numbers in enumerate(FOLDS, 1):
        held = {f"{program}_{number}" for number in numbers}
        mask = np.isin(train_groups, list(held))
        if set(train_groups[mask]) != held or set(train_groups[mask]) & set(train_groups[~mask]):
            raise ValueError(f"{program}: invalid fold {fold_number}")
        yield "cv", fold_number, train_x.loc[~mask], train_y[~mask], train_x.loc[mask], train_y[mask], train_groups[mask]
    yield "validation", 0, train_x, train_y, validation_x, validation_y, validation_groups


def audit_historical(program, records, historical_root, directory):
    path = historical_root / program / "validation_metrics.json"
    historical = json.loads(path.read_text(encoding="utf-8"))["models"]
    checks = {}
    for record in records:
        if record["stage"] != "validation" or record["variant"] != "v1":
            continue
        old = historical[record["model"]]
        new = record["metrics"]
        differences = {key: abs(new[key] - old[key]) for key in METRICS}
        matches = max(differences.values()) < 1e-12 and new["confusion_matrix"] == old["confusion_matrix"]
        checks[record["model"]] = {"matches": matches, "absolute_differences": differences}
        if not matches:
            raise ValueError(f"{program} {record['model']}: new v1 validation differs from frozen reference")
    write_json(directory / "historical_v1_audit.json", checks)


def aggregate(records, output_root):
    rows, per_input, pairs = [], [], []
    by_key = {}
    for record in records:
        prefix = {key: record[key] for key in ("program", "stage", "fold", "variant", "model")}
        rows.append({**prefix, "fit_rows": record["fit_rows"],
                     "feature_count": record["feature_count"], "fit_seconds": record["fit_seconds"],
                     **flat_metrics(record["metrics"])})
        for input_id, metrics in record["per_input"].items():
            per_input.append({**prefix, "input": input_id, **flat_metrics(metrics)})
        by_key[(record["program"], record["stage"], record["fold"], record["model"], record["variant"])] = record
    for record in records:
        if record["variant"] not in dict(COMPARISONS):
            continue
        lower_variant = dict(COMPARISONS)[record["variant"]]
        lower = by_key[(record["program"], record["stage"], record["fold"], record["model"], lower_variant)]
        pairs.append({"program": record["program"], "stage": record["stage"], "fold": record["fold"],
                      "model": record["model"], "comparison": f"{record['variant']}-{lower_variant}",
                      **{f"delta_{key}": record["metrics"][key] - lower["metrics"][key] for key in METRICS}})
    write_csv(output_root / "metrics.csv", rows)
    write_csv(output_root / "per_input_metrics.csv", per_input)
    write_csv(output_root / "paired_deltas.csv", pairs)
    summary = []
    for (program, stage, variant, model), group in pd.DataFrame(rows).groupby(["program", "stage", "variant", "model"], sort=False):
        summary.append({"program": program, "stage": stage, "variant": variant, "model": model,
                        "folds": len(group),
                        **{f"mean_{key}": float(group[key].mean()) for key in METRICS},
                        **{f"sd_{key}": float(group[key].std(ddof=1)) if len(group)>1 else None for key in METRICS}})
    write_csv(output_root / "program_summary.csv", summary)
    overall = []
    for (stage, variant, model), group in pd.DataFrame(summary).groupby(["stage", "variant", "model"], sort=False):
        overall.append({"stage": stage, "variant": variant, "model": model, "programs": len(group),
                        **{f"mean_program_{key}": float(group[f"mean_{key}"].mean()) for key in METRICS}})
    write_csv(output_root / "overall_summary.csv", overall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="all")
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--historical-root", type=Path, default=Path("results/current/classical_baselines"))
    parser.add_argument("--output-root", type=Path, default=Path("results/current/robustness_opcode"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["_path"] = str(args.config)
    programs = config["programs"]
    if "lud" in programs:
        raise ValueError("lud is excluded")
    if args.program != "all" and args.program not in programs:
        parser.error(f"Unknown program: {args.program}")
    selected = programs if args.program == "all" else [args.program]
    records = []
    for program in selected:
        records.extend(run_program(program, config, args.split_root, args.source_root,
                                   args.output_root, args.historical_root))
    aggregate(records, args.output_root)
    print(f"Completed {len(records)} fits across {len(selected)} program(s).", flush=True)


if __name__ == "__main__":
    main()
