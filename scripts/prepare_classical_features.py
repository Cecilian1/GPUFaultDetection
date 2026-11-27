"""Fit 11 independent classical-feature preprocessors without opening test data.

Run from the project root with:
    uv run python scripts/prepare_classical_features.py --program all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn

# Keep the serialized class importable as scripts.classical_features when the
# preprocessor is loaded from the project root or a future training script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.classical_features import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    LABEL_NAMES,
    NUMERIC_COLUMNS,
    ClassicalFeaturePreprocessor,
    load_split,
)


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_counts(labels):
    counts = Counter(int(label) for label in labels)
    return {LABEL_NAMES[label]: counts[label] for label in LABEL_NAMES}


def prepare_program(program, split_root, output_root, split_config):
    train_numbers = set(split_config["train"]["input_numbers"])
    validation_numbers = set(split_config["validation"]["input_numbers"])
    if not train_numbers or not validation_numbers or train_numbers & validation_numbers:
        raise ValueError("Train and validation input groups must be nonempty and disjoint")

    train_path = split_root / program / "train.csv"
    validation_path = split_root / program / "validation.csv"
    train_features, train_labels, train_inputs = load_split(train_path, program, train_numbers)
    validation_features, validation_labels, validation_inputs = load_split(
        validation_path, program, validation_numbers
    )

    preprocessor = ClassicalFeaturePreprocessor().fit(train_features)
    train_tree = preprocessor.transform(train_features)
    validation_tree = preprocessor.transform(validation_features)
    train_svm = preprocessor.transform(train_features, scaled_numeric=True)
    validation_svm = preprocessor.transform(validation_features, scaled_numeric=True)
    matrices = (train_tree, validation_tree, train_svm, validation_svm)
    widths = {matrix.shape[1] for matrix in matrices}
    if len(widths) != 1 or any(not np.isfinite(matrix.data).all() for matrix in matrices):
        raise ValueError(f"{program}: inconsistent or non-finite transformed features")

    directory = output_root / program
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, directory / "preprocessor.joblib")
    manifest = {
        "program": program,
        "baseline": "Sera-DI available-field classical baseline inspired by G-SEPM; not full G-SEPM features",
        "feature_names": [str(name) for name in preprocessor.feature_names()],
        "categorical_source_columns": list(CATEGORICAL_COLUMNS),
        "numeric_columns": list(NUMERIC_COLUMNS),
        "feature_order": "one-hot categorical columns, followed by numeric columns",
        "tree_transform": "transform(features, scaled_numeric=False)",
        "svm_transform": "transform(features, scaled_numeric=True)",
        "flip_0_to_1": {"01": 1, "10": 0},
        "instID_semantics": "injection record instruction ID; not G-SEPM inst_num",
        "excluded_from_features": ["input", "inject_result"],
        "labels": {str(key): value for key, value in LABEL_NAMES.items()},
        "sklearn_version": sklearn.__version__,
    }
    (directory / "feature_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    audit = {
        "program": program,
        "fit_on": "train only",
        "test_accessed": False,
        "feature_count": len(manifest["feature_names"]),
        "train": {
            "path": str(train_path),
            "sha256": file_sha256(train_path),
            "rows": len(train_labels),
            "inputs": train_inputs,
            "labels": label_counts(train_labels),
            "matrix_shape": list(train_tree.shape),
        },
        "validation": {
            "path": str(validation_path),
            "sha256": file_sha256(validation_path),
            "rows": len(validation_labels),
            "inputs": validation_inputs,
            "labels": label_counts(validation_labels),
            "matrix_shape": list(validation_tree.shape),
            "unseen_categories": preprocessor.unseen_counts(validation_features),
        },
    }
    (directory / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="all", help="Program in input_split.json, or all")
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--output-root", type=Path, default=Path("results/classical_preprocessing"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    programs = config["programs"]
    if "lud" in programs:
        raise ValueError("lud must remain excluded until its labels are recollected and audited")
    if args.program != "all" and args.program not in programs:
        parser.error(f"unknown program {args.program!r}; choose one of {programs}")
    selected = programs if args.program == "all" else [args.program]
    summary = {}
    for program in selected:
        audit = prepare_program(program, args.split_root, args.output_root, config["splits"])
        summary[program] = {
            "train_rows": audit["train"]["rows"],
            "validation_rows": audit["validation"]["rows"],
            "features": audit["feature_count"],
            "unseen_validation_sites": audit["validation"]["unseen_categories"]["instruction_site"],
        }
        print(f"{program}: {summary[program]}")
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
