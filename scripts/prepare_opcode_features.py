"""Fit separate opcode-augmented preprocessors on inputs 1-12 only.

Outputs are versioned separately from the frozen classical baseline. This step
does not train models, open test labels, or reproduce G-SEPM propagation features.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_instruction_mapping import read_instructions, sha256
from scripts.classical_features import LABEL_NAMES, NUMERIC_COLUMNS, load_split
from scripts.opcode_features import ALL_CATEGORICAL_COLUMNS, OpcodeFeaturePreprocessor


def prepare(program, split_root, source_root, output_root, splits):
    train_path = split_root / program / "train.csv"
    validation_path = split_root / program / "validation.csv"
    train_features, train_y, train_inputs = load_split(train_path, program, set(splits["train"]["input_numbers"]))
    val_features, val_y, val_inputs = load_split(validation_path, program, set(splits["validation"]["input_numbers"]))
    instruction_path = source_root / program / "pc_extraction.txt"
    processor = OpcodeFeaturePreprocessor(read_instructions(instruction_path)).fit(train_features)
    shapes = [processor.transform(features, scaled_numeric=scaled).shape
              for features in (train_features, val_features) for scaled in (False, True)]
    if len(set(width for _, width in shapes)) != 1:
        raise ValueError(f"{program}: inconsistent transformed feature width")
    output = output_root / program
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(processor, output / "preprocessor.joblib")
    manifest = {
        "program": program,
        "feature_version": "opcode_v2",
        "baseline": "Available-field baseline plus opcode and opcode family extracted from pc_extraction.txt; not complete G-SEPM",
        "feature_names": [str(name) for name in processor.feature_names()],
        "categorical_source_columns": list(ALL_CATEGORICAL_COLUMNS),
        "numeric_columns": list(NUMERIC_COLUMNS),
        "feature_order": "one-hot categorical columns, followed by numeric columns",
        "instruction_file": str(instruction_path),
        "instruction_file_sha256": sha256(instruction_path),
        "opcode_definition": "first SASS mnemonic after optional predicate; family is text before first dot",
        "excluded_from_features": ["input", "inject_result"],
        "labels": {str(k): v for k, v in LABEL_NAMES.items()},
        "sklearn_version": sklearn.__version__,
    }
    (output / "feature_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = {
        "program": program, "fit_on": "train only", "test_accessed": False,
        "feature_count": len(manifest["feature_names"]),
        "train": {"path": str(train_path), "sha256": sha256(train_path),
                  "rows": len(train_y), "inputs": train_inputs, "matrix_shape": list(shapes[0])},
        "validation": {"path": str(validation_path), "sha256": sha256(validation_path),
                       "rows": len(val_y), "inputs": val_inputs, "matrix_shape": list(shapes[2]),
                       "unseen_categories": processor.unseen_counts(val_features)},
    }
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"feature_count": audit["feature_count"], "train_rows": len(train_y),
            "validation_rows": len(val_y), "unseen_validation": audit["validation"]["unseen_categories"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", default="all")
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("results/classical_preprocessing_opcode_v2"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    programs = config["programs"]
    if "lud" in programs:
        raise ValueError("lud remains excluded")
    if args.program != "all" and args.program not in programs:
        parser.error(f"Unknown program {args.program!r}")
    summary = {}
    for program in (programs if args.program == "all" else [args.program]):
        summary[program] = prepare(program, args.split_root, args.source_root, args.output_root, config["splits"])
        print(program, summary[program])
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
