"""Create and audit fixed input-level Sera-DI splits.

The original dataset is never modified. Output files are filtered copies under
datasets/splits. Test labels are copied for later evaluation but must not be
used for model selection.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


LABELS = {"0", "1", "2"}
IDENTITY_COLUMNS = [
    "input", "kernel_name", "kernel_index", "instID", "regNo", "fip_pos",
    "pcOffset", "fip_tp", "blockID", "blockTID", "inject_result",
]
FAULT_COLUMNS = [
    "kernel_name", "kernel_index", "instID", "regNo", "fip_pos",
    "pcOffset", "fip_tp", "blockID", "blockTID",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dynamic_inputs(program_dir):
    path = program_dir / "inputs_di_count.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        return {row[0] for row in reader if row}


def filter_csv(source, destination, allowed_inputs):
    label_counts = Counter()
    actual_inputs = set()
    exact_rows = set()
    fault_configs = set()
    rows = 0
    with source.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        missing = set(IDENTITY_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{source}: missing columns {sorted(missing)}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["input"] not in allowed_inputs:
                    continue
                label = row["inject_result"].strip()
                if label not in LABELS:
                    raise ValueError(f"{source}: invalid label {label!r}")
                writer.writerow(row)
                rows += 1
                label_counts[label] += 1
                actual_inputs.add(row["input"])
                exact_rows.add(tuple(row[col] for col in IDENTITY_COLUMNS))
                fault_configs.add(tuple(row[col] for col in FAULT_COLUMNS))
    missing_inputs = allowed_inputs - actual_inputs
    if missing_inputs:
        raise ValueError(f"{source}: inputs not found {sorted(missing_inputs)}")
    return {
        "rows": rows,
        "duplicate_record_excess": rows - len(exact_rows),
        "labels": dict(sorted(label_counts.items())),
        "inputs": sorted(actual_inputs),
        "output": str(destination),
        "output_sha256": sha256(destination),
    }, exact_rows, fault_configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--report", type=Path, default=Path("results/input_split_audit.json"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = {
        "config": str(args.config),
        "policy": {
            "grouping_key": "input",
            "train_validation_source": "dataset_train.csv",
            "test_usage": "frozen final evaluation only; no tuning",
            "original_files_modified": False,
        },
        "programs": {},
    }

    for program in config["programs"]:
        program_dir = args.source_root / program
        split_rows = {}
        split_configs = {}
        program_report = {"splits": {}, "overlap": {}}
        all_wanted_inputs = set()

        for split, spec in config["splits"].items():
            wanted = {f"{program}_{number}" for number in spec["input_numbers"]}
            all_wanted_inputs |= wanted
            source = program_dir / spec["source"]
            destination = args.output_root / program / f"{split}.csv"
            summary, exact_rows, fault_configs = filter_csv(source, destination, wanted)
            summary["source"] = str(source)
            summary["source_sha256"] = sha256(source)
            program_report["splits"][split] = summary
            split_rows[split] = exact_rows
            split_configs[split] = fault_configs

        missing_dynamic = all_wanted_inputs - dynamic_inputs(program_dir)
        if missing_dynamic:
            raise ValueError(f"{program}: missing dynamic features for {sorted(missing_dynamic)}")

        pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
        for left, right in pairs:
            key = f"{left}_vs_{right}"
            exact_overlap = len(split_rows[left] & split_rows[right])
            if exact_overlap:
                raise ValueError(f"{program}: {exact_overlap} exact rows cross {key}")
            program_report["overlap"][key] = {
                "shared_inputs": sorted(
                    set(program_report["splits"][left]["inputs"])
                    & set(program_report["splits"][right]["inputs"])
                ),
                "exact_rows": exact_overlap,
                "shared_fault_configs_excluding_input": len(
                    split_configs[left] & split_configs[right]
                ),
            }
        report["programs"][program] = program_report
        counts = {key: value["rows"] for key, value in program_report["splits"].items()}
        print(program, counts)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", args.report)


if __name__ == "__main__":
    main()
