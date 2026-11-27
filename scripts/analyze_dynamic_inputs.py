"""Relate fault-free instruction counts to outcomes on inputs 1-15 only.

Kernel-level columns are retained as unverified raw values. Nonzero static
instruction sites are a coverage proxy, not observed branch paths.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_instruction_mapping import normalize_offset, read_instructions, sha256  # noqa: E402


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def spearman(x, y):
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 4 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return None
    return float(frame["x"].rank().corr(frame["y"].rank()))


def read_dynamic(program, path, instruction_path, expected_inputs):
    source = pd.read_csv(path, dtype="string", keep_default_na=False)
    if source["input"].duplicated().any():
        raise ValueError(f"{path}: duplicate input IDs")
    source = source.set_index("input")
    missing = set(expected_inputs) - set(source.index)
    if missing:
        raise ValueError(f"{path}: missing inputs {sorted(missing)}")
    source = source.loc[expected_inputs]
    site_columns = [name for name in source if "-0x" in name]
    kernel_columns = [name for name in source if name not in site_columns]
    mapping = read_instructions(instruction_path)
    site_keys = {}
    for column in site_columns:
        kernel, offset = column.rsplit("-", 1)
        key = (kernel, normalize_offset(offset))
        if key in site_keys.values() or key not in mapping:
            raise ValueError(f"{path}: ambiguous or unmapped dynamic site {column}")
        site_keys[column] = key
    if set(site_keys.values()) != set(mapping):
        raise ValueError(f"{path}: dynamic count columns differ from instruction mapping")
    if {kernel for kernel, _ in mapping} != set(kernel_columns):
        raise ValueError(f"{path}: kernel columns differ from instruction mapping")
    values = source.apply(pd.to_numeric, errors="raise")
    if values.isna().any().any() or (values < 0).any().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: invalid dynamic count")
    if not ((values % 1) == 0).all().all():
        raise ValueError(f"{path}: noninteger dynamic count")
    return values.astype("int64"), site_keys, kernel_columns, len(pd.read_csv(path, usecols=["input"]))


def kernel_index_check(program, split_root, expected_inputs):
    frames = []
    digests = {}
    for split in ("train", "validation"):
        path = split_root / program / f"{split}.csv"
        digests[split] = sha256(path)
        frames.append(pd.read_csv(path, usecols=["input", "kernel_name", "kernel_index"], dtype="string"))
    frame = pd.concat(frames, ignore_index=True)
    if set(frame["input"]) != set(expected_inputs):
        raise ValueError(f"{program}: unexpected fault-data inputs")
    frame["kernel_index"] = pd.to_numeric(frame["kernel_index"], errors="raise")
    if (frame["kernel_index"] < 0).any():
        raise ValueError(f"{program}: negative kernel_index")
    stats = frame.groupby(["input", "kernel_name"])["kernel_index"].agg(["min", "max", "nunique"])
    return stats, digests


def analyze_program(program, source_root, split_root, rates, eligible_sites, cases):
    expected = [f"{program}_{i}" for i in range(1, 16)]
    instruction_path = source_root / program / "pc_extraction.txt"
    dynamic_path = source_root / program / "inputs_di_count.csv"
    values, site_keys, kernel_columns, source_rows = read_dynamic(
        program, dynamic_path, instruction_path, expected
    )
    index_stats, split_digests = kernel_index_check(program, split_root, expected)
    site_counts = values[list(site_keys)]
    selected_rates = rates[rates["program"] == program].set_index("input").loc[expected]
    if len(selected_rates) != 15:
        raise ValueError(f"{program}: outcome rates do not cover inputs 1-15")
    input_rows, kernel_rows, pairs, correlations, site_rows, case_rows = [], [], [], [], [], []
    active = {}
    for input_id in expected:
        row = site_counts.loc[input_id]
        active[input_id] = {site_keys[column] for column in site_keys if row[column] > 0}
        total = int(row.sum())
        item = {
            "program": program, "input": input_id,
            "dynamic_instruction_total": total,
            "executed_static_sites": len(active[input_id]),
            "all_static_sites": len(site_keys),
            "static_site_coverage": len(active[input_id]) / len(site_keys),
            "active_kernels_by_site_count": sum(any(key[0] == kernel for key in active[input_id]) for kernel in kernel_columns),
        }
        for label in ("Masked", "SDC", "DUE"):
            item[f"rate_{label}"] = float(selected_rates.loc[input_id, f"rate_{label}"])
            adjusted = selected_rates.loc[input_id, f"site_adjusted_rate_{label}"]
            item[f"site_adjusted_rate_{label}"] = None if pd.isna(adjusted) else float(adjusted)
        input_rows.append(item)
        for kernel in kernel_columns:
            kernel_sites = [column for column, key in site_keys.items() if key[0] == kernel]
            key = (input_id, kernel)
            has_injected = key in index_stats.index
            item_kernel = {
                "program": program, "input": input_id, "kernel_name": kernel,
                "dynamic_instruction_total": int(row[kernel_sites].sum()),
                "executed_static_sites": int((row[kernel_sites] > 0).sum()),
                "kernel_column_raw_unverified": int(values.loc[input_id, kernel]),
                "observed_in_fault_records": has_injected,
                "observed_kernel_index_min": int(index_stats.loc[key, "min"]) if has_injected else None,
                "observed_kernel_index_max": int(index_stats.loc[key, "max"]) if has_injected else None,
                "observed_kernel_index_distinct": int(index_stats.loc[key, "nunique"]) if has_injected else None,
            }
            kernel_rows.append(item_kernel)
    for left, right in itertools.combinations(expected, 2):
        union = active[left] | active[right]
        pairs.append({"program": program, "input_a": left, "input_b": right,
                      "shared_executed_sites": len(active[left] & active[right]),
                      "union_executed_sites": len(union),
                      "jaccard_static_site_coverage": len(active[left] & active[right]) / len(union) if union else None})
    input_frame = pd.DataFrame(input_rows)
    for feature in ("dynamic_instruction_total", "executed_static_sites", "static_site_coverage"):
        for label in ("Masked", "SDC", "DUE"):
            for target in (f"rate_{label}", f"site_adjusted_rate_{label}"):
                correlations.append({"program": program, "feature": feature, "outcome": target,
                                     "inputs": 15,
                                     "spearman_descriptive": spearman(input_frame[feature], input_frame[target])})
    selected_sites = eligible_sites[eligible_sites["program"] == program]
    for row in selected_sites.itertuples(index=False):
        key = (row.kernel_name, normalize_offset(row.pcOffset))
        column = next((name for name, found in site_keys.items() if found == key), None)
        if column is None:
            raise ValueError(f"{program}: eligible fault site has no dynamic count {key}")
        site_rows.append({"program": program, "input": row.input, "kernel_name": row.kernel_name,
                          "pcOffset": key[1], "dynamic_instruction_count": int(values.loc[row.input, column]),
                          "fault_trial_rows": int(row.rows),
                          "rate_Masked": row.rate_Masked, "rate_SDC": row.rate_SDC, "rate_DUE": row.rate_DUE})
    for case in cases:
        if case["program"] != program:
            continue
        key = (case["kernel_name"], normalize_offset(case["pcOffset"]))
        column = next(name for name, found in site_keys.items() if found == key)
        for input_id, original in case["inputs"].items():
            item = input_frame.set_index("input").loc[input_id]
            case_rows.append({"program": program, "kernel_name": key[0], "pcOffset": key[1],
                              "opcode": case["opcode"], "input": input_id,
                              "dynamic_instruction_count_at_site": int(values.loc[input_id, column]),
                              "dynamic_instruction_total": int(item["dynamic_instruction_total"]),
                              "executed_static_sites": int(item["executed_static_sites"]),
                              "rate_Masked": item["rate_Masked"], "rate_SDC": item["rate_SDC"],
                              "rate_DUE": item["rate_DUE"],
                              "site_fault_label_counts": json.dumps(original["site_labels"], ensure_ascii=False),
                              "shared_setting_label_counts": json.dumps(original["shared_setting_labels"], ensure_ascii=False)})
    kernel_crosscheck = []
    for input_id in expected:
        raw_sum = int(values.loc[input_id, kernel_columns].sum())
        observed_max_plus_one = int(index_stats.xs(input_id, level="input")["max"].max()) + 1
        kernel_crosscheck.append({"input": input_id, "kernel_raw_sum": raw_sum,
                                  "observed_max_kernel_index_plus_one": observed_max_plus_one,
                                  "equal": raw_sum == observed_max_plus_one})
    audit = {"program": program, "source_dynamic_rows": source_rows, "selected_inputs": expected,
             "dynamic_sha256": sha256(dynamic_path), "instruction_sha256": sha256(instruction_path),
             "split_sha256": split_digests, "mapped_static_sites": len(site_keys),
             "kernel_columns": len(kernel_columns), "all_counts_nonnegative_integer": True,
             "kernel_column_crosscheck": kernel_crosscheck,
             "kernel_column_interpretation": "unverified; raw values cross-checked against observed kernel_index ranges only",
             "coverage_interpretation": "nonzero static instruction sites, not branch or path coverage"}
    return input_rows, kernel_rows, pairs, correlations, site_rows, case_rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--sensitivity-root", type=Path, default=Path("results/input_sensitivity"))
    parser.add_argument("--output-root", type=Path, default=Path("results/dynamic_input_analysis"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "lud" in config["programs"]:
        raise ValueError("lud is excluded")
    prior = json.loads((args.sensitivity_root / "analysis.json").read_text(encoding="utf-8"))
    prior_hashes = {row["program"]: row["split_sha256"] for row in prior["programs"]}
    rates = pd.read_csv(args.sensitivity_root / "per_input.csv")
    eligible_sites = pd.read_csv(args.sensitivity_root / "site_input.csv")
    cases = json.loads((args.sensitivity_root / "case_studies.json").read_text(encoding="utf-8"))
    groups = [[] for _ in range(6)]
    audits = []
    for program in config["programs"]:
        result = analyze_program(program, args.source_root, args.split_root, rates, eligible_sites, cases)
        if result[-1]["split_sha256"] != prior_hashes[program]:
            raise ValueError(f"{program}: split differs from prior input-sensitivity analysis")
        for destination, part in zip(groups, result[:-1]):
            destination.extend(part)
        audits.append(result[-1])
        print(f"{program}: {result[-1]['mapped_static_sites']} mapped static sites", flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("per_input.csv", "per_kernel.csv", "coverage_pairs.csv",
                           "descriptive_correlations.csv", "eligible_site_input.csv", "case_comparisons.csv"), groups):
        write_csv(args.output_root / name, rows)
    write_json(args.output_root / "audit.json", {
        "config_sha256": sha256(args.config),
        "sensitivity_source_sha256": {name: sha256(args.sensitivity_root / name) for name in
                                      ("analysis.json", "per_input.csv", "site_input.csv", "case_studies.json")},
        "programs": audits, "test_labels_accessed": False,
        "limitations": ["fault trials at a common site are not paired across inputs",
                        "kernel-level raw columns are not confirmed invocation counts",
                        "nonzero static-site coverage does not recover executed control-flow edges",
                        "correlations across 15 inputs are descriptive and not causal"],
    })


if __name__ == "__main__":
    main()
