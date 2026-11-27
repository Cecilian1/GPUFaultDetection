"""Analyze RQ1 on inputs 1-15; never read final test labels."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_instruction_mapping import normalize_offset, read_instructions, sha256

LABELS = {0: "Masked", 1: "SDC", 2: "DUE"}
REQUIRED = ["input", "kernel_name", "pcOffset", "regNo", "fip_pos", "fip_tp", "inject_result"]
SITE = ["kernel_name", "pcOffset"]
CASE_SPECS = {
    "atax": ("atax_1", "atax_8", "atax_kernel1(int,int,float*,float*,float*)", "0x300"),
    "mvt": ("mvt_1", "mvt_6", "mvt_kernel1(int,float*,float*,float*)", "0x170"),
    "2mm": ("2mm_12", "2mm_15", "mm2_kernel1(int,int,int,int,float,float,float*,float*,float*)", "0x470"),
}


def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    proportions = counts / counts.sum(axis=-1, keepdims=True)
    return -(np.where(proportions > 0, proportions * np.log2(np.maximum(proportions, 1e-300)), 0)).sum(axis=-1)


def counts(frame, keys):
    return frame.groupby(keys + ["inject_result"]).size().unstack(fill_value=0).reindex(columns=list(LABELS), fill_value=0)


def load(program, split_root, split, allowed):
    path = split_root / program / f"{split}.csv"
    frame = pd.read_csv(path, usecols=REQUIRED, dtype="string", keep_default_na=False)
    if set(frame["input"]) != allowed or frame[REQUIRED].eq("").any().any():
        raise ValueError(f"{path}: missing inputs or empty values")
    if set(frame["inject_result"]) - {"0", "1", "2"}:
        raise ValueError(f"{path}: invalid labels")
    frame["pcOffset"] = frame["pcOffset"].map(normalize_offset)
    frame["inject_result"] = frame["inject_result"].astype("int8")
    return frame, sha256(path)


def analyze(program, config, split_root, source_root):
    inputs = [f"{program}_{i}" for i in range(1, 16)]
    split_frames, digests = [], {}
    for split in ("train", "validation"):
        allowed = {f"{program}_{i}" for i in config["splits"][split]["input_numbers"]}
        frame, digest = load(program, split_root, split, allowed)
        split_frames.append(frame)
        digests[split] = digest
    frame = pd.concat(split_frames, ignore_index=True)
    if set(frame["input"]) != set(inputs):
        raise ValueError(f"{program}: expected inputs 1-15")
    totals = counts(frame, ["input"]).reindex(inputs)
    total_rates = totals.div(totals.sum(axis=1), axis=0)

    by_site = counts(frame, ["input"] + SITE)
    site_n = by_site.sum(axis=1)
    presence = site_n.reset_index().groupby(SITE)["input"].nunique()
    common_sites = presence[presence == 15].index
    common = by_site.loc[by_site.index.droplevel("input").isin(common_sites)]
    minimum = common.sum(axis=1).groupby(level=SITE).min()
    eligible_sites = minimum[minimum >= 10].index
    eligible = common.loc[common.index.droplevel("input").isin(eligible_sites)]
    weights = eligible.sum(axis=1).groupby(level=SITE).sum()
    if len(weights):
        weights = weights / weights.sum()

    per_input = []
    for input_id in inputs:
        item = {"program": program, "input": input_id, "rows": int(totals.loc[input_id].sum()),
                "entropy_bits": float(entropy(totals.loc[input_id].to_numpy()))}
        if len(eligible):
            site_counts = eligible.xs(input_id, level="input")
            site_rates = site_counts.div(site_counts.sum(axis=1), axis=0)
            adjusted = site_rates.mul(weights, axis=0).sum()
            item["site_adjusted_entropy_bits"] = float(np.dot(entropy(site_counts.to_numpy()), weights))
        else:
            adjusted = None
            item["site_adjusted_entropy_bits"] = None
        for code, name in LABELS.items():
            item[f"count_{name}"] = int(totals.loc[input_id, code])
            item[f"rate_{name}"] = float(total_rates.loc[input_id, code])
            item[f"site_adjusted_rate_{name}"] = float(adjusted[code]) if adjusted is not None else None
        per_input.append(item)

    site_input = []
    for (input_id, kernel, offset), values in eligible.iterrows():
        n = int(values.sum())
        item = {"program": program, "input": input_id, "kernel_name": kernel, "pcOffset": offset,
                "rows": n, "entropy_bits": float(entropy(values.to_numpy()))}
        for code, name in LABELS.items():
            item[f"count_{name}"] = int(values[code])
            item[f"rate_{name}"] = float(values[code] / n)
        site_input.append(item)

    stable, tied = 0, 0
    for site in eligible_sites:
        values = eligible.xs(site, level=SITE).reindex(inputs).to_numpy()
        if np.any((values == values.max(axis=1, keepdims=True)).sum(axis=1) > 1):
            tied += 1
        elif len(set(values.argmax(axis=1))) == 1:
            stable += 1

    contexts = frame.groupby(["kernel_name", "pcOffset", "regNo", "fip_pos", "fip_tp"])["input"].nunique()
    adjusted_sdc = [item["site_adjusted_rate_SDC"] for item in per_input]
    summary = {"program": program, "rows": len(frame), "split_sha256": digests,
               "unique_static_sites": len(presence), "sites_present_all_inputs": len(common_sites),
               "eligible_sites_min_10_per_input": len(eligible_sites),
               "eligible_unique_sites": len(eligible_sites),
               "eligible_rows": int(eligible.sum().sum()),
               "eligible_row_fraction": float(eligible.sum().sum() / len(frame)),
               "stable_majority_sites": stable, "eligible_sites_with_a_tie": tied,
               "stable_majority_fraction_without_ties": stable / (len(eligible_sites) - tied) if len(eligible_sites) > tied else None,
               "fault_settings_present_2plus_inputs": int((contexts >= 2).sum()),
               "fault_settings_present_all_inputs": int((contexts == 15).sum()),
               "sdc_rate_range_percentage_points": float(100 * (total_rates[1].max() - total_rates[1].min())),
               "site_adjusted_sdc_range_percentage_points": float(100 * (max(adjusted_sdc) - min(adjusted_sdc))) if len(eligible) else None}

    mapping = read_instructions(source_root / program / "pc_extraction.txt")
    dynamic = pd.read_csv(source_root / program / "inputs_di_count.csv", dtype="string").set_index("input")
    candidates = []
    for kernel, offset in eligible_sites:
        cell = eligible.xs((kernel, offset), level=SITE).reindex(inputs)
        n = cell.sum(axis=1)
        sdc = cell[1] / n
        low, high = sdc.idxmin(), sdc.idxmax()
        dynamic_col = f"{kernel}-{offset}"
        if dynamic_col in dynamic.columns:
            low_count, high_count = int(dynamic.loc[low, dynamic_col]), int(dynamic.loc[high, dynamic_col])
        else:
            low_count = high_count = None
        candidates.append({"program": program, "kernel_name": kernel, "pcOffset": offset,
                           "opcode": mapping.get((kernel, offset)),
                           "low_input": low, "low_rows": int(n[low]), "low_sdc": float(sdc[low]),
                           "low_dynamic_count": low_count, "high_input": high, "high_rows": int(n[high]),
                           "high_sdc": float(sdc[high]), "high_dynamic_count": high_count,
                           "sdc_gap_percentage_points": float(100 * (sdc[high] - sdc[low]))})
    case = None
    if program in CASE_SPECS:
        first, second, kernel, offset = CASE_SPECS[program]
        selected = frame[(frame["input"].isin([first, second]))
                         & (frame["kernel_name"] == kernel) & (frame["pcOffset"] == offset)].copy()
        group_cols = ["regNo", "fip_pos", "fip_tp"]
        shared_groups = selected.groupby(group_cols)["input"].nunique()
        shared_keys = set(shared_groups[shared_groups == 2].index)
        shared = selected[selected[group_cols].apply(tuple, axis=1).isin(shared_keys)]
        summaries = {}
        for input_id in (first, second):
            rows = selected[selected["input"] == input_id]
            shared_rows = shared[shared["input"] == input_id]
            summaries[input_id] = {
                "site_rows": len(rows),
                "site_labels": {name: int((rows["inject_result"] == code).sum()) for code, name in LABELS.items()},
                "shared_setting_rows": len(shared_rows),
                "shared_setting_labels": {name: int((shared_rows["inject_result"] == code).sum()) for code, name in LABELS.items()},
                "fault_free_dynamic_instruction_count": int(dynamic.loc[input_id, f"{kernel}-{offset}"]),
            }
        case = {"program": program, "kernel_name": kernel, "pcOffset": offset,
                "opcode": mapping[(kernel, offset)], "inputs": summaries,
                "shared_register_bit_direction_groups": len(shared_keys),
                "comparison_note": "same static site and some matching register/bit/direction settings; injection trials and thread/timing are not paired"}
    return summary, per_input, site_input, candidates, case


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"{path}: no rows")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--output-root", type=Path, default=Path("results/input_sensitivity"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "lud" in config["programs"]:
        raise ValueError("lud remains excluded")
    summaries, rates, cells, candidates, cases = [], [], [], [], []
    for program in config["programs"]:
        summary, program_rates, program_cells, program_candidates, case = analyze(program, config, args.split_root, args.source_root)
        summaries.append(summary)
        rates.extend(program_rates)
        cells.extend(program_cells)
        candidates.extend(program_candidates)
        if case is not None:
            cases.append(case)
        print(program, summary["eligible_unique_sites"], summary["eligible_row_fraction"],
              summary["sdc_rate_range_percentage_points"], summary["site_adjusted_sdc_range_percentage_points"])
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "per_input.csv", rates)
    write_csv(args.output_root / "site_input.csv", cells)
    write_csv(args.output_root / "case_candidates.csv", sorted(candidates, key=lambda c: -c["sdc_gap_percentage_points"]))
    (args.output_root / "case_studies.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "source": "frozen training inputs 1-12 and validation inputs 13-15; final test labels not opened",
        "site_key": SITE, "eligibility": "same site in all 15 inputs, at least 10 trials per input",
        "site_adjustment": "weighted mean of per-input site rates; fixed weights are pooled trial proportions of eligible sites",
        "majority_consistency": "same unique most frequent label across 15 inputs; tied sites omitted from denominator",
        "entropy": "Shannon entropy of three-class outcomes in bits; site-adjusted entropy uses fixed pooled site weights",
        "limitations": ["static site is not a paired injection run", "register, bit, direction, thread and timing may still differ",
                        "largest gaps are descriptive and selected after viewing the data", "no causal claim or independent-trial assumption"],
        "programs": summaries}
    (args.output_root / "analysis.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
