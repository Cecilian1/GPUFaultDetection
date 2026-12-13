"""Audit Sera-DI CSVs and summarize real injection outcomes by input.

No model training, label remapping or changes to the upstream data.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

LABELS = {"0": "Masked", "1": "SDC", "2": "DUE"}
REQUIRED = {"input", "inject_result", "kernel_name", "kernel_index", "pcOffset",
            "instID", "regNo", "fip_pos", "fip_tp", "blockID", "blockTID"}
CONFIG = sorted(REQUIRED - {"inject_result"})


def wilson(k, n):
    if n == 0:
        raise ValueError("Empty sample")
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def analyze(folder, include_final_test=False):
    summaries, audit, input_sets, record_sets = [], {}, {}, {}
    for path in sorted(folder.glob("dataset*.csv")):
        if not include_final_test and path.name != 'dataset_train.csv':
            continue
        groups = defaultdict(Counter)
        seen, configs, labels_by_config = Counter(), Counter(), defaultdict(set)
        invalid, missing_values, total = Counter(), Counter(), 0
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = REQUIRED - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            for row in reader:
                total += 1
                for key in REQUIRED:
                    if not row[key].strip():
                        missing_values[key] += 1
                label = row["inject_result"].strip()
                if label not in LABELS:
                    invalid[label] += 1
                else:
                    groups[row["input"]][label] += 1
                config = tuple(row[k] for k in CONFIG)
                configs[config] += 1
                labels_by_config[config].add(label)
                seen[config + (label,)] += 1
        input_sets[path.name] = {key for key in groups}
        record_sets[path.name] = set(seen)
        audit[path.name] = {
            "rows": total, "inputs": sorted(input_sets[path.name]),
            "invalid_labels": dict(invalid), "missing_values": dict(missing_values),
            "duplicate_record_excess": sum(v - 1 for v in seen.values()),
            "repeated_config_excess": sum(v - 1 for v in configs.values()),
            "configs_with_conflicting_labels": sum(len(v) > 1 for v in labels_by_config.values()),
        }
        for input_id, counts in sorted(groups.items()):
            n = sum(counts.values())
            for label, name in LABELS.items():
                lo, hi = wilson(counts[label], n)
                summaries.append({"program": folder.name, "file": path.name, "input": input_id,
                                  "label": name, "count": counts[label], "total": n,
                                  "proportion": counts[label] / n, "ci95_low": lo, "ci95_high": hi})
    overlaps = {}
    for a, b in combinations(input_sets, 2):
        overlaps[f"{a} vs {b}"] = {"shared_inputs": sorted(input_sets[a] & input_sets[b]),
                                  "shared_records": len(record_sets[a] & record_sets[b])}
    return summaries, {"files": audit, "overlaps": overlaps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--out", type=Path, default=Path("results/current/data_audit"))
    parser.add_argument('--include-final-test', action='store_true')
    args = parser.parse_args()
    folders = sorted({p.parent for p in args.root.rglob("dataset_train.csv")})
    if not folders:
        parser.error("No dataset_train.csv found; download and extract Sera-DI first.")
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, audits = [], {}
    for folder in folders:
        rows, audit = analyze(folder, args.include_final_test)
        all_rows.extend(rows)
        audits[str(folder)] = audit
        print(folder.name, sum(v["rows"] for v in audit["files"].values()), "rows")
    with (args.out / "label_distribution.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (args.out / "audit.json").write_text(json.dumps(audits, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
