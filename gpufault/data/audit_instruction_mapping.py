"""Audit whether released disassembly identifies each training/validation fault site.

This is read-only with respect to the released data. It deliberately does not
assign a meaning to the numeric third column in pc_extraction.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd


INSTRUCTION = re.compile(r"^(0x[0-9a-fA-F]+)\t([^\t]+)(?:\t.*)?$")
OPCODE = re.compile(r"^(?:@!?[A-Za-z][\w.]*\s+)?([A-Za-z][\w.]*)\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_offset(value: str) -> str:
    return f"0x{int(str(value).strip(), 16):x}"


def read_instructions(path: Path) -> dict[tuple[str, str], str]:
    """Use the full kernel name and offset; reject ambiguous instruction text."""
    mapping: dict[tuple[str, str], str] = {}
    kernel = None
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.strip()
            if line.startswith("kernel_name:"):
                kernel = line.removeprefix("kernel_name:").strip()
                if not kernel:
                    raise ValueError(f"{path}:{number}: empty kernel name")
                continue
            if not line:
                continue
            match = INSTRUCTION.match(line)
            if not match or kernel is None:
                raise ValueError(f"{path}:{number}: unexpected instruction line {line[:100]!r}")
            opcode_match = OPCODE.match(match.group(2).strip())
            if not opcode_match:
                raise ValueError(f"{path}:{number}: cannot parse opcode {match.group(2)!r}")
            key = (kernel, normalize_offset(match.group(1)))
            opcode = opcode_match.group(1).upper()
            if key in mapping and mapping[key] != opcode:
                raise ValueError(f"{path}:{number}: conflicting opcode at {key}")
            mapping[key] = opcode
    return mapping


def audit_program(program: str, source_root: Path, split_root: Path) -> dict:
    instruction_file = source_root / program / "pc_extraction.txt"
    mapping = read_instructions(instruction_file)
    splits = {}
    for split in ("train", "validation"):
        path = split_root / program / f"{split}.csv"
        frame = pd.read_csv(path, usecols=["kernel_name", "pcOffset"], dtype="string")
        sites = list(zip(frame["kernel_name"].str.strip(), frame["pcOffset"].map(normalize_offset)))
        mapped = [mapping.get(site) for site in sites]
        missing = Counter(site for site, opcode in zip(sites, mapped) if opcode is None)
        splits[split] = {
            "rows": len(sites),
            "matched_rows": len(sites) - sum(missing.values()),
            "matched_fraction": (len(sites) - sum(missing.values())) / len(sites),
            "unique_sites": len(set(sites)),
            "missing_unique_sites": len(missing),
            "missing_examples": [
                {"kernel_name": k[0], "pcOffset": k[1], "rows": n}
                for k, n in missing.most_common(5)
            ],
            "opcode_counts": dict(Counter(opcode for opcode in mapped if opcode is not None).most_common()),
            "sha256": sha256(path),
        }
    return {
        "instruction_file": str(instruction_file),
        "instruction_file_sha256": sha256(instruction_file),
        "mapped_unique_sites": len(mapping),
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/input_split.json"))
    parser.add_argument("--source-root", type=Path, default=Path("datasets/datasets"))
    parser.add_argument("--split-root", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--output", type=Path, default=Path("results/current/instruction_mapping_audit.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if "lud" in config["programs"]:
        raise ValueError("lud remains excluded until its labels are recollected")
    report = {p: audit_program(p, args.source_root, args.split_root) for p in config["programs"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for program, result in report.items():
        print(program, {name: (v["matched_rows"], v["rows"], v["missing_unique_sites"])
                        for name, v in result["splits"].items()})


if __name__ == "__main__":
    main()
