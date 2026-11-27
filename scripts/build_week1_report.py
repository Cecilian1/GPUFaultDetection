"""Compatibility entry point for the updated project report.

The original first-week generator would overwrite the current RQ1 report
with obsolete pre-training text. Data tables are refreshed by
analyze_input_sensitivity.py; the narrative in notes/week1_report.md is
maintained together with the formal data dictionary.
"""
from pathlib import Path


def main():
    report = Path("notes/week1_report.md")
    if not report.is_file():
        raise FileNotFoundError(report)
    print(f"{report} is the current report. Refresh its data with scripts/analyze_input_sensitivity.py.")


if __name__ == "__main__":
    main()
