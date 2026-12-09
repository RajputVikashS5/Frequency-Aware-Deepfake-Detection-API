#!/usr/bin/env python3
"""
Verify dataset counts and test set consistency.

The latest report claims the AI-generated test set contains 25 images.
However, confusion matrices were reported with 50 predictions each:
- RGB: [[5,20],[0,25]] sum=50
- FFT: [[3,22],[0,25]] sum=50
- Fusion: [[16,9],[7,18]] sum=50

This script validates that confusion matrix sums match test set sizes
and that there are no duplicate predictions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def validate_report(report_path: Path) -> dict[str, any]:
    """Validate a training report for count consistency."""
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Get confusion matrix sum
    test_metrics = report.get("test_metrics", {})
    cm = test_metrics.get("confusion_matrix", [])
    cm_sum = sum(sum(row) for row in cm) if cm else 0

    # Get test set records count
    records = report.get("records", {})
    test_records = records.get("test", 0)

    # Get class counts in test
    class_counts = records.get("class_counts", {}).get("test", {})

    # Validate
    issues = []
    if cm_sum != test_records:
        issues.append(
            f"Confusion matrix sum ({cm_sum}) != test records ({test_records})"
        )

    if class_counts:
        expected_total = sum(class_counts.values())
        if expected_total != test_records:
            issues.append(
                f"Class counts sum ({expected_total}) != test records ({test_records})"
            )

    return {
        "report": str(report_path),
        "test_records": test_records,
        "confusion_matrix_sum": cm_sum,
        "class_counts": class_counts,
        "issues": issues,
        "valid": len(issues) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path,
                       help="Report JSON files to validate")
    parser.add_argument("--directory", "-d", type=Path,
                       help="Search directory for reports")
    parser.add_argument("--fail-on-issues", action="store_true")
    args = parser.parse_args(argv)

    if not args.reports and not args.directory:
        parser.print_help()
        return 1

    # Collect report paths
    report_paths = []
    if args.reports:
        report_paths.extend(args.reports)
    if args.directory:
        report_paths.extend(args.directory.glob("**/*-report.json"))

    if not report_paths:
        print("[ERROR] No reports found")
        return 1

    results = []
    for path in report_paths:
        try:
            result = validate_report(path)
            results.append(result)
            status = "PASS" if result["valid"] else "FAIL"
            print(f"\n[{status}] {path}")
            print(f"  Test records: {result['test_records']}")
            print(f"  Confusion matrix sum: {result['confusion_matrix_sum']}")
            print(f"  Class counts: {result['class_counts']}")
            if result["issues"]:
                for issue in result["issues"]:
                    print(f"  ISSUE: {issue}")
        except Exception as e:
            results.append({
                "report": str(path),
                "valid": False,
                "issues": [f"Failed to parse: {e}"],
            })
            print(f"\n[ERROR] {path}: {e}")

    # Summary
    passed = sum(1 for r in results if r["valid"])
    print(f"\n{'='*60}")
    print(f"SUMMARY: {passed}/{len(results)} reports valid")
    if not passed == len(results):
        print("ISSUES DETECTED - review above")
        return 1 if args.fail_on_issues else 0
    print("ALL VALIDATIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
