#!/usr/bin/env python3
"""Read-only validator for v2 dataset manifests."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.training.manifest import validate_row
from backend.training.manifest_schema import (
    GROUP_KEY_QUALITIES,
    REQUIRED_COLUMNS,
    ROLES,
    TASKS,
)


def validate_manifest(
    path: Path,
    *,
    expected_roles: Iterable[str] = ("train", "val", "test"),
) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return validate_manifest_rows(
            path,
            reader.fieldnames or [],
            list(reader),
            expected_roles=expected_roles,
        )


def validate_manifest_rows(
    path: Path,
    fieldnames: Iterable[str],
    rows: Iterable[dict[str, str]],
    *,
    expected_roles: Iterable[str] = ("train", "val", "test"),
) -> list[str]:
    expected = set(expected_roles)
    violations: list[str] = []
    invalid_expected = expected - ROLES
    if invalid_expected:
        violations.append(
            f"Invalid expected role(s): {', '.join(sorted(invalid_expected))}"
        )
    fields = set(fieldnames)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in fields]
    if missing_columns:
        violations.append(
            f"{path}: missing required columns: {', '.join(missing_columns)}"
        )
        return violations

    role_counts: dict[str, int] = defaultdict(int)
    sha_roles: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    group_roles: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for line_no, row in enumerate(rows, start=2):
        role = str(row.get("role") or "").strip()
        task = str(row.get("task") or "").strip()
        quality = str(row.get("group_key_quality") or "").strip()
        if role in ROLES:
            role_counts[role] += 1
        else:
            violations.append(
                f"{path}:line {line_no}: invalid or missing role={role!r}"
            )
        if task not in TASKS:
            violations.append(
                f"{path}:line {line_no}: invalid or missing task={task!r}"
            )
        if quality not in GROUP_KEY_QUALITIES:
            violations.append(
                f"{path}:line {line_no}: invalid or missing group_key_quality={quality!r}"
            )

        for column in REQUIRED_COLUMNS:
            value = str(row.get(column) or "").strip()
            if column == "group_key" and quality == "unavailable":
                continue
            if not value:
                violations.append(
                    f"{path}:line {line_no}: required value {column!r} is empty"
                )

        try:
            validation_row = dict(row)
            validation_row["__file__"] = str(path)
            validate_row(validation_row, line_no)
        except ValueError as exc:
            violations.append(str(exc))

        group_key = str(row.get("group_key") or "").strip()
        if quality == "real" and group_key and role in ROLES:
            group_roles[group_key][role].append(line_no)
        if quality == "unavailable" and group_key:
            violations.append(
                f"{path}:line {line_no}: group_key must be empty when quality is unavailable"
            )
        if quality == "real" and not group_key:
            violations.append(
                f"{path}:line {line_no}: group_key is required when quality is real"
            )

        digest = str(row.get("sha256") or "").strip().lower()
        if digest and role in ROLES:
            sha_roles[digest][role].append(line_no)

    for role in sorted(expected):
        if role not in role_counts:
            violations.append(f"{path}: expected role {role!r} has no rows")
    for digest, roles_by_hash in sha_roles.items():
        if len(roles_by_hash) > 1:
            details = ", ".join(
                f"{role} lines {lines}" for role, lines in sorted(roles_by_hash.items())
            )
            violations.append(
                f"{path}: sha256 {digest} is shared between different roles: {details}"
            )
    for group_key, roles_by_group in group_roles.items():
        if len(roles_by_group) > 1:
            details = ", ".join(
                f"{role} lines {lines}" for role, lines in sorted(roles_by_group.items())
            )
            violations.append(
                f"{path}: group_key {group_key!r} is shared between different roles: {details}"
            )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--expected-roles",
        nargs="+",
        choices=sorted(ROLES),
        default=["train", "val", "test"],
    )
    args = parser.parse_args(argv)
    violations = validate_manifest(args.manifest, expected_roles=args.expected_roles)
    if violations:
        for violation in violations:
            print(f"ERROR: {violation}")
        return 1
    print(f"Valid manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
