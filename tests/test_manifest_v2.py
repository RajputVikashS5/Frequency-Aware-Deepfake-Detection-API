import csv
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from backend.training.manifest_schema import REQUIRED_COLUMNS
from backend.training.rgb_baseline import read_manifest
from backend.training.splits import grouped_split
from scripts.build_manifest import build_manifest
from scripts.find_duplicates import find_duplicates
from scripts.validate_manifest import validate_manifest


def _metadata_row(path: str, *, label: int = 0, role: str = "train") -> dict[str, str]:
    return {
        "path": path,
        "label": str(label),
        "label_name": "fake" if label else "real",
        "task": "face_manipulation",
        "dataset": "synthetic-fixture",
        "dataset_version": "fixture-v1",
        "source": "provided-test-metadata",
        "access_terms": "synthetic fixture terms",
        "acquired_on": "2026-01-01",
        "role": role,
        "group_key": f"group-{path}",
        "group_key_quality": "real",
    }


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _v2_row(*, role: str, group_key: str, sha256: str = "hash-a") -> dict[str, str]:
    return {
        "path": "synthetic.png",
        "label": "0",
        "label_name": "real",
        "task": "face_manipulation",
        "dataset": "synthetic-fixture",
        "dataset_version": "fixture-v1",
        "source": "provided-test-metadata",
        "access_terms": "synthetic fixture terms",
        "acquired_on": "2026-01-01",
        "role": role,
        "group_key": group_key,
        "group_key_quality": "real",
        "sha256": sha256,
    }


def test_grouped_split_keeps_each_known_group_in_one_role():
    rows = []
    for group_index in range(30):
        for label in (0, 1, 0, 1):
            rows.append(
                {
                    "path": f"image-{group_index}-{label}-{len(rows)}.png",
                    "label": label,
                    "task": "face_manipulation",
                    "dataset": "synthetic-fixture",
                    "role": "train",
                    "group_key": f"source-{group_index}",
                    "group_key_quality": "real",
                }
            )
    result = grouped_split(
        pd.DataFrame(rows),
        group_col="group_key",
        ratios=(0.7, 0.15, 0.15),
        seed=7,
        stratify_col="label",
    )

    assert set(result["role"]) == {"train", "val", "test"}
    assert result.groupby("group_key")["role"].nunique().max() == 1
    assert (result["split_warning"] == "").all()


def test_grouped_split_warns_when_group_quality_is_unavailable(capsys):
    rows = [
        {
            "role": "train",
            "group_key": "",
            "group_key_quality": "unavailable",
        }
        for _ in range(12)
    ]

    result = grouped_split(rows, "group_key", (0.6, 0.2, 0.2), seed=11)

    assert result["split_warning"].str.contains(
        "leakage between related images cannot be ruled out"
    ).all()
    assert "leakage between related images cannot be ruled out" in capsys.readouterr().out


def test_validator_flags_same_sha256_in_train_and_test(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    rows = [
        _v2_row(role="train", group_key="train-group"),
        _v2_row(role="test", group_key="test-group"),
    ]
    _write_csv(manifest_path, list(REQUIRED_COLUMNS) + ["sha256"], rows)

    violations = validate_manifest(
        manifest_path, expected_roles=("train", "test")
    )

    assert any("sha256 hash-a is shared between different roles" in item for item in violations)


def test_validator_flags_group_key_shared_between_train_and_test(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    train_row = _v2_row(role="train", group_key="same-source", sha256="hash-train")
    test_row = _v2_row(role="test", group_key="same-source", sha256="hash-test")
    _write_csv(manifest_path, list(REQUIRED_COLUMNS) + ["sha256"], [train_row, test_row])

    violations = validate_manifest(
        manifest_path, expected_roles=("train", "test")
    )

    assert any("group_key 'same-source' is shared between different roles" in item for item in violations)


def test_builder_excludes_corrupt_image_and_writes_report(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    good = images / "valid.png"
    Image.new("RGB", (9, 7), (20, 40, 60)).save(good)
    corrupt = images / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")
    metadata_csv = tmp_path / "metadata.csv"
    rows = [
        _metadata_row("valid.png", label=0),
        _metadata_row("corrupt.jpg", label=1),
    ]
    _write_csv(metadata_csv, list(REQUIRED_COLUMNS), rows)

    output = tmp_path / "manifests_v2" / "fixture.csv"
    result = build_manifest(images, metadata_csv, output)

    with output.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    with result["corrupt_report"].open(newline="", encoding="utf-8") as handle:
        corrupt_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["path"] == str(good.resolve())
    assert manifest_rows[0]["width"] == "9"
    assert manifest_rows[0]["height"] == "7"
    assert len(manifest_rows[0]["sha256"]) == 64
    assert len(corrupt_rows) == 1
    assert corrupt_rows[0]["path"] == str(corrupt.resolve())


def test_training_reader_rejects_external_role(tmp_path):
    path = tmp_path / "external.csv"
    fields = ["path", "label", "label_name", "group_id", "split", "role"]
    _write_csv(
        path,
        fields,
        [{
            "path": "unused.png",
            "label": "0",
            "label_name": "real",
            "group_id": "source-1",
            "split": "train",
            "role": "external",
        }],
    )

    with pytest.raises(ValueError, match="role='external'"):
        read_manifest(path, "train")


def test_validator_rejects_missing_access_terms_and_missing_expected_role(tmp_path):
    path = tmp_path / "missing-access.csv"
    row = _v2_row(role="train", group_key="train-group")
    row["access_terms"] = ""
    row.pop("sha256")
    _write_csv(path, list(REQUIRED_COLUMNS), [row])

    violations = validate_manifest(path, expected_roles=("train", "test"))

    assert any("required value 'access_terms' is empty" in item for item in violations)
    assert any("expected role 'test' has no rows" in item for item in violations)


def test_duplicate_finder_reports_exact_and_near_duplicate_candidates(tmp_path):
    base = Image.new("RGB", (32, 32), (50, 80, 110))
    base_path = tmp_path / "base.png"
    copy_path = tmp_path / "copy.png"
    near_path = tmp_path / "near.png"
    base.save(base_path)
    base.save(copy_path)
    changed = base.copy()
    changed.putpixel((15, 15), (51, 81, 111))
    changed.save(near_path)

    report = find_duplicates(tmp_path)

    assert len(report["exact_duplicates"]) == 1
    assert set(report["exact_duplicates"][0]["paths"]) == {
        str(base_path.resolve()),
        str(copy_path.resolve()),
    }
    assert any(
        {pair["path_a"], pair["path_b"]}
        == {str(base_path.resolve()), str(near_path.resolve())}
        and pair["hamming_distance"] <= 4
        for pair in report["near_duplicate_candidates"]
    )


def test_v2_training_reader_accepts_role_split_and_empty_unavailable_group(tmp_path):
    path = tmp_path / "train.csv"
    fields = [
        "path",
        "label",
        "label_name",
        "group_key",
        "group_key_quality",
        "role",
    ]
    _write_csv(
        path,
        fields,
        [{
            "path": "unused.png",
            "label": "1",
            "label_name": "fake",
            "group_key": "",
            "group_key_quality": "unavailable",
            "role": "train",
        }],
    )

    rows = read_manifest(path, "train")

    assert rows[0].label == 1
    assert rows[0].group_id == ""
    assert rows[0].split == "train"
