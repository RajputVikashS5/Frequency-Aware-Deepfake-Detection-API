import csv
import pytest

from backend.training.manifest import validate_row
from scripts.check_manifests import scan_manifest


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"label_name": "fake", "label": 0}, "contradictory"),
        ({"label_name": "real", "label": 1}, "contradictory"),
        ({"label_name": "unknown", "label": 0}, "unknown label_name"),
        ({"label_name": "real", "label": 2}, "invalid label"),
    ],
)
def test_validate_row_rejects_invalid_mapping(row, message):
    row["__file__"] = "bad.csv"
    with pytest.raises(ValueError, match=message):
        validate_row(row, 7)


def test_validate_row_accepts_valid_rows():
    assert validate_row({"label_name": " REAL ", "label": "0"}, 2) == ("real", 0)
    assert validate_row({"label_name": "Fake", "label": "1"}, 3) == ("fake", 1)


def test_scanner_reports_valid_and_contradictory_rows(tmp_path):
    path = tmp_path / "test.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label_name", "label"])
        writer.writeheader()
        writer.writerow({"path": "real.jpg", "label_name": "real", "label": 0})
        writer.writerow({"path": "bad.jpg", "label_name": "fake", "label": 0})

    result = scan_manifest(path)
    assert result["total"] == 2
    assert result["counts"]["real"] == 1
    assert result["counts"]["fake"] == 0
    assert result["counts"]["unknown"] == 1
    assert len(result["contradictions"]) == 1
    assert result["contradictions"][0]["line"] == 3
