import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.training import external_evaluation
from backend.training.kaggle_datasets import (
    KaggleDatasetError,
    KaggleDatasetIdentity,
    KaggleFile,
    download_image_url,
    download_verified_archive_for_slug,
    inspect_face_metadata,
    safe_extract_zip,
    sha256_url,
    stage_verified_archive,
    verify_archive_identity,
)


SLUG = "chuneeb/deepfake-detection-dataset-2026"
IDENTITY = KaggleDatasetIdentity(
    slug=SLUG,
    title="Deepfake Detection Dataset 2026",
    owner_slug="chuneeb",
    version=1,
    last_updated="2026-05-06T12:04:28Z",
    license_name="CC0",
    total_bytes=4,
)
FILES = [KaggleFile("FINAL_DATASET.csv", 4)]


def _write_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)


def _image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (9, 7), color=(10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, status_code, headers, body):
        self.status_code = status_code
        self.headers = headers
        self.body = body
        self.closed = False

    def iter_content(self, chunk_size):
        for offset in range(0, len(self.body), max(1, chunk_size)):
            yield self.body[offset : offset + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def test_archive_reuse_rejects_mismatched_slug_before_reading_zip(tmp_path):
    archive = tmp_path / "deepfake-detection-dataset-2026.zip"
    archive.write_bytes(b"not a zip, and must not be opened")
    (tmp_path / "_download_complete.json").write_text(
        json.dumps({"dataset_id": "someone-else/different-dataset"}),
        encoding="utf-8",
    )

    with pytest.raises(KaggleDatasetError, match="does not match"):
        verify_archive_identity(archive, IDENTITY, FILES)


def test_archive_verification_checks_zip_crc_members_and_sidecar(tmp_path):
    archive = tmp_path / "deepfake-detection-dataset-2026.zip"
    _write_zip(archive, {"FINAL_DATASET.csv": b"data"})
    (tmp_path / "_download_complete.json").write_text(
        json.dumps({"dataset_id": SLUG}),
        encoding="utf-8",
    )

    verified = verify_archive_identity(archive, IDENTITY, FILES)

    assert verified["member_count"] == 1
    assert verified["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()


def test_archive_verification_rejects_member_size_mismatch(tmp_path):
    archive = tmp_path / "deepfake-detection-dataset-2026.zip"
    _write_zip(archive, {"FINAL_DATASET.csv": b"other"})
    (tmp_path / "_download_complete.json").write_text(
        json.dumps({"dataset_id": SLUG}),
        encoding="utf-8",
    )

    with pytest.raises(KaggleDatasetError, match="do not match"):
        verify_archive_identity(archive, IDENTITY, FILES)


def test_stage_verified_archive_reuses_existing_local_zip_without_redownloading(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_archive = source_dir / "deepfake-detection-dataset-2026.zip"
    _write_zip(source_archive, {"FINAL_DATASET.csv": b"data"})
    (source_dir / "_download_complete.json").write_text(
        json.dumps({"dataset_id": SLUG}),
        encoding="utf-8",
    )
    destination = tmp_path / "staging" / "archive"

    staged = stage_verified_archive(source_archive, destination, IDENTITY, FILES)

    assert staged.read_bytes() == source_archive.read_bytes()
    assert source_archive.is_file()
    assert Path(f"{staged}.kaggle.json").is_file()
    assert verify_archive_identity(staged, IDENTITY, FILES)["archive_sha256"] == hashlib.sha256(
        source_archive.read_bytes()
    ).hexdigest()


def test_verified_slug_helper_does_not_reuse_first_unrelated_zip(tmp_path):
    unrelated = tmp_path / "unrelated.zip"
    _write_zip(unrelated, {"other.csv": b"data"})
    expected_archive = tmp_path / "deepfake-detection-dataset-2026.zip"

    class FakeApi:
        def dataset_list(self, **kwargs):
            return [
                SimpleNamespace(
                    ref=SLUG,
                    title=IDENTITY.title,
                    current_version_number=1,
                    last_updated=IDENTITY.last_updated,
                    license_name=IDENTITY.license_name,
                    total_bytes=4,
                )
            ]

        def dataset_list_files(self, slug, **kwargs):
            return SimpleNamespace(
                files=[SimpleNamespace(name="FINAL_DATASET.csv", total_bytes=4)],
                next_page_token=None,
            )

        def dataset_download_files(self, *args, **kwargs):
            _write_zip(expected_archive, {"FINAL_DATASET.csv": b"data"})

    result = download_verified_archive_for_slug(SLUG, tmp_path, api=FakeApi())

    assert result == expected_archive
    assert unrelated.is_file()
    assert Path(f"{expected_archive}.kaggle.json").is_file()


def test_safe_extractor_rejects_zip_traversal_without_writing_outside(tmp_path):
    archive = tmp_path / "unsafe.zip"
    _write_zip(archive, {"../escape.txt": b"not allowed"})
    destination = tmp_path / "extract"

    with pytest.raises(KaggleDatasetError, match="unsafe relative"):
        safe_extract_zip(archive, destination)

    assert not (tmp_path / "escape.txt").exists()


def test_safe_extractor_never_overwrites_existing_files(tmp_path):
    archive = tmp_path / "dataset.zip"
    _write_zip(archive, {"nested/sample.txt": b"new"})
    destination = tmp_path / "extract"
    destination.mkdir()
    existing = destination / "nested" / "sample.txt"
    existing.parent.mkdir()
    existing.write_bytes(b"keep")

    with pytest.raises(FileExistsError, match="overwrite"):
        safe_extract_zip(archive, destination)

    assert existing.read_bytes() == b"keep"


def test_face_metadata_reports_source_mapping_and_missing_group_keys(tmp_path):
    csv_path = tmp_path / "FINAL_DATASET.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "image_url", "label", "label_numeric", "dataset_split", "source"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "real-1",
                "image_url": "https://images.unsplash.com/photo-1",
                "label": "REAL",
                "label_numeric": 1,
                "dataset_split": "train",
                "source": "Unsplash",
            }
        )

    summary, records = inspect_face_metadata(csv_path)

    assert summary["record_count"] == 1
    assert summary["label_pairs"] == {"REAL:1": 1}
    assert summary["download_status_column_present"] is False
    assert summary["leakage_safe_group_key_available"] is False
    assert records[0]["label"] == "REAL"


def test_image_download_validates_mime_decodes_and_hashes(tmp_path):
    data = _image_bytes()
    response = FakeResponse(
        200,
        {
            "Content-Type": "image/png",
            "Content-Length": str(len(data)),
            "ETag": '"source-v1"',
        },
        data,
    )
    session = FakeSession([response])

    result = download_image_url(
        "https://images.unsplash.com/photo-1",
        tmp_path,
        filename_stem="sample-1",
        session=session,
    )

    assert Path(result["path"]).read_bytes() == data
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert result["format"] == "PNG"
    assert result["width"] == 9
    assert response.closed
    reused = download_image_url(
        "https://images.unsplash.com/photo-1",
        tmp_path,
        filename_stem="sample-1",
        session=FakeSession([]),
    )
    assert reused["reused"] is True


def test_image_download_rejects_non_image_content_type(tmp_path):
    response = FakeResponse(
        200,
        {"Content-Type": "text/html", "Content-Length": "4"},
        b"nope",
    )

    with pytest.raises(KaggleDatasetError, match="Unsupported image Content-Type"):
        download_image_url(
            "https://images.unsplash.com/photo-4",
            tmp_path,
            filename_stem="sample-4",
            session=FakeSession([response]),
        )

    assert response.closed


def test_image_download_reports_http_status_before_html_content_type(tmp_path):
    response = FakeResponse(
        403,
        {"Content-Type": "text/html; charset=UTF-8"},
        b"forbidden",
    )

    with pytest.raises(KaggleDatasetError, match="HTTP 403"):
        download_image_url(
            "https://api.multiavatar.com/seed",
            tmp_path,
            filename_stem="forbidden",
            session=FakeSession([response]),
        )

    assert response.closed


def test_image_download_resumes_partial_bytes_with_range_validator(tmp_path):
    data = _image_bytes()
    url = "https://images.unsplash.com/photo-2"
    split = len(data) // 2
    partial = tmp_path / "sample-2.part"
    partial.write_bytes(data[:split])
    (tmp_path / "sample-2.part.json").write_text(
        json.dumps(
            {
                "url_sha256": sha256_url(url),
                "validator": '"source-v1"',
                "content_type": "image/png",
                "expected_total_bytes": len(data),
            }
        ),
        encoding="utf-8",
    )
    response = FakeResponse(
        206,
        {
            "Content-Type": "image/png",
            "Content-Length": str(len(data) - split),
            "Content-Range": f"bytes {split}-{len(data) - 1}/{len(data)}",
            "ETag": '"source-v1"',
        },
        data[split:],
    )
    session = FakeSession([response])

    result = download_image_url(
        url,
        tmp_path,
        filename_stem="sample-2",
        session=session,
    )

    assert Path(result["path"]).read_bytes() == data
    assert session.calls[0][1]["headers"]["Range"] == f"bytes={split}-"
    assert session.calls[0][1]["headers"]["If-Range"] == '"source-v1"'


def test_image_download_accepts_complete_partial_after_range_416(tmp_path):
    data = _image_bytes()
    url = "https://images.unsplash.com/photo-5"
    (tmp_path / "sample-5.part").write_bytes(data)
    (tmp_path / "sample-5.part.json").write_text(
        json.dumps(
            {
                "url_sha256": sha256_url(url),
                "validator": '"source-v1"',
                "content_type": "image/png",
                "expected_total_bytes": len(data),
            }
        ),
        encoding="utf-8",
    )
    response = FakeResponse(
        416,
        {
            "Content-Range": f"bytes */{len(data)}",
            "ETag": '"source-v1"',
        },
        b"",
    )

    result = download_image_url(
        url,
        tmp_path,
        filename_stem="sample-5",
        session=FakeSession([response]),
    )

    assert Path(result["path"]).read_bytes() == data
    assert result["sha256"] == hashlib.sha256(data).hexdigest()


def test_image_download_rejects_redirect_to_unlisted_host(tmp_path):
    response = FakeResponse(302, {"Location": "https://example.invalid/image.png"}, b"")
    session = FakeSession([response])

    with pytest.raises(KaggleDatasetError, match="allowed HTTPS"):
        download_image_url(
            "https://images.unsplash.com/photo-3",
            tmp_path,
            filename_stem="sample-3",
            session=session,
        )

    assert response.closed


def test_external_evaluation_delegates_to_verified_slug_downloader(tmp_path, monkeypatch):
    expected = tmp_path / "verified.zip"
    captured = {}

    def fake_download(slug, destination):
        captured["slug"] = slug
        captured["destination"] = destination
        return expected

    monkeypatch.setattr(
        external_evaluation,
        "download_verified_archive_for_slug",
        fake_download,
    )

    result = external_evaluation.download_kaggle_dataset(SLUG, tmp_path)

    assert result == expected
    assert captured == {"slug": SLUG, "destination": tmp_path}
