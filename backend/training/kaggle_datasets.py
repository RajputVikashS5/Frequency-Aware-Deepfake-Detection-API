"""Identity-checked Kaggle dataset staging and bounded sample inspection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, cast
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image, UnidentifiedImageError

DATASET_SPECS = {
    "deepfake_2026": {
        "slug": "chuneeb/deepfake-detection-dataset-2026",
        "title": "Deepfake Detection Dataset 2026",
        "kind": "url_csv",
        "csv_name": "FINAL_DATASET.csv",
        "image_column": "image_url",
    },
    "ai_generated": {
        "slug": "mdrokibulhassankonok/ai-generated-image-detection-dataset",
        "title": "AI-Generated Image Detection Dataset",
        "kind": "image_files",
    },
    "ai_vs_human": {
        "slug": "alessandrasala79/ai-vs-human-generated-dataset",
        "title": "AI vs. Human-Generated Images",
        "kind": "local_image_files",
        "csv_name": "train.csv",
        "label_column": "label",
        "path_column": "file_name",
        "class_to_idx": {"real": 0, "ai_generated": 1},
    },
}

FACE_IMAGE_HOSTS = frozenset(
    {
        "images.unsplash.com",
        "randomuser.me",
        "i.pravatar.cc",
        "api.dicebear.com",
        "api.multiavatar.com",
    }
)
IMAGE_CONTENT_TYPES = {
    "image/jpeg": (".jpg", "JPEG"),
    "image/png": (".png", "PNG"),
    "image/webp": (".webp", "WEBP"),
    "image/bmp": (".bmp", "BMP"),
    "image/gif": (".gif", "GIF"),
    "image/tiff": (".tif", "TIFF"),
}
MAX_IMAGE_BYTES = 25 * 1024 * 1024
IMAGE_DOWNLOAD_WORKERS = 4
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 20 * 1024 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 100_000
ARCHIVE_PROVENANCE_SUFFIX = ".kaggle.json"
LEGACY_MARKER_NAME = "_download_complete.json"
CLASS_DIRECTORY_NAMES = frozenset(
    {"real", "fake", "human", "generated", "ai_generated", "real_images", "fake_images"}
)


class KaggleDatasetError(RuntimeError):
    """Raised when a Kaggle dataset cannot be identified or staged safely."""


@dataclass(frozen=True)
class KaggleFile:
    name: str
    size_bytes: int


@dataclass(frozen=True)
class KaggleDatasetIdentity:
    slug: str
    title: str
    owner_slug: str
    version: int | None
    last_updated: str | None
    license_name: str | None
    total_bytes: int | None


def _create_kaggle_api() -> Any:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as exc:
        raise KaggleDatasetError(
            "Kaggle authentication failed. Configure the Kaggle client, then retry."
        ) from exc


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return str(isoformat())
    text = str(value).strip()
    return text or None


def fetch_dataset_identity(api: Any, slug: str) -> KaggleDatasetIdentity:
    owner, dataset_name = slug.split("/", 1)
    try:
        candidates: list[Any] = list(
            api.dataset_list(user=owner, search=dataset_name, page=1) or []
        )
    except Exception as exc:
        raise KaggleDatasetError(
            f"Unable to query Kaggle metadata for {slug} ({type(exc).__name__})."
        ) from exc

    matches: list[Any] = [
        item
        for item in candidates
        if str(getattr(item, "ref", "")).casefold() == slug.casefold()
    ]
    if len(matches) != 1:
        raise KaggleDatasetError(
            f"Kaggle did not return one exact dataset identity for {slug}."
        )

    item = matches[0]
    return KaggleDatasetIdentity(
        slug=slug,
        title=str(getattr(item, "title", "")),
        owner_slug=owner,
        version=_optional_int(
            getattr(item, "current_version_number", None)
            or getattr(item, "version_number", None)
        ),
        last_updated=_as_text(getattr(item, "last_updated", None)),
        license_name=_as_text(getattr(item, "license_name", None)),
        total_bytes=_optional_int(getattr(item, "total_bytes", None)),
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def list_dataset_files(api: Any, slug: str) -> list[KaggleFile]:
    files: list[KaggleFile] = []
    page_token: str | None = None
    seen_tokens: set[str] = set()
    while True:
        try:
            page: Any = api.dataset_list_files(
                slug,
                page_token=page_token,
                page_size=1000,
            )
        except Exception as exc:
            raise KaggleDatasetError(
                f"Unable to list Kaggle files for {slug} ({type(exc).__name__})."
            ) from exc

        page_files: Iterable[Any] = cast(
            Iterable[Any],
            getattr(page, "files", None) or (),
        )
        for item in page_files:
            name = str(getattr(item, "name", "")).replace("\\", "/")
            size = _optional_int(
                getattr(item, "total_bytes", None)
                if getattr(item, "total_bytes", None) is not None
                else getattr(item, "size", None)
            )
            _validate_relative_name(name)
            if size is None or size < 0:
                raise KaggleDatasetError(
                    f"Kaggle returned an invalid size for a file in {slug}."
                )
            files.append(KaggleFile(name=name, size_bytes=size))

        page_token = (
            getattr(page, "next_page_token", None)
            or getattr(page, "nextPageToken", None)
        )
        if not page_token:
            break
        page_token = str(page_token)
        if page_token in seen_tokens:
            raise KaggleDatasetError(
                f"Kaggle repeated a pagination token while listing {slug}."
            )
        seen_tokens.add(page_token)

    names = [item.name for item in files]
    if not files or len(names) != len(set(names)):
        raise KaggleDatasetError(
            f"Kaggle returned an empty or duplicate file listing for {slug}."
        )
    return sorted(files, key=lambda item: item.name)


def _validate_relative_name(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or any(part in {"", ".", ".."} for part in path.parts)
        or "\\" in value
    ):
        raise KaggleDatasetError("Kaggle returned an unsafe relative file name.")
    return path


def _file_listing_digest(files: Iterable[KaggleFile]) -> str:
    rows = sorted((item.name, item.size_bytes) for item in files)
    serialized = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(serialized).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_sha256_file = sha256_file


def _archive_marker(archive_path: Path) -> tuple[dict[str, Any] | None, bool]:
    sidecar_path = Path(f"{archive_path}{ARCHIVE_PROVENANCE_SUFFIX}")
    marker_path = archive_path.parent / LEGACY_MARKER_NAME
    for path in (sidecar_path, marker_path):
        if not path.is_file():
            continue
        try:
            marker: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KaggleDatasetError(
                f"Archive identity marker is unreadable: {path.name}."
            ) from exc
        if type(marker) is not dict:
            raise KaggleDatasetError(
                f"Archive identity marker is invalid: {path.name}."
            )
        return marker, path == sidecar_path
    return None, False


def verify_archive_identity(
    archive_path: str | Path,
    identity: KaggleDatasetIdentity,
    files: list[KaggleFile],
    *,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Verify slug marker, ZIP CRC, exact remote member list, sizes, and SHA-256."""

    archive = Path(archive_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Kaggle archive does not exist: {archive}")

    marker, is_sidecar = _archive_marker(archive)
    if require_provenance and marker is None:
        raise KaggleDatasetError(
            f"Refusing to reuse archive without a Kaggle slug marker: {archive.name}."
        )
    if marker is not None:
        marked_slug = marker.get("dataset_ref") or marker.get("dataset_id") or marker.get("dataset")
        if str(marked_slug or "").casefold() != identity.slug.casefold():
            raise KaggleDatasetError(
                f"Archive marker does not match the requested Kaggle slug {identity.slug}."
            )

    expected = {item.name: item.size_bytes for item in files}
    try:
        with zipfile.ZipFile(archive) as zipped:
            bad_member = zipped.testzip()
            if bad_member is not None:
                raise KaggleDatasetError(
                    f"Kaggle archive failed CRC verification at member {bad_member!r}."
                )
            actual: dict[str, int] = {}
            for member in zipped.infolist():
                if member.is_dir():
                    continue
                name = member.filename.replace("\\", "/")
                _validate_relative_name(name)
                if name in actual:
                    raise KaggleDatasetError(
                        f"Kaggle archive contains duplicate member {name!r}."
                    )
                actual[name] = member.file_size
    except zipfile.BadZipFile as exc:
        raise KaggleDatasetError(
            f"Kaggle archive is not a valid ZIP file: {archive.name}."
        ) from exc

    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        wrong_size = sorted(
            name for name in set(actual) & set(expected) if actual[name] != expected[name]
        )
        raise KaggleDatasetError(
            "Archive members do not match the requested Kaggle dataset "
            f"(missing={len(missing)}, extra={len(extra)}, size_mismatches={len(wrong_size)})."
        )

    archive_sha256 = _sha256_file(archive)
    file_digest = _file_listing_digest(files)
    if marker is not None and is_sidecar:
        if marker.get("file_listing_sha256") != file_digest:
            raise KaggleDatasetError("Archive sidecar file listing is stale.")
        if marker.get("dataset_version") != identity.version:
            raise KaggleDatasetError("Archive sidecar dataset version is stale.")
        if marker.get("archive_sha256") != archive_sha256:
            raise KaggleDatasetError("Archive SHA-256 does not match its provenance sidecar.")
        if marker.get("archive_size_bytes") != archive.stat().st_size:
            raise KaggleDatasetError("Archive size does not match its provenance sidecar.")

    return {
        "dataset_ref": identity.slug,
        "dataset_version": identity.version,
        "archive_name": archive.name,
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha256,
        "file_listing_sha256": file_digest,
        "member_count": len(actual),
        "members": actual,
    }


def _write_archive_sidecar(archive_path: Path, verification: dict[str, Any]) -> Path:
    sidecar = Path(f"{archive_path}{ARCHIVE_PROVENANCE_SUFFIX}")
    payload = {
        key: verification[key]
        for key in (
            "dataset_ref",
            "dataset_version",
            "archive_size_bytes",
            "archive_sha256",
            "file_listing_sha256",
            "member_count",
        )
    }
    try:
        with sidecar.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise KaggleDatasetError(
            f"Refusing to overwrite an existing archive sidecar: {sidecar.name}."
        ) from exc
    return sidecar


def download_verified_dataset_archive(
    api: Any,
    identity: KaggleDatasetIdentity,
    files: list[KaggleFile],
    destination: str | Path,
) -> Path:
    """Download/resume one Kaggle archive, verifying identity before any reuse."""

    output_dir = Path(destination)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{identity.slug.split('/', 1)[1]}.zip"
    sidecar_path = Path(f"{archive_path}{ARCHIVE_PROVENANCE_SUFFIX}")

    if archive_path.exists():
        verification = verify_archive_identity(archive_path, identity, files)
        if not sidecar_path.exists():
            _write_archive_sidecar(archive_path, verification)
        return archive_path
    if sidecar_path.exists():
        raise KaggleDatasetError(
            f"Archive sidecar exists without its archive: {sidecar_path.name}."
        )

    try:
        api.dataset_download_files(
            identity.slug,
            path=str(output_dir),
            force=False,
            quiet=True,
            unzip=False,
        )
    except Exception as exc:
        raise KaggleDatasetError(
            f"Kaggle archive download failed for {identity.slug} ({type(exc).__name__})."
        ) from exc
    if not archive_path.is_file():
        raise KaggleDatasetError(
            f"Kaggle did not produce the expected archive {archive_path.name}."
        )

    verification = verify_archive_identity(
        archive_path,
        identity,
        files,
        require_provenance=False,
    )
    _write_archive_sidecar(archive_path, verification)
    return archive_path


def stage_verified_archive(
    source_archive: str | Path,
    destination: str | Path,
    identity: KaggleDatasetIdentity,
    files: list[KaggleFile],
) -> Path:
    """Copy a previously verified archive into staging without downloading it again."""

    source = Path(source_archive)
    source_verification = verify_archive_identity(source, identity, files)
    output_dir = Path(destination)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"{identity.slug.split('/', 1)[1]}.zip"
    if archive.exists():
        staged_verification = verify_archive_identity(archive, identity, files)
        if staged_verification["archive_sha256"] != source_verification["archive_sha256"]:
            raise KaggleDatasetError(
                "The staged archive differs from the verified reuse archive."
            )
        return archive

    with source.open("rb") as source_handle, archive.open("xb") as target_handle:
        shutil.copyfileobj(source_handle, target_handle)
    staged_verification = verify_archive_identity(
        archive,
        identity,
        files,
        require_provenance=False,
    )
    _write_archive_sidecar(archive, staged_verification)
    return archive


_LOCAL_INGEST_SKIP_NAMES = frozenset(
    {
        "_download_complete.json",
        "_kaggle_extraction.json",
        "_local_ingest.json",
        "dataset-metadata.json",
    }
)


def _is_local_ingest_marker(name: str) -> bool:
    return (
        name in _LOCAL_INGEST_SKIP_NAMES
        or name.endswith(".kaggle.json")
        or name.endswith(".kaggle-partial")
        or ".part." in name
    )


def ingest_local_source(
    source_dir: str | Path,
    dataset_key: str,
    staging_dir: str | Path,
    version: str | int,
    *,
    verify_only: bool = False,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Copy (never move or delete) files from a local source into the local R2 cache.

    Each file is verified by SHA-256 after the copy; files already present with a
    matching size and SHA-256 are reused without re-copying. A target that exists
    with *different* content is refused (no overwrite, matching the R2 store's
    collision policy). The source directory is only ever read.
    """

    spec = DATASET_SPECS.get(dataset_key)
    if spec is None:
        raise KaggleDatasetError(f"Unknown dataset key: {dataset_key}.")

    source_root = Path(source_dir).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Local source directory does not exist: {source_root}")

    target_root = Path(staging_dir) / dataset_key / f"v{version}"
    if not verify_only:
        target_root.mkdir(parents=True, exist_ok=True)

    marker_path = target_root / "_local_ingest.json"

    def iter_source_files():
        for path in sorted(source_root.rglob("*")):
            if not path.is_file():
                continue
            if _is_local_ingest_marker(path.name):
                continue
            yield path, path.relative_to(source_root).as_posix()

    verification: dict[str, Any] = {}
    copied = reused = 0
    processed = 0
    total = sum(1 for _ in iter_source_files())
    for source_path, relative in iter_source_files():
        if verify_only:
            destination = target_root / relative
            if not destination.is_file():
                raise KaggleDatasetError(f"verify-only: missing cached file {relative}.")
            source_sha = _sha256_file(source_path)
            cached_sha = _sha256_file(destination)
            if source_sha != cached_sha:
                raise KaggleDatasetError(
                    f"verify-only: cached file differs from source: {relative}."
                )
            verification[relative] = {
                "size_bytes": source_path.stat().st_size,
                "sha256": source_sha,
                "status": "verified",
            }
            continue

        destination = target_root / relative
        source_sha = _sha256_file(source_path)
        size_bytes = source_path.stat().st_size

        if destination.is_file():
            if (
                destination.stat().st_size == size_bytes
                and _sha256_file(destination) == source_sha
            ):
                verification[relative] = {
                    "size_bytes": size_bytes,
                    "sha256": source_sha,
                    "status": "reused",
                }
                reused += 1
            else:
                raise KaggleDatasetError(
                    f"Refusing to overwrite differing cached file: {relative}."
                )
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.{uuid.uuid4().hex}.part"
            )
            try:
                with source_path.open("rb") as source_handle, temporary.open("xb") as target_handle:
                    shutil.copyfileobj(source_handle, target_handle)
                if _sha256_file(temporary) != source_sha:
                    raise KaggleDatasetError(
                        f"Local copy failed SHA-256 verification: {relative}."
                    )
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
            verification[relative] = {
                "size_bytes": size_bytes,
                "sha256": source_sha,
                "status": "copied",
            }
            copied += 1

        processed += 1
        if progress_callback is not None and (
            processed % 500 == 0 or processed == total
        ):
            progress_callback(processed, total)

    if not verify_only:
        marker_payload = {
            "dataset_ref": spec["slug"],
            "dataset_key": dataset_key,
            "dataset_version": version,
            "source_root": str(source_root),
            "file_count": len(verification),
            "copied": copied,
            "reused": reused,
            "files": verification,
        }
        marker_tmp = marker_path.with_name(f".{marker_path.name}.tmp")
        with marker_tmp.open("w", encoding="utf-8") as handle:
            json.dump(marker_payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(marker_tmp, marker_path)
    return {
        "dataset_key": dataset_key,
        "dataset_ref": spec["slug"],
        "dataset_version": version,
        "target_root": str(target_root),
        "file_count": len(verification),
        "copied": copied,
        "reused": reused,
        "verify_only": verify_only,
    }


def download_verified_archive_for_slug(
    slug: str,
    destination: str | Path,
    *,
    api: Any | None = None,
) -> Path:
    """Resolve and verify an exact Kaggle slug before reusing or downloading ZIP data."""

    api = api or _create_kaggle_api()
    identity = fetch_dataset_identity(api, slug)
    files = list_dataset_files(api, slug)
    return download_verified_dataset_archive(api, identity, files, destination)


def safe_extract_zip(archive_path: str | Path, destination: str | Path) -> list[Path]:
    """Extract a verified ZIP without traversal, symlink, or overwrite behavior."""

    archive = Path(archive_path)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    root = output.resolve()
    targets: list[tuple[zipfile.ZipInfo, Path]] = []

    try:
        with zipfile.ZipFile(archive) as zipped:
            bad_member = zipped.testzip()
            if bad_member is not None:
                raise KaggleDatasetError(
                    f"ZIP CRC check failed for member {bad_member!r}."
                )
            members = zipped.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise KaggleDatasetError("ZIP contains more members than the safe extraction limit.")
            total_uncompressed_bytes = sum(
                entry.file_size for entry in members if not entry.is_dir()
            )
            if total_uncompressed_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise KaggleDatasetError(
                    "ZIP exceeds the safe uncompressed-size limit."
                )
            for member in members:
                raw_name = member.filename.replace("\\", "/")
                relative = _validate_relative_name(raw_name.rstrip("/") if member.is_dir() else raw_name)
                mode = member.external_attr >> 16
                file_type = stat.S_IFMT(mode)
                allowed_types = {0, stat.S_IFREG, stat.S_IFDIR}
                if file_type not in allowed_types:
                    raise KaggleDatasetError(
                        f"ZIP special-file members are not allowed: {raw_name!r}."
                    )
                target = output.joinpath(*relative.parts).resolve()
                if target != root and root not in target.parents:
                    raise KaggleDatasetError(
                        f"ZIP member escapes extraction directory: {raw_name!r}."
                    )
                if target.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite an existing extraction path: {target}."
                    )
                targets.append((member, target))

            extracted: list[Path] = []
            for member, target in targets:
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("xb") as destination_handle:
                    shutil.copyfileobj(source, destination_handle)
                extracted.append(target)
            return extracted
    except zipfile.BadZipFile as exc:
        raise KaggleDatasetError(f"Invalid ZIP archive: {archive.name}.") from exc


def _download_kaggle_file(
    api: Any,
    identity: KaggleDatasetIdentity,
    remote_file: KaggleFile,
    destination: Path,
) -> Path:
    download_dir = destination / "kaggle-files"
    download_dir.mkdir(parents=True, exist_ok=False)
    try:
        api.dataset_download_file(
            identity.slug,
            remote_file.name,
            path=str(download_dir),
            force=False,
            quiet=True,
            unzip=False,
        )
    except Exception as exc:
        raise KaggleDatasetError(
            f"Kaggle sample file download failed for {remote_file.name} "
            f"({type(exc).__name__})."
        ) from exc

    archives = [
        path for path in download_dir.rglob("*.zip")
        if path.is_file()
    ]
    if len(archives) > 1:
        raise KaggleDatasetError("Kaggle returned multiple wrappers for one sample file.")
    if archives:
        extract_dir = download_dir / "safe-extracted"
        extracted = safe_extract_zip(archives[0], extract_dir)
        candidates = extracted
    else:
        candidates = [
            path
            for path in download_dir.rglob("*")
            if path.is_file()
            and not path.name.endswith(".kaggle-partial")
            and not path.name.endswith(".kaggle-partial.json")
        ]

    matching = [
        path
        for path in candidates
        if path.stat().st_size == remote_file.size_bytes
        and (
            path.name == PurePosixPath(remote_file.name).name
            or path.as_posix().endswith(remote_file.name)
        )
    ]
    if len(matching) != 1:
        raise KaggleDatasetError(
            f"Kaggle sample file did not match the published name and size: {remote_file.name}."
        )
    return matching[0]


def sha256_url(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _validate_face_url(url: str) -> str:
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    if (
        parsed.scheme.lower() != "https"
        or hostname not in FACE_IMAGE_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise KaggleDatasetError("Dataset image URL is not an allowed HTTPS image host.")
    return hostname


def _content_range(response: requests.Response) -> tuple[int, int, int | None] | None:
    value = response.headers.get("Content-Range", "")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", value.strip(), re.IGNORECASE)
    if not match:
        return None
    total = None if match.group(3) == "*" else int(match.group(3))
    return int(match.group(1)), int(match.group(2)), total


def _atomic_json_create(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return stem or "image-sample"


_safe_stem = safe_stem


def _decode_image(path: Path) -> tuple[str, int, int]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            return image.format or "", image.width, image.height
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise KaggleDatasetError("Downloaded bytes are not a decodable raster image.") from exc


def download_image_url(
    url: str,
    destination: str | Path,
    *,
    filename_stem: str,
    session: Any | None = None,
    timeout: tuple[float, float] = (10.0, 60.0),
) -> dict[str, Any]:
    if session is not None:
        return _download_image_url_with_session(
            url,
            destination,
            filename_stem=filename_stem,
            session=session,
            timeout=timeout,
        )
    with requests.Session() as http:
        return _download_image_url_with_session(
            url,
            destination,
            filename_stem=filename_stem,
            session=http,
            timeout=timeout,
        )


def _download_image_url_with_session(
    url: str,
    destination: str | Path,
    *,
    filename_stem: str,
    session: Any,
    timeout: tuple[float, float],
) -> dict[str, Any]:
    """Safely resume, validate, hash, and decode one URL-referenced raster image."""

    output_dir = Path(destination)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(filename_stem)
    partial = output_dir / f"{stem}.part"
    marker = output_dir / f"{stem}.part.json"
    completed_marker = output_dir / f"{stem}.image.json"
    url_digest = sha256_url(url)

    if completed_marker.is_file():
        try:
            completed_data: Any = json.loads(completed_marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KaggleDatasetError("Completed image marker is invalid.") from exc
        if type(completed_data) is not dict:
            raise KaggleDatasetError("Completed image marker is invalid.")
        completed: dict[str, Any] = cast(dict[str, Any], completed_data)
        if completed.get("url_sha256") != url_digest:
            raise KaggleDatasetError(
                "Existing image belongs to a different source URL; refusing to reuse it."
            )
        filename = completed.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise KaggleDatasetError("Completed image marker has an unsafe file name.")
        final_path = output_dir / filename
        if not final_path.is_file():
            raise KaggleDatasetError("Completed image marker refers to a missing file.")
        image_format, width, height = _decode_image(final_path)
        digest = _sha256_file(final_path)
        content_type = str(completed.get("content_type") or "")
        if (
            final_path.stat().st_size != completed.get("size_bytes")
            or digest != completed.get("sha256")
            or IMAGE_CONTENT_TYPES.get(content_type, (None, None))[1] != image_format.upper()
        ):
            raise KaggleDatasetError("Existing cached image failed integrity validation.")
        return {
            "path": str(final_path),
            "size_bytes": final_path.stat().st_size,
            "sha256": digest,
            "content_type": content_type,
            "format": image_format,
            "width": width,
            "height": height,
            "source_host": urlsplit(url).hostname,
            "reused": True,
        }
    if any((output_dir / f"{stem}{extension}").exists() for extension, _ in IMAGE_CONTENT_TYPES.values()):
        raise FileExistsError(f"Refusing to overwrite an existing image sample: {stem}.")

    prior_marker: dict[str, Any] | None = None
    existing_size = 0
    if partial.exists():
        if not marker.is_file():
            raise KaggleDatasetError(
                "Unmarked partial image exists; choose a fresh staging directory."
            )
        try:
            partial_data: Any = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KaggleDatasetError("Partial image resume marker is invalid.") from exc
        if type(partial_data) is not dict:
            raise KaggleDatasetError("Partial image resume marker is invalid.")
        prior_marker = cast(dict[str, Any], partial_data)
        if prior_marker.get("url_sha256") != url_digest:
            raise KaggleDatasetError(
                "Partial image belongs to a different source URL; refusing to append."
            )
        if not prior_marker.get("validator"):
            raise KaggleDatasetError(
                "Source did not provide a resume validator; use a fresh staging directory."
            )
        existing_size = partial.stat().st_size
    elif marker.exists():
        raise KaggleDatasetError(
            "Partial image marker exists without partial data; use a fresh staging directory."
        )

    current_url = url
    headers: dict[str, str] = {}
    if existing_size:
        if prior_marker is None:
            raise KaggleDatasetError("Partial image has no valid resume marker.")
        headers["Range"] = f"bytes={existing_size}-"
        headers["If-Range"] = str(prior_marker["validator"])

    response: Any = None
    for redirect_count in range(6):
        _validate_face_url(current_url)
        try:
            response = session.get(
                current_url,
                headers=headers,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise KaggleDatasetError(
                f"Image request failed ({type(exc).__name__}); resumable bytes are retained."
            ) from exc
        if response.status_code not in {301, 302, 303, 307, 308}:
            break
        location = response.headers.get("Location")
        response.close()
        if not location or redirect_count == 5:
            raise KaggleDatasetError("Image URL exceeded the safe redirect limit.")
        current_url = urljoin(current_url, location)
    else:
        raise KaggleDatasetError("Image URL exceeded the safe redirect limit.")

    if response is None:
        raise KaggleDatasetError("Image host did not return a response.")
    try:
        status = response.status_code
        append = False
        already_complete = False
        start_offset = 0
        total_size: int | None = None
        if status not in {200, 206} and not (existing_size and status == 416):
            raise KaggleDatasetError(
                f"Image host returned HTTP {status}; expected 200 or resumable 206."
            )
        if existing_size and status == 416:
            unsatisfied_range = re.fullmatch(
                r"bytes \*/(\d+)",
                response.headers.get("Content-Range", "").strip(),
                re.IGNORECASE,
            )
            if (
                unsatisfied_range is None
                or int(unsatisfied_range.group(1)) != existing_size
                or prior_marker is None
            ):
                raise KaggleDatasetError("Server rejected an invalid resumed image range.")
            content_type = str(prior_marker.get("content_type") or "")
            if content_type not in IMAGE_CONTENT_TYPES:
                raise KaggleDatasetError("Partial image has an unsupported recorded Content-Type.")
            total_size = existing_size
            validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
            already_complete = True
        else:
            content_type = (
                response.headers.get("Content-Type", "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if content_type not in IMAGE_CONTENT_TYPES:
                raise KaggleDatasetError(
                    f"Unsupported image Content-Type from {urlsplit(current_url).hostname}."
                )
            validator = response.headers.get("ETag") or response.headers.get("Last-Modified")

        if existing_size and status == 206:
            range_info = _content_range(response)
            if range_info is None or range_info[0] != existing_size:
                raise KaggleDatasetError("Server returned an invalid partial-image range.")
            if range_info[2] is None:
                raise KaggleDatasetError("Resumed image response omitted its total size.")
            append = True
            start_offset = existing_size
            total_size = range_info[2]
        elif status == 200:
            total_header = response.headers.get("Content-Length")
            total_size = int(total_header) if total_header and total_header.isdigit() else None
            if existing_size:
                start_offset = 0
        else:
            if not already_complete:
                raise KaggleDatasetError(
                    f"Image host returned HTTP {status}; expected 200 or resumable 206."
                )

        if total_size is not None and total_size > MAX_IMAGE_BYTES:
            raise KaggleDatasetError("Image exceeds the configured sample size limit.")
        if (
            append
            and prior_marker is not None
            and validator
            and validator != prior_marker.get("validator")
        ):
            raise KaggleDatasetError("Image source changed while resuming; refusing to append.")

        marker_data: dict[str, Any] = {
            "url_sha256": url_digest,
            "validator": validator or (prior_marker.get("validator") if prior_marker else None),
            "content_type": content_type,
            "expected_total_bytes": total_size,
        }
        if marker.exists():
            marker.write_text(json.dumps(marker_data, indent=2) + "\n", encoding="utf-8")
        else:
            _atomic_json_create(marker, marker_data)

        transferred = existing_size if already_complete else start_offset
        if not already_complete:
            mode = "ab" if append else "wb"
            with partial.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    transferred += len(chunk)
                    if transferred > MAX_IMAGE_BYTES:
                        raise KaggleDatasetError(
                            "Image exceeds the configured sample size limit."
                        )
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())

        if total_size is not None and transferred != total_size:
            raise KaggleDatasetError(
                f"Image transfer is incomplete ({transferred} of {total_size} bytes); retry to resume."
            )
    finally:
        response.close()

    image_format, width, height = _decode_image(partial)
    expected_format = IMAGE_CONTENT_TYPES[content_type][1]
    if image_format.upper() != expected_format:
        raise KaggleDatasetError("Decoded image format does not match its Content-Type.")
    digest = _sha256_file(partial)
    extension = IMAGE_CONTENT_TYPES[content_type][0]
    final_path = output_dir / f"{stem}{extension}"
    if final_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing image sample: {final_path.name}.")
    try:
        os.link(partial, final_path)
        partial.unlink()
    except FileExistsError:
        raise
    except OSError:
        try:
            with final_path.open("xb") as target, partial.open("rb") as source:
                shutil.copyfileobj(source, target)
            partial.unlink()
        except FileExistsError:
            raise
    _atomic_json_create(
        completed_marker,
        {
            "url_sha256": url_digest,
            "filename": final_path.name,
            "size_bytes": final_path.stat().st_size,
            "sha256": digest,
            "content_type": content_type,
        },
    )
    marker.unlink(missing_ok=True)
    return {
        "path": str(final_path),
        "size_bytes": final_path.stat().st_size,
        "sha256": digest,
        "content_type": content_type,
        "format": image_format,
        "width": width,
        "height": height,
        "source_host": urlsplit(current_url).hostname,
        "reused": False,
    }


def inspect_face_metadata(path: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    required = {"image_id", "image_url", "label", "label_numeric", "dataset_split"}
    label_pairs: Counter[tuple[str, int]] = Counter()
    split_counts: Counter[str] = Counter()
    host_counts: Counter[str] = Counter()
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = sorted(required - set(columns))
        if missing:
            raise KaggleDatasetError(
                f"Face dataset metadata is missing required columns: {', '.join(missing)}."
            )
        for line_number, row in enumerate(reader, start=2):
            label = str(row.get("label") or "").strip().upper()
            try:
                numeric = int(str(row.get("label_numeric") or "").strip())
            except ValueError as exc:
                raise KaggleDatasetError(
                    f"Face metadata has a non-integer label at row {line_number}."
                ) from exc
            expected = {"REAL": 1, "FAKE": 0}.get(label)
            if expected is None or numeric != expected:  # Validates label matches expected numeric encoding
                raise KaggleDatasetError(
                    f"Face metadata label pair is inconsistent at row {line_number}."
                )
            split = str(row.get("dataset_split") or "").strip().lower()
            if split not in {"train", "val", "validation", "test"}:
                raise KaggleDatasetError(
                    f"Face metadata has an unknown split at row {line_number}."
                )
            url = str(row.get("image_url") or "").strip()
            hostname = (urlsplit(url).hostname or "").lower() if url else ""
            if hostname:
                host_counts[hostname] += 1
            label_pairs[(label, numeric)] += 1
            split_counts[split] += 1
            rows.append(
                {
                    "image_id": str(row.get("image_id") or "").strip(),
                    "image_url": url,
                    "label": label,
                    "label_numeric": str(numeric),
                    "dataset_split": split,
                    "source": str(row.get("source") or "").strip(),
                    "fake_method": str(row.get("fake_method") or "").strip(),
                }
            )

    if not rows:
        raise KaggleDatasetError("Face dataset metadata contains no records.")
    source_fields = {
        name: name in columns
        for name in (
            "source",
            "fake_method",
            "source_video_id",
            "video_id",
            "identity_id",
            "generator",
            "prompt",
            "stable_source_id",
        )
    }
    return (
        {
            "columns": columns,
            "record_count": len(rows),
            "label_pairs": {
                f"{label}:{numeric}": count
                for (label, numeric), count in sorted(label_pairs.items())
            },
            "split_counts": dict(sorted(split_counts.items())),
            "image_url_hosts": dict(sorted(host_counts.items())),
            "download_status_column_present": any(
                "download" in name.lower() and "status" in name.lower()
                for name in columns
            ),
            "available_source_fields": source_fields,
            "leakage_safe_group_key_available": bool(
                source_fields["source_video_id"]
                or source_fields["video_id"]
                or source_fields["identity_id"]
                or source_fields["stable_source_id"]
            ),
        },
        rows,
    )


def _decode_kaggle_image(path: Path, expected_size: int) -> dict[str, Any]:
    if path.stat().st_size != expected_size:
        raise KaggleDatasetError(
            f"Downloaded sample size does not match Kaggle metadata for {path.name}."
        )
    image_format, width, height = _decode_image(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "format": image_format,
        "width": width,
        "height": height,
    }


def _dataset_inventory(
    api: Any,
    dataset_key: str,
) -> tuple[KaggleDatasetIdentity, list[KaggleFile], dict[str, Any]]:
    try:
        spec = DATASET_SPECS[dataset_key]
    except KeyError as exc:
        raise KaggleDatasetError(f"Unknown dataset key: {dataset_key}.") from exc
    identity = fetch_dataset_identity(api, spec["slug"])
    if identity.title.casefold() != spec["title"].casefold():
        raise KaggleDatasetError(
            f"Kaggle title does not match the requested dataset for {identity.slug}."
        )
    files = list_dataset_files(api, identity.slug)
    path_parts = [_validate_relative_name(item.name) for item in files]
    metadata_files = [
        item.name
        for item in files
        if PurePosixPath(item.name).suffix.lower() in {".csv", ".json", ".tsv", ".parquet"}
    ]
    class_dirs = sorted(
        {
            part.lower()
            for path in path_parts
            for part in path.parts[:-1]
            if part.lower() in CLASS_DIRECTORY_NAMES
        }
    )
    split_counts: Counter[str] = Counter()
    extension_counts: Counter[str] = Counter()
    for item in files:
        path = PurePosixPath(item.name)
        extension_counts[path.suffix.lower()] += 1
        if len(path.parts) > 1:
            split = path.parts[-2].lower()
            if split in {"train", "validation", "val", "test"}:
                split_counts[split] += 1
    return identity, files, {
        "file_count": len(files),
        "file_payload_bytes": sum(item.size_bytes for item in files),
        "metadata_files": metadata_files,
        "class_directories": class_dirs,
        "split_counts": dict(sorted(split_counts.items())),
        "extension_counts": dict(sorted(extension_counts.items())),
    }


def _write_new_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, default=str)
            handle.write("\n")
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}.") from exc


def _new_sample_directory(staging_dir: Path, dataset_key: str) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    destination = staging_dir / dataset_key / "samples" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def download_sample(
    dataset_key: str,
    *,
    staging_dir: str | Path,
    api: Any | None = None,
    max_url_attempts: int = 5,
) -> dict[str, Any]:
    """Download one bounded sample file per dataset and report its validation."""

    api = api or _create_kaggle_api()
    identity, files, inventory = _dataset_inventory(api, dataset_key)
    output_dir = _new_sample_directory(Path(staging_dir), dataset_key)
    spec = DATASET_SPECS[dataset_key]

    if spec["kind"] == "url_csv":
        remote_csv = next(
            (item for item in files if item.name == spec["csv_name"]),
            None,
        )
        if remote_csv is None:
            raise KaggleDatasetError("Kaggle no longer lists FINAL_DATASET.csv.")
        csv_path = _download_kaggle_file(api, identity, remote_csv, output_dir)
        metadata_summary, records = inspect_face_metadata(csv_path)
        failures: list[str] = []
        sample_result: dict[str, Any] | None = None
        for row in records[:max_url_attempts]:
            try:
                sample_result = download_image_url(
                    row["image_url"],
                    output_dir / "images",
                    filename_stem=row["image_id"],
                )
                sample_result.update(
                    {
                        "image_id": row["image_id"],
                        "source_label": row["label"],
                        "source_numeric_label": int(row["label_numeric"]),
                        "split": row["dataset_split"],
                        "source": row["source"] or None,
                        "fake_method": row["fake_method"] or None,
                    }
                )
                break
            except (KaggleDatasetError, OSError, requests.RequestException) as exc:
                failures.append(type(exc).__name__)
        if sample_result is None:
            raise KaggleDatasetError(
                f"No validated face image could be fetched in {len(failures)} bounded URL attempts."
            )
        report: dict[str, Any] = {
            "dataset_identity": asdict(identity),
            "source_url": f"https://www.kaggle.com/datasets/{identity.slug}",
            "license": identity.license_name,
            "inspection_kind": "one CSV metadata file and one referenced image",
            "metadata": metadata_summary,
            "sample_image": sample_result,
            "failed_url_attempts": len(failures),
            "failure_types": failures,
            "local_archive_identity": "not reused; metadata file fetched from the verified Kaggle slug",
            "staging_directory": str(output_dir),
            "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    else:
        if inventory["metadata_files"] or inventory["class_directories"]:
            label_status = "metadata_or_class_directories_need_schema_review"
        else:
            label_status = "no_published_label_metadata_or_class_directories"
        candidates = [
            item
            for item in files
            if item.name.startswith("ai_generated_images/train/")
            and PurePosixPath(item.name).suffix.lower()
            in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ]
        if not candidates:
            raise KaggleDatasetError("Kaggle does not list a supported train sample image.")
        sample_file = candidates[0]
        sample_path = _download_kaggle_file(api, identity, sample_file, output_dir)
        image_info = _decode_kaggle_image(sample_path, sample_file.size_bytes)
        report = {
            "dataset_identity": asdict(identity),
            "source_url": f"https://www.kaggle.com/datasets/{identity.slug}",
            "license": identity.license_name,
            "file_listing": inventory,
            "sample_image": {
                **image_info,
                "kaggle_relative_path": sample_file.name,
                "label": None,
            },
            "label_status": label_status,
            "supervised_training_blocked": True,
            "staging_directory": str(output_dir),
            "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    _write_new_json(output_dir / "sample-report.json", report)
    return report


def _verified_extraction(
    archive: Path,
    destination: Path,
    identity: KaggleDatasetIdentity,
    files: list[KaggleFile],
) -> list[Path]:
    destination = destination.resolve()
    verification = verify_archive_identity(archive, identity, files)
    marker_path = destination / "_kaggle_extraction.json"
    if destination.exists():
        expected = {item.name: item.size_bytes for item in files}
        actual = {
            path.relative_to(destination).as_posix(): path.stat().st_size
            for path in destination.rglob("*")
            if path.is_file() and path != marker_path
        }
        if actual != expected:
            raise KaggleDatasetError(
                f"Refusing to reuse an incomplete or unverified extraction directory: {destination}."
            )
        if marker_path.is_file():
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise KaggleDatasetError("Extraction marker is invalid.") from exc
            if (
                marker.get("dataset_ref") != identity.slug
                or marker.get("archive_sha256") != verification["archive_sha256"]
                or marker.get("file_listing_sha256") != verification["file_listing_sha256"]
            ):
                raise KaggleDatasetError("Existing extraction marker does not match the archive.")
        else:
            _write_new_json(
                marker_path,
                {
                    "dataset_ref": identity.slug,
                    "dataset_version": identity.version,
                    "archive_sha256": verification["archive_sha256"],
                    "file_listing_sha256": verification["file_listing_sha256"],
                },
            )
        return [
            destination.joinpath(*PurePosixPath(name).parts)
            for name in sorted(expected)
        ]

    extracted = safe_extract_zip(archive, destination)
    actual = {
        path.relative_to(destination).as_posix(): path.stat().st_size
        for path in extracted
    }
    expected = {item.name: item.size_bytes for item in files}
    if actual != expected:
        raise KaggleDatasetError("Extracted files do not match Kaggle's published listing.")
    marker_path = destination / "_kaggle_extraction.json"
    _write_new_json(
        marker_path,
        {
            "dataset_ref": identity.slug,
            "dataset_version": identity.version,
            "archive_sha256": verification["archive_sha256"],
            "file_listing_sha256": verification["file_listing_sha256"],
        },
    )
    return extracted


def download_all(
    dataset_key: str,
    *,
    staging_dir: str | Path,
    api: Any | None = None,
    reuse_archive: str | Path | None = None,
) -> dict[str, Any]:
    """Download and safely extract a complete dataset; this is never run by --sample."""

    api = api or _create_kaggle_api()
    identity, files, inventory = _dataset_inventory(api, dataset_key)
    version_dir = Path(staging_dir) / dataset_key / (
        f"v{identity.version}" if identity.version is not None else "latest"
    )
    version_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = version_dir / "archive"
    if reuse_archive is None:
        archive = download_verified_dataset_archive(api, identity, files, archive_dir)
    else:
        archive = stage_verified_archive(
            reuse_archive,
            archive_dir,
            identity,
            files,
        )
    extraction_dir = version_dir / "extracted"
    extracted = _verified_extraction(archive, extraction_dir, identity, files)
    spec = DATASET_SPECS[dataset_key]

    if spec["kind"] == "url_csv":
        csv_path = extraction_dir / spec["csv_name"]
        metadata_summary, records = inspect_face_metadata(csv_path)
        image_dir = version_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        reused = 0
        failures: Counter[str] = Counter()
        failed_records: list[dict[str, Any]] = []
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        progress_path = version_dir / f"download-progress-{run_id}.jsonl"

        def download_record(row: dict[str, str]) -> dict[str, Any]:
            host = (urlsplit(row["image_url"]).hostname or "").lower()
            record: dict[str, Any] = {
                "image_id": row["image_id"],
                "image_url": row["image_url"],
                "source_host": host,
                "source_label": row["label"],
                "source_numeric_label": int(row["label_numeric"]),
                "split": row["dataset_split"],
            }
            try:
                image_result = download_image_url(
                    row["image_url"],
                    image_dir,
                    filename_stem=row["image_id"],
                )
                status = "reused" if image_result["reused"] else "downloaded"
                record.update(
                    {
                        "status": status,
                        "filename": Path(image_result["path"]).name,
                        "size_bytes": image_result["size_bytes"],
                        "sha256": image_result["sha256"],
                        "format": image_result["format"],
                        "width": image_result["width"],
                        "height": image_result["height"],
                    }
                )
            except (KaggleDatasetError, OSError, requests.RequestException) as exc:
                record.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            return record

        with progress_path.open("x", encoding="utf-8") as progress_log:
            with ThreadPoolExecutor(max_workers=IMAGE_DOWNLOAD_WORKERS) as executor:
                futures = [executor.submit(download_record, row) for row in records]
                for index, future in enumerate(as_completed(futures), start=1):
                    record = future.result()
                    status = record["status"]
                    if status == "downloaded":
                        downloaded += 1
                    elif status == "reused":
                        reused += 1
                    elif status == "failed":
                        failure_type = str(record["error_type"])
                        failures[failure_type] += 1
                        failed_records.append(record.copy())
                    else:
                        raise KaggleDatasetError(
                            f"Image downloader returned an unknown status: {status!r}"
                        )
                    progress_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    progress_log.flush()
                    if index % 100 == 0 or index == len(records):
                        print(
                            f"Dataset A images: {index}/{len(records)} "
                            f"(downloaded={downloaded}, reused={reused}, failed={sum(failures.values())})",
                            flush=True,
                        )
        report: dict[str, Any] = {
            "dataset_identity": asdict(identity),
            "file_listing": inventory,
            "metadata": metadata_summary,
            "archive": {
                "path": str(archive),
                "size_bytes": archive.stat().st_size,
                "sha256": _sha256_file(archive),
            },
            "referenced_images_downloaded": downloaded,
            "referenced_images_reused": reused,
            "referenced_image_failures_by_type": dict(failures),
            "failed_records": failed_records,
            "progress_log": str(progress_path),
            "source_label_mapping": {"REAL": 1, "FAKE": 0},
            "normalized_label_mapping": {"REAL": 0, "FAKE": 1},
            "grouping_metadata": {
                "source_video_id": "unavailable",
                "video_id": "unavailable",
                "identity_id": "unavailable",
                "stable_source_id": "unavailable",
            },
            "staging_directory": str(version_dir),
            "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    else:
        report = {
            "dataset_identity": asdict(identity),
            "file_listing": inventory,
            "extracted_file_count": len(extracted),
            "label_distribution": None,
            "label_status": "not_published",
            "supervised_training_blocked": True,
            "staging_directory": str(version_dir),
            "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    _write_new_json(version_dir / "download-report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    download_parser = subparsers.add_parser("download")
    download_parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_SPECS),
        required=True,
    )
    modes = download_parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--sample", action="store_true")
    modes.add_argument("--all", action="store_true")
    download_parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle"),
    )
    download_parser.add_argument(
        "--reuse-archive",
        type=Path,
        help="Use an already verified local Kaggle archive instead of downloading it again.",
    )

    ingest_parser = subparsers.add_parser(
        "ingest-local",
        help="Copy files from a local source into the staging/local R2 cache with SHA-256 verification.",
    )
    ingest_parser.add_argument(
        "--local-source",
        type=Path,
        required=True,
        help="Local directory to copy files FROM (read-only; never moved or deleted).",
    )
    ingest_parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_SPECS),
        required=True,
    )
    ingest_parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle"),
    )
    ingest_parser.add_argument(
        "--version",
        default="1",
        help="Dataset version directory (default: 1).",
    )
    ingest_parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Re-verify cached files against the source without copying.",
    )
    args = parser.parse_args(argv)

    if args.command == "ingest-local":
        try:
            report = ingest_local_source(
                args.local_source,
                args.dataset,
                staging_dir=args.staging_dir,
                version=args.version,
                verify_only=args.verify_only,
            )
        except (KaggleDatasetError, OSError, ValueError) as exc:
            print(f"Local dataset ingest failed: {exc}")
            return 1
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 0

    try:
        report = (
            download_sample(args.dataset, staging_dir=args.staging_dir)
            if args.sample
            else download_all(
                args.dataset,
                staging_dir=args.staging_dir,
                reuse_archive=args.reuse_archive,
            )
        )
    except (KaggleDatasetError, OSError, ValueError) as exc:
        print(f"Kaggle dataset download failed: {exc}")
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
