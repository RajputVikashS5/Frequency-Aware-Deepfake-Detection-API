"""Test Cloudflare R2 integration with isolated test artifact."""
import asyncio
import hashlib
import tempfile
import uuid
from pathlib import Path

import sys
from pathlib import Path as _Path
repo_root = _Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.app.r2 import R2ArtifactStore
from backend.app.settings import settings


async def test():
    """Run an isolated R2 integration test."""
    store = R2ArtifactStore(settings)

    # Verify connection
    print("Verifying R2 connection...")
    try:
        store.verify_connection()
        print("R2 connection verified!")
    except Exception as e:
        print(f"R2 verify_connection failed: {type(e).__name__}: {e}")
        return

    # Create a small test file
    test_content = b"SpectraGuard R2 integration test - " + uuid.uuid4().hex.encode()
    sha256 = hashlib.sha256(test_content).hexdigest()
    test_key = f"integration-test/{sha256}.bin"

    tmp_path = Path(tempfile.mktemp(suffix=".bin"))
    download_path = Path(tempfile.mktemp(suffix=".bin"))

    try:
        tmp_path.write_bytes(test_content)

        # Upload
        print(f"Uploading test artifact to {test_key}...")
        result = store.upload_artifact_verified(tmp_path, test_key)
        print(f"Upload result: key={result.key}, size={result.size_bytes}, sha256={result.sha256}")

        # Verify SHA-256
        if result.sha256 != sha256:
            print(f"SHA-256 MISMATCH! Expected {sha256}, got {result.sha256}")
        else:
            print("SHA-256 verified!")

        # Download and verify
        print("Downloading and verifying...")
        store.download_artifact(test_key, download_path)
        downloaded_content = download_path.read_bytes()
        download_sha = hashlib.sha256(downloaded_content).hexdigest()
        print(f"Download result: size={len(downloaded_content)}, sha256={download_sha}")

        if download_sha == sha256:
            print("Download SHA-256 verified!")
        else:
            print(f"Download SHA-256 MISMATCH! Expected {sha256}, got {download_sha}")

        # Clean up - delete the test object
        print("Cleaning up test object...")
        from backend.app.config import settings as s
        client = store._get_client()
        try:
            client.delete_object(Bucket=s.r2_bucket, Key=test_key)
            print("Test object deleted!")
        except Exception as e:
            print(f"Delete failed: {type(e).__name__}: {e}")

    finally:
        for p in [tmp_path, download_path]:
            try:
                p.unlink()
            except:
                pass

asyncio.run(test())
