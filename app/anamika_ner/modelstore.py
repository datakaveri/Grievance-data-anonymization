"""Model files: pin by hash, verify, fetch from Blob into a local cache.

Why a manifest and not one tarball hash: the model set is two HuggingFace
checkpoints (hundreds of MB each) that are published to Blob as plain files,
not baked into an image. A job pins ONE digest, the sha256 of
`model-manifest.json`; that file lists every model file with its own sha256, so
a single value in the (attested) job config fixes every byte the engine will
load. Files not in the manifest are refused too, because the HF loaders read
whatever sits in the directory.

    model-manifest.json   {"version": 1, "files": {"IndicNER/config.json": "<sha256>", ...}}

Nothing in this module logs; it raises NerError messages that name files and
digests only.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Optional

from .types import NerError

MANIFEST_NAME = "model-manifest.json"
_CHUNK = 1 << 20
_PARALLEL_FILES = 4      # model files fetched at once
_RANGE_STREAMS = 8       # parallel ranged GETs within one file (azure-storage-blob max_concurrency)

# download(blob_url, destination_path): the one place that touches Azure, so
# tests (and any other storage) replace it.
Downloader = Callable[[str, Path], None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(model_dir: Path) -> bytes:
    """Write model-manifest.json for a directory (used when publishing models)."""
    files: Dict[str, str] = {}
    for p in sorted(Path(model_dir).rglob("*")):
        if p.is_file() and p.name != MANIFEST_NAME:
            files[p.relative_to(model_dir).as_posix()] = sha256_file(p)
    raw = json.dumps({"version": 1, "files": files}, sort_keys=True, separators=(",", ":")).encode()
    (Path(model_dir) / MANIFEST_NAME).write_bytes(raw)
    return raw


def _read_manifest(directory: Path, expected_sha256: str) -> Dict[str, str]:
    mpath = directory / MANIFEST_NAME
    if not mpath.is_file():
        raise NerError(f"{MANIFEST_NAME} is missing from the model directory")
    raw = mpath.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise NerError("model manifest digest does not match the pinned sha256")
    try:
        doc = json.loads(raw)
        files = doc["files"]
        if doc.get("version") != 1 or not isinstance(files, dict) or not files:
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise NerError("model manifest is malformed") from None
    for name, digest in files.items():
        parts = Path(name).parts
        if name.startswith("/") or ".." in parts or not isinstance(digest, str) or len(digest) != 64:
            raise NerError(f"model manifest has an unsafe entry: {name!r}")
    return files


def verify_model_dir(model_dir, expected_sha256: str) -> Path:
    """Check a directory against the pinned digest; return it, or raise NerError.

    Fails on a wrong manifest digest, a missing or altered file, an unlisted
    file, or a symlink (it could point outside the verified tree).
    """
    directory = Path(model_dir)
    if not directory.is_dir():
        raise NerError(f"model directory not found: {directory}")
    files = _read_manifest(directory, expected_sha256)
    present = set()
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise NerError(f"symlink in model directory: {p.relative_to(directory)}")
        if p.is_file() and p.name != MANIFEST_NAME:
            present.add(p.relative_to(directory).as_posix())
    extra = present - set(files)
    if extra:
        raise NerError(f"unlisted file in model directory: {sorted(extra)[0]}")
    for name, digest in files.items():
        p = directory / name
        if not p.is_file():
            raise NerError(f"model file missing: {name}")
        if sha256_file(p) != digest:
            raise NerError(f"model file hash mismatch: {name}")
    return directory


def azure_blob_download(blob_url: str, dest: Path) -> None:
    """Download one blob (https://<account>.blob.core.windows.net/<container>/<path>).

    Stubbed out of every test. Uses the pod's managed identity, so there is no
    key or SAS token to carry. azure-* packages are imported here only, because
    most users of the library (Spark images, unit tests) never fetch.
    """
    from azure.storage.blob import BlobClient  # type: ignore

    if "sig=" in blob_url.partition("?")[2]:
        # A read-only SAS in the URL (a peer-pod VM has no managed identity). It authorises by itself.
        client = BlobClient.from_blob_url(blob_url)
    else:
        from azure.identity import DefaultAzureCredential  # type: ignore

        client = BlobClient.from_blob_url(blob_url, credential=DefaultAzureCredential())
    with open(dest, "wb") as fh:
        # One stream per file is slow over a long round trip (a peer-pod VM reaches Blob through its worker):
        # the SDK splits the blob into ranges and fetches them in parallel.
        client.download_blob(max_concurrency=_RANGE_STREAMS).readinto(fh)


def fetch_model(
    blob_ref: str,
    cache_dir,
    expected_sha256: str,
    download: Optional[Downloader] = None,
) -> Path:
    """Download the model set at `blob_ref` (a Blob "folder" URL) into the cache and verify it.

    The manifest is fetched first and checked against the pin BEFORE anything
    else is downloaded, so an operator who swaps the container contents costs
    one small request, not a gigabyte. The cache directory is keyed by the pin;
    a cached copy is re-verified every time (a cache is local disk, which is not
    trusted either). Files land in a temp directory and are renamed into place
    only once the whole set verifies.

    One fetch per cache directory and pin at a time (a file lock): the NER
    actors of one VM, and the pod's prefetch, share the cache. Without the lock
    each downloaded the whole set at once and all but the first failed to rename
    theirs into place. The files are fetched in parallel.
    """
    download = download or azure_blob_download
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    root = Path(cache_dir) / expected_sha256.lower()
    with open(Path(cache_dir) / f".{expected_sha256.lower()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # released when the file closes
        if root.is_dir():
            try:
                return verify_model_dir(root, expected_sha256)
            except NerError:
                shutil.rmtree(root, ignore_errors=True)  # damaged or tampered cache: start over
        base, _, query = blob_ref.partition("?")  # the ref may end in a "?<SAS>" that every file URL must carry
        base = base.rstrip("/")
        suffix = f"?{query}" if query else ""
        tmp = Path(tempfile.mkdtemp(prefix=".fetch-", dir=cache_dir))
        try:
            download(f"{base}/{MANIFEST_NAME}{suffix}", tmp / MANIFEST_NAME)
            files = list(_read_manifest(tmp, expected_sha256))
            for name in files:
                (tmp / name).parent.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=max(1, min(_PARALLEL_FILES, len(files)))) as pool:
                for f in [pool.submit(download, f"{base}/{name}{suffix}", tmp / name) for name in files]:
                    f.result()
            verify_model_dir(tmp, expected_sha256)
            os.replace(tmp, root)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return root
