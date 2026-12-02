"""Fetch, verify and unpack the UCI zip. Only ever creates files; never overwrites."""

import hashlib
import http.client
import os
import shutil
import stat
import tempfile
import unicodedata
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = (
    "https://archive.ics.uci.edu/static/public/966/"
    "an+eye+on+the+vine+-+a+dataset+for+fungi+segmentation+in+"
    "microscopic+vine+wood+images.zip"
)
ZIP_NAME = "vine_fungi_uci_966.zip"
EXPECTED_SHA256 = "3ed952bed39715e865ea345b971b723274720932e1efe6c9e7468e4713266281"
MAX_DOWNLOAD_BYTES = 1 * 1024**3
MAX_UNCOMPRESSED_BYTES = 5 * 1024**3
USER_AGENT = "dataset-downloader/1.0"
CHUNK = 1 << 20


class DownloadError(Exception):
    """The archive could not be fetched or is not the expected one."""


class UnsafeArchiveError(Exception):
    """The archive is corrupt or has members that are unsafe to extract."""


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, as hex."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_hash(actual: str, expected: str | None, name: str) -> None:
    """Raise if a hash was pinned and does not match."""
    if expected is not None and actual != expected:
        raise DownloadError(f"{name}: SHA-256 {actual}, expected {expected}")


def download(
    url: str, dest: Path, expected_sha256: str | None, timeout: float = 60
) -> str:
    """Download url to dest unless already present; return the SHA-256.

    An existing dest is verified, never replaced.
    """
    if dest.exists():
        digest = sha256_file(dest)
        check_hash(digest, expected_sha256, f"existing {dest} (left untouched)")
        return digest

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, part_name = tempfile.mkstemp(
        prefix=dest.name + ".", suffix=".part", dir=dest.parent
    )
    part = Path(part_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        digest = hashlib.sha256()
        received = 0
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(request, timeout=timeout) as response,
        ):
            if not response.geturl().startswith(url.split(":", 1)[0] + ":"):
                raise DownloadError(f"redirected to another scheme: {response.geturl()}")
            declared = response.headers.get("Content-Length")
            while chunk := response.read(CHUNK):
                received += len(chunk)
                if received > MAX_DOWNLOAD_BYTES:
                    raise DownloadError("download exceeds the size cap")
                digest.update(chunk)
                out.write(chunk)
        # UCI omits Content-Length, so the zip check below is the real guard there.
        if declared is not None and received != int(declared):
            raise DownloadError(f"truncated: {received} of {declared} bytes")
        check_hash(digest.hexdigest(), expected_sha256, url)
        if not zipfile.is_zipfile(part):
            raise DownloadError("not a complete zip (truncated, or an error page)")
        os.link(part, dest)  # atomic, and fails rather than overwriting
        return digest.hexdigest()
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise DownloadError(f"{url}: {e}") from e
    finally:
        part.unlink(missing_ok=True)


def check_members(
    infos: list[zipfile.ZipInfo], max_bytes: int = MAX_UNCOMPRESSED_BYTES
) -> None:
    """Raise if any member is unsafe or ambiguous to extract."""
    seen: dict[str, str] = {}
    total = 0
    for info in infos:
        name = info.filename
        path = PurePosixPath(name)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or "\0" in info.orig_filename
        ):
            raise UnsafeArchiveError(f"unsafe path: {name!r}")
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise UnsafeArchiveError(f"not a regular file or directory: {name!r}")
        if info.flag_bits & 0x1:
            raise UnsafeArchiveError(f"encrypted member: {name!r}")
        key = unicodedata.normalize("NFC", str(path)).casefold()
        if key in seen:
            raise UnsafeArchiveError(f"names collide: {seen[key]!r}, {name!r}")
        seen[key] = name
        total += info.file_size
        if total > max_bytes:
            raise UnsafeArchiveError(f"uncompressed size exceeds {max_bytes} bytes")


def extract(
    zip_path: Path, dest: Path, max_bytes: int = MAX_UNCOMPRESSED_BYTES
) -> None:
    """Extract zip_path to dest, all or nothing. Refuses an existing dest."""
    if dest.exists():
        raise UnsafeArchiveError(f"{dest} already exists (left untouched)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=dest.name + ".", suffix=".tmp", dir=dest.parent))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            check_members(zf.infolist(), max_bytes)
            if bad := zf.testzip():
                raise UnsafeArchiveError(f"CRC error in {bad!r}")
            zf.extractall(tmp)
        tmp.chmod(0o755)
        tmp.rename(dest)
    except zipfile.BadZipFile as e:
        raise UnsafeArchiveError(f"{zip_path}: {e}") from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def extract_nested(
    zip_path: Path, dest: Path, max_bytes: int = MAX_UNCOMPRESSED_BYTES
) -> None:
    """Extract a zip whose only member is another zip (the UCI layout).

    Both layers get the same checks; dest holds the inner archive's contents.
    """
    if dest.exists():
        raise UnsafeArchiveError(f"{dest} already exists (left untouched)")
    with tempfile.TemporaryDirectory(
        prefix=dest.name + ".", suffix=".outer", dir=zip_path.parent
    ) as tmp:
        outer = Path(tmp) / "outer"
        extract(zip_path, outer, max_bytes)
        files = [p for p in outer.rglob("*") if p.is_file()]
        if len(files) != 1 or not zipfile.is_zipfile(files[0]):
            raise UnsafeArchiveError("expected exactly one nested zip")
        extract(files[0], dest, max_bytes)
