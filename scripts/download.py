"""Download and unpack the dataset into data/raw/. See vinefungi.data.download."""

import argparse
import sys
from pathlib import Path

from vinefungi.data import download as dl

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    zip_path = RAW / dl.ZIP_NAME
    try:
        digest = dl.download(dl.URL, zip_path, dl.EXPECTED_SHA256)
        print(f"{zip_path.name}: {zip_path.stat().st_size} bytes, sha256 {digest}")
        if not (RAW / "extracted").exists():
            dl.extract_nested(zip_path, RAW / "extracted")
    except (dl.DownloadError, dl.UnsafeArchiveError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
