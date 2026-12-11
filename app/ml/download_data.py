"""Download the EMSCAD training set used by the detector.

The raw CSV is 50 MB and is git-ignored. This script verifies a SHA-256 so a
silently corrupted or replaced file cannot poison training.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/hoangsonww/Spot-the-Scam-AI-Job-Fraud/master/data/fake_job_postings.csv"
SHA256 = "cec194ca0185a973d9c339d7d83c43d80fb65b2efdcd5f5a7a12c80c85cae3e2"
TARGET = Path(__file__).resolve().parents[2] / "data" / "raw" / "emscad.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and sha256(TARGET) == SHA256:
        print(f"Already present and verified: {TARGET}")
        return

    print(f"Downloading EMSCAD -> {TARGET}")
    urllib.request.urlretrieve(URL, TARGET)
    digest = sha256(TARGET)
    if digest != SHA256:
        TARGET.unlink(missing_ok=True)
        sys.exit(f"Checksum mismatch: {digest}")
    print(f"Verified SHA-256: {digest}")


if __name__ == "__main__":
    main()
