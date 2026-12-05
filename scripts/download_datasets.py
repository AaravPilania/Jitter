"""Download the public labelled flaky-test datasets used by Jitter.

* IDoFT - International Dataset of Flaky Tests (Lam et al.; TestingResearchIllinois/idoft)
* FlakeFlagger - Alshammari et al., ICSE 2021 (Zenodo record 5014076)

Writes the files to data/raw/ and their SHA-256 digests to data/raw/MANIFEST.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

SOURCES = {
    "idoft_pr_data.csv": "https://raw.githubusercontent.com/TestingResearchIllinois/idoft/main/pr-data.csv",
    "idoft_py_data.csv": "https://raw.githubusercontent.com/TestingResearchIllinois/idoft/main/py-data.csv",
    "idoft_gr_data.csv": "https://raw.githubusercontent.com/TestingResearchIllinois/idoft/main/gr-data.csv",
    "flakeflagger_test_features.csv": "https://zenodo.org/records/5014076/files/test_features.csv?download=1",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force: bool = False) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        dest = RAW / name
        if force or not dest.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)
        manifest[name] = {"url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size}
        print(f"  {name}: {manifest[name]['bytes']} bytes")
    manifest["_generated"] = datetime.now(timezone.utc).isoformat()
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))
