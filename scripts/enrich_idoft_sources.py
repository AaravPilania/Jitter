"""Attach truncated test source to the IDoFT table by rediscovering from the local fetch cache.

Does not hit the network when /tmp/jitter_idoft_repos already holds a project's sparse checkout.
Writes data/processed/idoft_sources.csv.gz with columns project, test_id, source (≤2000 chars).
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jitter.static.discovery import discover_tests  # noqa: E402

CACHE = Path("/tmp/jitter_idoft_repos")
OUT = ROOT / "data" / "processed" / "idoft_sources.csv.gz"


def slug(url: str, sha: str) -> str:
    return re.sub(r"[^\w.-]", "_", url.replace("https://github.com/", "")) + "_" + sha[:10]


def one(project: str, sha: str, language: str):
    dest = CACHE / slug(project, sha)
    if not (dest / ".jitter_ok").exists():
        return []
    rows = []
    for t in discover_tests(dest, language):
        src = (t.source or "")[:2000]
        rows.append({"project": project, "test_id": t.test_id, "source": src})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "data" / "processed" / "idoft_projects.csv")
    meta = meta[meta.status == "ok"]
    jobs = list(meta[["project", "sha", "language"]].itertuples(index=False, name=None))
    print(f"{len(jobs)} cached projects")
    all_rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            all_rows.extend(fut.result())
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}  sources={len(all_rows)}")
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT, index=False, compression="gzip")
    print(f"wrote {OUT} rows={len(df)} nonempty={int((df.source.str.len() > 0).sum())}")


if __name__ == "__main__":
    main()
