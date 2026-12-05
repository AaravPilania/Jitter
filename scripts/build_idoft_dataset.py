"""Build a labelled test-level dataset from IDoFT with real test source.

For every IDoFT project we fetch the labelled commit (sparse, blob-filtered
checkout of test sources only), statically discover *all* test methods at that
commit, and label a test flaky if IDoFT lists it for that project.
Unlisted tests are treated as "not known flaky" (positive-unlabelled setting,
the same assumption FlakeFlagger and iDFlakies make).

IDoFT category "ID" (implementation-dependent, found by NonDex) is excluded from
the Java data, because Jitter's detector does not apply NonDex perturbations.

Usage: python scripts/build_idoft_dataset.py [--workers 8] [--limit N]
Output: data/processed/idoft_tests.csv.gz and data/processed/idoft_projects.csv
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jitter.static.discovery import discover_tests  # noqa: E402
from jitter.static.features import FEATURE_NAMES, extract_features, static_causes, tokens  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CACHE = Path("/tmp/jitter_idoft_repos")
PY_NAME_COL = "Pytest Test Name (PathToFile::TestClass::TestMethod or PathToFile::TestMethod)"
JAVA_NAME_COL = "Fully-Qualified Test Name (packageName.ClassName.methodName)"


def _run(args, cwd, timeout=300):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def fetch(url: str, sha: str, language: str) -> Path | None:
    slug = re.sub(r"[^\w.-]", "_", url.replace("https://github.com/", "")) + "_" + sha[:10]
    dest = CACHE / slug
    if (dest / ".jitter_ok").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    patterns = ["*.py", "/pytest.ini", "/setup.cfg", "/tox.ini", "/pyproject.toml"] if language == "python" \
        else ["**/src/test/**", "*Test.java", "*Tests.java", "/pom.xml", "**/pom.xml"]
    try:
        if not (dest / ".git").exists():
            _run(["git", "init", "-q"], dest)
            _run(["git", "remote", "add", "origin", url], dest)
        _run(["git", "config", "core.sparseCheckout", "true"], dest)
        _run(["git", "sparse-checkout", "set", "--no-cone", *patterns], dest)
        r = _run(["git", "-c", "protocol.version=2", "fetch", "-q", "--depth", "1", "--filter=blob:none",
                  "origin", sha], dest, timeout=600)
        if r.returncode != 0:
            return None
        r = _run(["git", "checkout", "-q", "FETCH_HEAD"], dest, timeout=600)
        if r.returncode != 0:
            return None
    except subprocess.TimeoutExpired:
        return None
    (dest / ".jitter_ok").write_text(sha)
    return dest


def norm_py(name: str) -> str:
    return re.sub(r"\[.*\]$", "", name.strip())


def norm_java(name: str) -> str:
    name = re.sub(r"\[.*\]$", "", name.strip())
    return name.replace("$", ".")


def process(url: str, sha: str, language: str, labels: dict) -> tuple[list, dict]:
    info = {"project": url, "sha": sha, "language": language, "labelled": len(labels), "status": "ok"}
    repo = fetch(url, sha, language)
    if repo is None:
        info["status"] = "fetch_failed"
        return [], info
    tests = discover_tests(repo, language)
    info["discovered"] = len(tests)
    if not tests:
        info["status"] = "no_tests_found"
        return [], info

    if language == "python":
        by_id = {norm_py(t.test_id): t for t in tests}

        def lookup(name):
            n = norm_py(name)
            if n in by_id:
                return by_id[n]
            hits = [k for k in by_id if k.endswith("/" + n) or n.endswith("/" + k)]
            return by_id[hits[0]] if len(hits) == 1 else None
    else:
        by_id = {norm_java(t.test_id): t for t in tests}

        def lookup(name):
            return by_id.get(norm_java(name))

    positives = {}
    for name, cat in labels.items():
        t = lookup(name)
        if t is not None:
            positives[t.test_id] = cat
    info["matched"] = len(positives)
    rows = []
    for t in tests:
        feats = extract_features(t)
        rows.append({
            "project": url, "sha": sha, "language": language, "test_id": t.test_id, "file": t.file,
            "flaky": int(t.test_id in positives), "category": positives.get(t.test_id, ""),
            "static_causes": ";".join(static_causes(t)), "tokens": tokens(t), **feats,
        })
    return rows, info


def load_jobs(limit: int | None):
    jobs = []
    py = pd.read_csv(RAW / "idoft_py_data.csv")
    jv = pd.read_csv(RAW / "idoft_pr_data.csv")
    jv = jv[~jv["Category"].astype(str).str.fullmatch("ID")]
    for frame, lang, col in ((py, "python", PY_NAME_COL), (jv, "java", JAVA_NAME_COL)):
        frame = frame.dropna(subset=["Project URL", "SHA Detected", col])
        for url, grp in frame.groupby("Project URL"):
            sha = grp["SHA Detected"].value_counts().index[0]
            labels = {str(r[col]): str(r["Category"]) for _, r in grp.iterrows()}
            jobs.append((url.strip(), sha.strip(), lang, labels))
    jobs.sort(key=lambda j: (j[2], j[0]))
    return jobs[:limit] if limit else jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args.limit)
    print(f"{len(jobs)} IDoFT projects to process")
    all_rows, infos = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                rows, info = fut.result()
            except Exception as e:  # keep going; record the failure
                rows, info = [], {"project": j[0], "sha": j[1], "language": j[2], "status": f"error: {e}"}
            all_rows.extend(rows)
            infos.append(info)
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)} done, {len(all_rows)} tests so far")
    df = pd.DataFrame(all_rows)
    pinfo = pd.DataFrame(infos).sort_values(["language", "project"])
    pinfo.to_csv(OUT / "idoft_projects.csv", index=False)
    df.to_csv(OUT / "idoft_tests.csv.gz", index=False, compression="gzip")
    ok = pinfo[pinfo.status == "ok"]
    print(f"projects ok: {len(ok)}/{len(pinfo)}  tests: {len(df)}  flaky matched: {int(df.flaky.sum()) if len(df) else 0}")
    print(f"labelled IDoFT entries matched to source: {int(ok.matched.sum())}/{int(ok.labelled.sum())}")
    print(f"features: {len(FEATURE_NAMES)}")


if __name__ == "__main__":
    main()
