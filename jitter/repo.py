"""Resolve a scan target (local path or git URL, optionally at a revision)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Optional, Tuple

CACHE = Path.home() / ".cache" / "jitter" / "repos"


def _git(args, cwd: Path, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)


def is_url(target: str) -> bool:
    return bool(re.match(r"^(https?://|git@)", target))


def resolve(target: str, rev: Optional[str] = None, cache: Path = CACHE) -> Tuple[Path, dict]:
    """Return (checkout path, metadata). URLs are fetched (depth 1) into a cache dir."""
    if not is_url(target):
        path = Path(target).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{target} is not a directory")
        meta = {"source": str(path)}
        r = _git(["rev-parse", "HEAD"], path)
        if r.returncode == 0:
            meta["sha"] = r.stdout.strip()
        r = _git(["config", "--get", "remote.origin.url"], path)
        if r.returncode == 0:
            meta["url"] = r.stdout.strip()
        return path, meta

    url = target.rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    slug = re.sub(r"[^\w.-]", "_", re.sub(r"^(https?://|git@)", "", url))
    dest = cache / (slug + (f"@{rev[:12]}" if rev else ""))
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        _git(["init", "-q"], dest)
        _git(["remote", "add", "origin", url], dest)
    ref = rev or "HEAD"
    r = _git(["fetch", "-q", "--depth", "1", "origin", ref], dest)
    if r.returncode != 0:
        raise RuntimeError(f"git fetch {url} {ref} failed: {r.stderr.strip()[-300:]}")
    r = _git(["checkout", "-q", "--force", "FETCH_HEAD"], dest)
    if r.returncode != 0:
        raise RuntimeError(f"git checkout failed: {r.stderr.strip()[-300:]}")
    sha = _git(["rev-parse", "HEAD"], dest).stdout.strip()
    return dest, {"source": url, "url": url, "sha": sha}
