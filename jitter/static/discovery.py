"""Enumerate test cases (with their source) in Python and Java repositories."""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

SKIP_DIRS = {
    ".git", ".hg", ".tox", ".nox", ".venv", "venv", "env", "node_modules", "build",
    "dist", "target", ".jitter", "__pycache__", ".eggs", "site-packages", ".gradle",
}


@dataclass
class TestCase:
    """A single test method/function found by static discovery."""

    test_id: str          # pytest node id, or package.Class.method for Java
    language: str         # "python" | "java"
    file: str             # path relative to repo root
    name: str             # method / function name
    class_name: Optional[str]
    source: str           # method source (decorators/annotations included)
    file_source: str = field(repr=False, default="")
    n_tests_in_file: int = 0


def _walk(root: Path, suffix: str) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for fn in filenames:
            if fn.endswith(suffix):
                yield Path(dirpath) / fn


# --------------------------------------------------------------------------- Python

def _is_py_test_file(path: Path) -> bool:
    name = path.name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _is_testcase_class(node: ast.ClassDef) -> bool:
    if node.name.startswith("Test"):
        return True
    for base in node.bases:
        text = ast.unparse(base) if hasattr(ast, "unparse") else ""
        if "TestCase" in text:
            return True
    return False


def _py_tests_in_file(root: Path, path: Path) -> List[TestCase]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
    except (SyntaxError, ValueError, OSError):
        return []
    rel = path.relative_to(root).as_posix()
    lines = text.splitlines()

    def segment(node: ast.AST) -> str:
        start = node.lineno
        decos = getattr(node, "decorator_list", [])
        if decos:
            start = min(start, min(d.lineno for d in decos))
        end = getattr(node, "end_lineno", node.lineno)
        return "\n".join(lines[start - 1:end])

    found: List[TestCase] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            found.append(TestCase(f"{rel}::{node.name}", "python", rel, node.name, None, segment(node)))
        elif isinstance(node, ast.ClassDef) and _is_testcase_class(node):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test"):
                    found.append(TestCase(f"{rel}::{node.name}::{sub.name}", "python", rel,
                                          sub.name, node.name, segment(sub)))
    for t in found:
        t.file_source = text
        t.n_tests_in_file = len(found)
    return found


def discover_python(root: Path) -> List[TestCase]:
    tests: List[TestCase] = []
    for path in _walk(root, ".py"):
        if _is_py_test_file(path):
            tests.extend(_py_tests_in_file(root, path))
    return tests


# --------------------------------------------------------------------------- Java

_PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)\s*;", re.M)
_TEST_ANNOT_RE = re.compile(r"@(?:org\.junit\.(?:jupiter\.(?:api|params)\.|experimental\.theories\.)?)?"
                            r"(?:Test|ParameterizedTest|RepeatedTest|Theory|TestFactory|TestTemplate)\b")
_JUNIT3_RE = re.compile(r"\bpublic\s+void\s+(test\w*)\s*\(")
_ANNOT_RE = re.compile(r"\s*@[\w.]+")
_NAME_PAREN_RE = re.compile(r"\b(\w+)\s*\(")


def _strip_java_comments_and_strings(text: str) -> str:
    """Blank out comments and string/char literals (same length) so brace matching is safe."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            j = text.find("\n", i)
            j = n if j == -1 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif c == "/" and nxt == "*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif c in "\"'":
            if text.startswith('"""', i):
                j = text.find('"""', i + 3)
                j = n if j == -1 else j + 3
            else:
                j = i + 1
                while j < n and text[j] != c and text[j] != "\n":
                    j += 2 if text[j] == "\\" else 1
                j = min(j + 1, n)
            for k in range(i + 1, max(i + 1, j - 1)):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def _match_brace(clean: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(clean)):
        ch = clean[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(clean) - 1


def _skip_parens(clean: str, idx: int) -> int:
    """idx points at '('; return index just after the matching ')'."""
    depth = 0
    for i in range(idx, len(clean)):
        if clean[i] == "(":
            depth += 1
        elif clean[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(clean)


def _method_after(clean: str, pos: int):
    """From a position right after a test annotation, return (name, start_of_body_brace) or None."""
    n = len(clean)
    i = pos
    while i < n and clean[i].isspace():
        i += 1
    if i < n and clean[i] == "(":
        i = _skip_parens(clean, i)
    while True:
        m = _ANNOT_RE.match(clean, i)
        if not m:
            break
        i = m.end()
        j = i
        while j < n and clean[j].isspace():
            j += 1
        if j < n and clean[j] == "(":
            i = _skip_parens(clean, j)
    window = clean[i:i + 600]
    stop = min([k for k in (window.find(";"), window.find("{")) if k != -1] or [len(window)])
    m = None
    for cand in _NAME_PAREN_RE.finditer(window, 0, stop + 1):
        m = cand
        break
    if not m:
        return None
    close = _skip_parens(clean, i + m.end() - 1)
    k = close
    while k < n and clean[k] not in "{;":
        k += 1
    if k >= n or clean[k] != "{":
        return None
    return m.group(1), k


def _java_tests_in_file(root: Path, path: Path) -> List[TestCase]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    clean = _strip_java_comments_and_strings(text)
    pkg_m = _PACKAGE_RE.search(clean)
    pkg = pkg_m.group(1) if pkg_m else ""
    cls = path.stem
    fq_class = f"{pkg}.{cls}" if pkg else cls
    rel = path.relative_to(root).as_posix()
    junit3 = re.search(r"\bextends\s+(?:junit\.framework\.)?TestCase\b", clean) is not None

    candidates = []
    for m in _TEST_ANNOT_RE.finditer(clean):
        hit = _method_after(clean, m.end())
        if hit:
            candidates.append((m.start(), hit[0], hit[1]))
    if junit3:
        for m in _JUNIT3_RE.finditer(clean):
            brace = clean.find("{", m.end())
            if brace != -1 and ";" not in clean[m.end():brace]:
                candidates.append((m.start(), m.group(1), brace))

    found: List[TestCase] = []
    seen = set()
    for start, name, brace in sorted(candidates):
        if name in seen or name in {"if", "for", "while", "switch", "catch", "synchronized", "return", "new"}:
            continue
        seen.add(name)
        close_idx = _match_brace(clean, brace)
        found.append(TestCase(f"{fq_class}.{name}", "java", rel, name, fq_class, text[start:close_idx + 1]))
    for t in found:
        t.file_source = text
        t.n_tests_in_file = len(found)
    return found


def discover_java(root: Path) -> List[TestCase]:
    tests: List[TestCase] = []
    for path in _walk(root, ".java"):
        posix = path.as_posix()
        if "/src/test/" in posix or path.name.endswith("Test.java") or path.name.endswith("Tests.java"):
            tests.extend(_java_tests_in_file(root, path))
    return tests


def discover_tests(root: Path, language: Optional[str] = None) -> List[TestCase]:
    root = Path(root).resolve()
    if language == "python":
        return discover_python(root)
    if language == "java":
        return discover_java(root)
    return discover_python(root) + discover_java(root)
