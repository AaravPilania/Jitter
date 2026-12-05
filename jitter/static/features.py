"""Language-agnostic flakiness features computable from test source alone.

Every feature here is extractable on any repository checkout: no coverage runs,
no CI history and no dataset-specific columns. The same function is used to
build the training set and to score tests at scan time, so there is no
train/serve skew.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List

from .discovery import TestCase

# Smell name -> (python patterns, java patterns)
SMELLS: Dict[str, tuple] = {
    "sleep": (
        [r"\btime\.sleep\(", r"\basyncio\.sleep\(", r"\bsleep\("],
        [r"\bThread\.sleep\(", r"\bTimeUnit\.\w+\.sleep\(", r"\bSystemClock\.sleep\(", r"\bsleep\("],
    ),
    "wall_clock": (
        [r"\bdatetime\.(?:datetime\.)?(?:now|utcnow|today)\(", r"\btime\.time\(", r"\btime\.monotonic\(",
         r"\bdate\.today\(", r"\btime\.perf_counter\("],
        [r"\bSystem\.currentTimeMillis\(", r"\bSystem\.nanoTime\(", r"\b(?:LocalDate|LocalDateTime|Instant|ZonedDateTime|OffsetDateTime|LocalTime)\.now\(",
         r"\bnew\s+Date\(\s*\)", r"\bCalendar\.getInstance\("],
    ),
    "randomness": (
        [r"\brandom\.\w+\(", r"\buuid\.uuid[14]\(", r"\bnp\.random\.", r"\bsecrets\.", r"\bshuffle\("],
        [r"\bnew\s+Random\(", r"\bMath\.random\(", r"\bUUID\.randomUUID\(", r"\bThreadLocalRandom\.", r"\bSecureRandom\b",
         r"\bCollections\.shuffle\("],
    ),
    "network": (
        [r"\brequests\.\w+\(", r"\burllib", r"\bhttp\.client", r"\bsocket\.", r"\baiohttp\.", r"\bhttpx\.",
         r"\blocalhost\b", r"127\.0\.0\.1", r"\bsmtplib\.", r"\bparamiko\.", r"\bwebsocket"],
        [r"\bnew\s+Socket\(", r"\bServerSocket\b", r"\bHttpURLConnection\b", r"\bnew\s+URL\(", r"\bHttpClient\b",
         r"\bRestTemplate\b", r"\bOkHttpClient\b", r"\blocalhost\b", r"127\.0\.0\.1", r"\bInetAddress\.", r"\bDatagramSocket\b"],
    ),
    "concurrency": (
        [r"\bthreading\.", r"\bThread\(", r"\bmultiprocessing\.", r"\bconcurrent\.futures", r"\bThreadPoolExecutor\b",
         r"\bProcessPoolExecutor\b", r"\bLock\(", r"\bQueue\("],
        [r"\bnew\s+Thread\(", r"\bExecutorService\b", r"\bExecutors\.", r"\bCountDownLatch\b", r"\bCyclicBarrier\b",
         r"\bSemaphore\b", r"\bsynchronized\b", r"\bReentrantLock\b", r"\bAtomic\w+\b", r"\bConcurrentHashMap\b",
         r"\bForkJoinPool\b", r"\.parallelStream\("],
    ),
    "async_wait": (
        [r"\basync\s+def\b", r"\bawait\b", r"\basyncio\.", r"\bevent_loop\b", r"\bwait_for\(", r"\bwait_until\b",
         r"\btimeout\s*="],
        [r"\bCompletableFuture\b", r"\bFuture<", r"\.get\(\s*\d+\s*,\s*TimeUnit", r"\bawait\(\)", r"\bAwaitility\b",
         r"\bawaitTermination\(", r"\btimeout\s*="],
    ),
    "file_io": (
        [r"\bopen\(", r"\bos\.remove\(", r"\bos\.makedirs\(", r"\bshutil\.", r"\bpathlib\.", r"\.write_text\(",
         r"\btempfile\.", r"\bos\.path\.exists\(", r"\bos\.listdir\("],
        [r"\bnew\s+File\(", r"\bFiles\.", r"\bFileInputStream\b", r"\bFileOutputStream\b", r"\bFileWriter\b",
         r"\bFileReader\b", r"\bPaths\.get\(", r"\bTemporaryFolder\b", r"\bcreateTempFile\("],
    ),
    "env_global": (
        [r"\bos\.environ\b", r"\bos\.chdir\(", r"\bsys\.path\b", r"\bsys\.modules\b", r"\bglobal\s+\w+",
         r"\bsetattr\(", r"\bimportlib\.reload\(", r"\blocale\.setlocale\("],
        [r"\bSystem\.setProperty\(", r"\bSystem\.getProperty\(", r"\bSystem\.getenv\(", r"\bSystem\.clearProperty\(",
         r"\bLocale\.setDefault\(", r"\bTimeZone\.setDefault\(", r"\bSystem\.setOut\(", r"\bSystem\.setErr\("],
    ),
    "mocking": (
        [r"\bmock\.patch\b", r"@patch\b", r"\bpatch\(", r"\bMagicMock\(", r"\bmonkeypatch\b", r"\bMock\("],
        [r"\bMockito\.", r"\bmock\(", r"@Mock\b", r"\bwhen\(", r"\bPowerMockito\b", r"\bspy\("],
    ),
    "subprocess_db": (
        [r"\bsubprocess\.", r"\bos\.system\(", r"\bPopen\(", r"\bsqlite3\.", r"\bsqlalchemy\b", r"\bcursor\(",
         r"\bredis\.", r"\bpsycopg"],
        [r"\bProcessBuilder\b", r"\bRuntime\.getRuntime\(\)\.exec\(", r"\bDriverManager\.", r"\bConnection\b",
         r"\bjdbc:", r"\bEntityManager\b", r"\bDataSource\b"],
    ),
    "unordered_collection": (
        [r"\bset\(", r"\.keys\(\)", r"\bfrozenset\(", r"\bos\.listdir\(", r"\bglob\.glob\("],
        [r"\bHashMap\b", r"\bHashSet\b", r"\.keySet\(\)", r"\.entrySet\(\)", r"\.values\(\)", r"\bgetDeclaredMethods\(",
         r"\bgetDeclaredFields\(", r"\btoString\(\)"],
    ),
}

FILE_PATTERNS: Dict[str, tuple] = {
    "class_level_setup": (
        [r"\bdef\s+setUpClass\b", r"\bdef\s+setUpModule\b", r"\bdef\s+setup_module\b", r"\bdef\s+setup_class\b",
         r"scope\s*=\s*['\"](?:module|session|class|package)['\"]"],
        [r"@BeforeClass\b", r"@BeforeAll\b", r"@ClassRule\b"],
    ),
    "teardown": (
        [r"\bdef\s+tearDown\b", r"\bdef\s+teardown_\w+\b", r"\byield\b", r"\baddCleanup\(", r"\bdef\s+tearDownClass\b"],
        [r"@After\b", r"@AfterEach\b", r"@AfterClass\b", r"@AfterAll\b", r"\bvoid\s+tearDown\("],
    ),
    "autouse_or_rule": (
        [r"autouse\s*=\s*True"],
        [r"@Rule\b", r"@ExtendWith\b", r"@RunWith\b"],
    ),
    "order_annotation": (
        [r"pytest\.mark\.order", r"pytest\.mark\.run\(", r"pytest\.mark\.dependency"],
        [r"@FixMethodOrder\b", r"@TestMethodOrder\b", r"@Order\("],
    ),
}

_PY_MODULE_STATE = re.compile(r"^(?:[A-Za-z_]\w*)\s*=\s*(?:\[|\{|set\(|dict\(|list\(|[A-Z]\w*\()", re.M)
_JAVA_STATIC_STATE = re.compile(r"\bstatic\s+(?!final\b)(?:[\w<>\[\],]+\s+)+\w+\s*(?:=|;)")
_PY_ASSERT = re.compile(r"\bassert\b|\.assert\w*\(|\bself\.assert\w*\(|pytest\.raises\(")
_JAVA_ASSERT = re.compile(r"\bassert\w*\(|\bverify\(|\bfail\(|\bexpect\w*\(")
_TIMEOUT_DECOR = re.compile(r"pytest\.mark\.timeout|@Test\s*\(\s*timeout|@Timeout\b|pytest\.mark\.flaky|@Flaky|@RetryingTest|@Repeat")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

_COMPILED = {
    k: ([re.compile(p) for p in py], [re.compile(p) for p in jv]) for k, (py, jv) in {**SMELLS, **FILE_PATTERNS}.items()
}

SMELL_NAMES: List[str] = list(SMELLS.keys())
FEATURE_NAMES: List[str] = (
    ["is_java", "loc", "n_asserts", "n_calls", "n_tests_in_file", "file_loc", "in_class",
     "timeout_or_retry_marker", "module_mutable_state", "n_smells", "n_file_smells"]
    + [f"m_{s}" for s in SMELL_NAMES]
    + [f"f_{s}" for s in SMELL_NAMES]
    + [f"f_{p}" for p in FILE_PATTERNS]
)

STOPWORDS = {
    "self", "def", "class", "return", "none", "true", "false", "assert", "import", "from", "the", "and", "for",
    "with", "public", "void", "new", "test", "this", "final", "private", "static", "throws", "exception", "string",
    "int", "null", "equals", "assert_equal", "assertequals", "async", "await", "pass", "not", "args", "kwargs",
}


def _count(patterns, text: str) -> int:
    return sum(len(p.findall(text)) for p in patterns)


def _any(patterns, text: str) -> int:
    return int(any(p.search(text) for p in patterns))


def smell_hits(text: str, language: str) -> Dict[str, int]:
    idx = 1 if language == "java" else 0
    return {s: _count(_COMPILED[s][idx], text) for s in SMELL_NAMES}


@lru_cache(maxsize=256)
def _file_level(fsrc: str, lang_idx: int) -> tuple:
    f_hits = {s: _any(_COMPILED[s][lang_idx], fsrc) for s in SMELL_NAMES}
    f_pats = {p: _any(_COMPILED[p][lang_idx], fsrc) for p in FILE_PATTERNS}
    state = len((_JAVA_STATIC_STATE if lang_idx else _PY_MODULE_STATE).findall(fsrc))
    return f_hits, f_pats, state


def extract_features(test: TestCase) -> Dict[str, float]:
    lang_idx = 1 if test.language == "java" else 0
    src, fsrc = test.source, test.file_source or test.source
    m_hits = smell_hits(src, test.language)
    f_hits, f_pats, state = _file_level(fsrc, lang_idx)
    feats: Dict[str, float] = {
        "is_java": float(test.language == "java"),
        "loc": float(src.count("\n") + 1),
        "n_asserts": float(len((_JAVA_ASSERT if lang_idx else _PY_ASSERT).findall(src))),
        "n_calls": float(src.count("(")),
        "n_tests_in_file": float(test.n_tests_in_file),
        "file_loc": float(fsrc.count("\n") + 1),
        "in_class": float(test.class_name is not None),
        "timeout_or_retry_marker": float(bool(_TIMEOUT_DECOR.search(src))),
        "module_mutable_state": float(state),
    }
    for s in SMELL_NAMES:
        feats[f"m_{s}"] = float(m_hits[s])
        feats[f"f_{s}"] = float(f_hits[s])
    for p in FILE_PATTERNS:
        feats[f"f_{p}"] = float(f_pats[p])
    feats["n_smells"] = float(sum(1 for s in SMELL_NAMES if m_hits[s] > 0))
    feats["n_file_smells"] = float(sum(f_hits.values()))
    return {k: feats[k] for k in FEATURE_NAMES}


def tokens(test: TestCase) -> str:
    """Identifier vocabulary of the test body (camelCase/snake_case split), as in Pinto et al. (MSR 2020)."""
    out = []
    for ident in _IDENT.findall(test.source):
        for part in ident.split("_"):
            for sub in _CAMEL.findall(part):
                low = sub.lower()
                if len(low) >= 3 and low not in STOPWORDS and not low.isdigit():
                    out.append(low)
    return " ".join(out)


def static_causes(test: TestCase) -> List[str]:
    """Human-readable static risk signals present in the test body."""
    hits = smell_hits(test.source, test.language)
    return [s for s in SMELL_NAMES if hits[s] > 0]
