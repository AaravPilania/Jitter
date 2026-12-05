from pathlib import Path

from jitter.static import discover_tests
from jitter.static.discovery import TestCase
from jitter.static.features import FEATURE_NAMES, extract_features, static_causes, tokens

FIXTURE = Path(__file__).parent / "fixture_projects" / "py_flaky"


def test_python_discovery_finds_fixture_tests():
    ids = {t.test_id for t in discover_tests(FIXTURE, "python")}
    assert ids == {
        "test_order.py::test_a_victim",
        "test_order.py::test_b_polluter",
        "test_nondeterministic.py::test_coin_flip",
        "test_nondeterministic.py::test_not_idempotent",
        "test_nondeterministic.py::test_stable_arithmetic",
    }


def test_java_discovery_handles_annotations_junit3_and_comments(tmp_path):
    src = tmp_path / "src" / "test" / "java" / "org" / "ex"
    src.mkdir(parents=True)
    (src / "FooTest.java").write_text(
        """package org.ex;
        import org.junit.Test;
        public class FooTest {
            // @Test void commentedOut() {}
            @Test(timeout = 1000)
            public void usesSleep() throws Exception { Thread.sleep(10); assertEquals(1, 1); }
            @org.junit.jupiter.params.ParameterizedTest
            @ValueSource(ints = {1, 2})
            void param(int x) { String s = "@Test void fake() {}"; }
            private void helper() {}
        }
        """)
    (src / "LegacyTest.java").write_text(
        """package org.ex;
        public class LegacyTest extends junit.framework.TestCase {
            public void testOne() { assertTrue(true); }
            public void notATest() {}
        }
        """)
    ids = {t.test_id for t in discover_tests(tmp_path, "java")}
    assert ids == {"org.ex.FooTest.usesSleep", "org.ex.FooTest.param", "org.ex.LegacyTest.testOne"}


def test_features_are_complete_and_detect_smells():
    t = TestCase(test_id="t.py::test_x", language="python", file="t.py", name="test_x", class_name=None,
                 source="def test_x():\n    time.sleep(1)\n    r = requests.get('http://x')\n    assert r.ok\n",
                 file_source="import time, requests\n", n_tests_in_file=1)
    f = extract_features(t)
    assert set(f) == set(FEATURE_NAMES)
    assert f["m_sleep"] >= 1 and f["m_network"] >= 1 and f["n_asserts"] == 1
    assert f["m_randomness"] == 0 and f["m_concurrency"] == 0
    assert {"sleep", "network"} <= set(static_causes(t))
    assert "requests" in tokens(t)
