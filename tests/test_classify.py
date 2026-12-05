from jitter.classify import (NON_IDEMPOTENT, ORDER_DEPENDENT, RANDOMNESS, TIMING, UNKNOWN_NOD,
                             classify, collect_evidence)
from jitter.runners.base import FAILED, PASSED, Execution, RunResult


def run(label, order, outcome, test="t", stress="none", seed=None):
    return RunResult(label, order, stress, seed, [Execution(test, outcome, 0.01)])


def verdict(runs, signals=()):
    ev = collect_evidence(runs, lambda x: x)["t"]
    assert ev.is_flaky
    return classify(ev, list(signals))


def test_order_dependent_victim_confirmed_by_replay():
    v = verdict([run("original", "original", PASSED), run("shuffle-1", "shuffled", FAILED, seed=1),
                 run("shuffle-2", "shuffled", PASSED, seed=2), run("replay-1", "replay", FAILED, seed=1),
                 run("isolated-t", "fixed-subset", PASSED)])
    assert v["cause"] == ORDER_DEPENDENT and v["kind"] == "OD-victim"
    assert "replaying" in v["evidence"][-1]


def test_victim_failing_deterministically_in_subset_is_not_called_nondeterministic():
    runs = [run("original", "original", PASSED), run("isolated-t", "fixed-subset", PASSED)]
    runs += [run(f"targeted-{i}", "fixed-subset", FAILED) for i in range(3)]
    v = verdict(runs)
    assert v["cause"] == ORDER_DEPENDENT and v["kind"] == "OD-victim"


def test_shuffled_failure_that_does_not_replay_is_nondeterministic():
    v = verdict([run("original", "original", PASSED), run("shuffle-1", "shuffled", FAILED, seed=1),
                 run("replay-1", "replay", PASSED, seed=1)], signals=["randomness"])
    assert v["kind"] == "NOD" and v["cause"] == RANDOMNESS


def test_flip_within_fixed_order_uses_static_signal_or_unclear():
    runs = [run("original", "original", PASSED)] + [run(f"targeted-{i}", "fixed-subset", o)
                                                    for i, o in enumerate([PASSED, FAILED, PASSED])]
    assert verdict(runs)["cause"] == UNKNOWN_NOD
    assert verdict(runs, ["sleep"])["cause"] == TIMING


def test_cpu_stress_only_failure_is_timing():
    v = verdict([run("original", "original", PASSED), run("targeted-1", "fixed-subset", PASSED),
                 run("targeted+cpu-1", "fixed-subset", FAILED, stress="cpu")])
    assert v["cause"] == TIMING


def test_non_idempotent_from_repeat_in_session():
    r = RunResult("repeat-in-session", "repeat-in-session", executions=[Execution("t", PASSED, 0), Execution("t", FAILED, 0)])
    v = verdict([run("original", "original", PASSED), r])
    assert v["cause"] == NON_IDEMPOTENT and v["kind"] == "NIO"


def test_brittle_fails_in_original_and_isolation():
    v = verdict([run("original", "original", FAILED), run("isolated-t", "fixed-subset", FAILED),
                 run("shuffle-1", "shuffled", PASSED, seed=1)])
    assert v["kind"] == "OD-brittle"
