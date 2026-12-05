import random

CALLS = {"n": 0}


def test_coin_flip():
    assert random.random() < 0.6


def test_not_idempotent():
    CALLS["n"] += 1
    assert CALLS["n"] == 1


def test_stable_arithmetic():
    assert sum(range(10)) == 45
