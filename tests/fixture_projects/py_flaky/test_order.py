REGISTRY = []


def test_a_victim():
    assert REGISTRY == []


def test_b_polluter():
    REGISTRY.append("x")
    assert REGISTRY
