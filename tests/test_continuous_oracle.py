from wspnest.__main__ import _oracle_matches


def test_continuous_oracle_checks_each_item_and_requires_coverage():
    names = ["task-1", "task-2"]
    recorded = {"task-1": 0.38, "task-2": 0.65}
    assert _oracle_matches({"task-1": 0.381, "task-2": 0.649}, recorded, names)
    assert not _oracle_matches({"task-1": 0.42, "task-2": 0.61}, recorded, names)
    assert not _oracle_matches({"task-1": 0.38}, recorded, names)
    assert not _oracle_matches(recorded, {"task-1": 0.38}, names)
    assert not _oracle_matches({}, {}, [])
