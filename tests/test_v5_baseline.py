import pytest

from tools.v5_baseline import summarize, verify, check_null, digest


def sample():
    return [(7001+i, f"2007-05-3{i}", (1, 2, 3, 4, 5), (1, 2)) for i in range(2)]


def test_counts_and_identity():
    result = summarize(sample())
    assert sum(result["single"].values()) == 10
    assert sum(result["pair"].values()) == 20
    assert result == summarize(sample()[::-1])


def test_ties():
    targets = summarize(sample())["targets"]
    assert targets["S"]["ids"] == [1] and targets["S"]["ties"] == 5
    assert targets["P"]["ids"] == [1, 2] and targets["P"]["ties"] == 10


@pytest.mark.parametrize("bad", [(7001, "2007-05-31", (1,2,3,4,5), (1,2)),
                                 (7003, "2007-05-31", (1,2,3,4,5), (1,2)),
                                 (7002, "2007-05-31", (1,2,2,4,5), (1,2)),
                                 (7002, "2007-05-30", (1,2,3,4,5), (1,2))])
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        summarize([sample()[0], bad])


def test_corrupt_source(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"x")
    h = digest(path)
    path.write_bytes(b"y")
    with pytest.raises(ValueError):
        verify(path, h)


def test_duplicate_replicate_and_inclusive_tail():
    row = dict(replicate=1, frequency=.2, pair=.1, overlap=-.3)
    assert check_null([row], [.2,.1,.3], 1) == [1,1,1]
    with pytest.raises(ValueError):
        check_null([row, row], [.2,.1,.3], 2)
