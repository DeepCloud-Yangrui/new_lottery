import pytest
from tools.run_v8_small import execute, observe, read_csv


def test_smoke(tmp_path):
    assert execute(tmp_path, True)["ledger"] == 80
    assert len(read_csv(tmp_path / "risk.csv")) == 4


def test_reject_bad():
    with pytest.raises(ValueError):
        observe({"p": [1] * 35}, [0] * 6, set())
