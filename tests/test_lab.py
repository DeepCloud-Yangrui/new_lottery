"""All generated draws are synthetic. Do not contact the official service."""

import json
import numpy as np
import pytest
from lab import model as m, storage as s, evaluation as ev
from tools.v9_factors import reference, ties


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    s.init()
    return tmp_path


def fake(n=300):
    rng = np.random.default_rng(7)
    return [
        dict(
            issue=i + 1,
            day="2020-01-01",
            balls=sorted(rng.choice(35, 5, replace=False).tolist()),
        )
        for i in range(n)
    ]


def history(n=300):
    rows = fake(n)
    for r in rows:
        r["balls"] = [i + 1 for i in r["balls"]] + [1, 9]
    return rows


def test_reference():
    rows = history()
    a = np.array([r["balls"][:5] for r in rows]) - 1
    expected = reference(a, ties([301])[0])
    got = m.features(m.encode(rows), 301)
    np.testing.assert_allclose(
        got[:, :-1], expected[np.array(m.IDS[:-1]) - 1].T, atol=1e-12
    )
    assert got[:, -1].sum() == 5


def test_gaps_and_causality():
    r = history()
    allowed = set(range(1, 301)) - {299}
    feats = m.features(m.encode(r, allowed), 301)
    r[298]["balls"] = [1, 2, 3, 4, 5, 6, 7]
    np.testing.assert_equal(m.features(m.encode(r, allowed), 301), feats)
    assert np.isnan(feats[:, 0]).all()
    assert not np.isnan(feats[:, -1]).any()


def test_fold_model():
    h = history(740)
    x = m.encode(h)
    a = np.stack([m.features(x[:i], h[i]["issue"]) for i in range(201, len(h))])
    met, _ = ev.fold_validation(
        h[201:], a, x[201:], m.DEFAULT, lambda i, k: 5, lambda p: None, 5
    )
    assert met["uniform"]["brier"] == pytest.approx(6 / 49)
    assert met["model"]["n"] == 20 and met["model"]["ci"] is None
    assert met["model"]["full"]["drawdown"] == 127 * 20
    f = m.fit(a, x[201:], m.DEFAULT)
    assert f == m.fit(a, x[201:], m.DEFAULT)
    out = m.prediction(f, h, 741)
    assert len(out["top"]) == 5 and sum(out["p"]) == pytest.approx(5)
    assert 0 < min(out["p"]) <= max(out["p"]) < 1
    with pytest.raises(ValueError):
        m.prediction(f, h, 740)


def test_ledger():
    rr = [
        dict(hits=4, gross_after_tax=6000, random=None, small_random=10),
        dict(hits=2, gross_after_tax=115, random=80, small_random=10),
    ]
    assert ev.ledger(rr, True)["net"] == -149
    assert ev.ledger(rr, False)["net"] == 5851
    rr[1]["gross_after_tax"] = None
    assert "net" not in ev.ledger(rr, True)
    np.testing.assert_allclose(ev.interval(np.ones(115)), [1.0, 1.0])


@pytest.mark.parametrize(
    "params",
    [
        dict(window=5),
        dict(c=0),
        dict(tol=float("nan")),
        dict(factors=[22]),
        dict(iterations=100.1),
        dict(extra=1),
    ],
)
def test_params(params):
    with pytest.raises(ValueError):
        m.config(m.DEFAULT | params)


def item(i=7001, day="2007-05-30"):
    return dict(
        lotteryGameNum=85,
        lotteryDrawNum=i,
        lotteryDrawTime=day,
        lotteryDrawResult="01 02 03 04 05 02 03",
    )


def test_sync(db):
    with s.db(True) as c:
        assert s.publish(c, [item()], 1, "a", [])["added"] == 1
        assert s.publish(c, [item()], 1, "b", [])["repeated"] == 1
        assert s.publish(c, [item(day="2007-05-31")], 1, "c", [])["pending"] == [7001]
    with pytest.raises(ValueError), s.db(True) as c:
        s.publish(c, [item(7003, "2007-06-05")], 2, "d", [])
    with s.db() as c:
        assert s.rows(c)[0]["day"] == "2007-05-30"
        assert len(s.rows(c)) == 1


def populate():
    with s.db(True) as c:
        for i, day in enumerate(
            ["2026-10-31", "2026-11-02", "2026-11-04", "2026-11-07"]
        ):
            c.execute(
                "INSERT INTO draws VALUES(?,?,?,?,?)",
                (7001 + i, day, "[1,2,3,4,5,2,3]", 1, "{}"),
            )


def test_cutoff(db):
    populate()
    with s.db(True) as c:
        base, _ = s.selection(c, [])
        partial, _ = s.selection(c, [7002, 7004])
        assert len(base) == 1 and "balls" not in partial[2]
        c.execute("UPDATE draws SET balls='invalid' WHERE issue=7003")
        assert s.selection(c, [])[0] == base
        assert s.selection(c, [7002, 7004])[0] == partial
        with pytest.raises(ValueError):
            s.selection(c, [7001])
