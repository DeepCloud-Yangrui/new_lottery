"""Regression tests for selection, snapshot changes, and isolation."""

import json
import sqlite3

import numpy as np
import pytest
from lab import admin, evaluation as ev, model as m, storage as s


def test_cutoff_does_not_change_fit(monkeypatch):
    rng = np.random.default_rng(77)
    h = [
        dict(
            issue=i + 1,
            day=s.CUTOFF if i < 275 else "2026-11-02",
            balls=(rng.choice(35, 5, replace=False) + 1).tolist() + [2, 3],
        )
        for i in range(278)
    ]
    monkeypatch.setattr(ev, "fold_validation", lambda *a: ({}, {}))

    def fitted():
        base = [r for r in h if r["day"] <= s.CUTOFF]
        return ev.train(base, m.DEFAULT, None, lambda _: None)[0]

    f = fitted()
    p = m.prediction(f, h[:275], 276)
    for r in h[275:]:
        r["balls"] = [1, 2, 3, 4, 5, 1, 2]
    assert f == fitted()
    assert p == m.prediction(f, h[:275], 276)


def test_download_rejects_changed_page(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    s.init()
    page = {
        "success": True,
        "value": {"pageNo": 2, "total": 1, "pages": 1, "list": [{}]},
    }
    monkeypatch.setattr(s, "fetch_page", lambda *args, **kw: page)
    with pytest.raises(ValueError, match="当前页面"):
        s.download(lambda _: None)
    page["value"].update(
        pageNo=1,
        list=[
            dict(
                lotteryGameNum=85,
                lotteryDrawNum=7001,
                lotteryDrawTime="2007-05-30",
                lotteryDrawResult="1 2 3 4 5 1 2",
            )
        ],
    )
    monkeypatch.setattr(
        s, "get", lambda _: {"value": {"dlt": {"lotteryDrawNum": 7002}}}
    )
    with pytest.raises(ValueError, match="独立接口"):
        s.download(lambda _: None)
    with s.db() as c:
        assert s.rows(c) == []


def test_database_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    s.init()
    with s.db(True) as c:
        s.record(c, [7001], "查看", "test")
    admin.backup()
    with sqlite3.connect(next((tmp_path / "backups").glob("*.sqlite"))) as conn:
        assert conn.execute("SELECT kind FROM events").fetchone() == ("查看",)


@pytest.mark.parametrize(
    "day,nums",
    [
        ("2007-05-30", "1 1 3 4 5 1 3"),
        ("2007-05-30", "1 2 3 4 5 1 13"),
        ("2006-05-30", "1 2 3 4 5 1 2"),
    ],
)
def test_invalid_draw(day, nums):
    with pytest.raises(ValueError):
        s.unpack(
            dict(
                lotteryDrawNum=7001,
                lotteryGameNum=85,
                lotteryDrawTime=day,
                lotteryDrawResult=nums,
            )
        )


def test_historical_prizes_stay_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    s.init()
    with s.db() as c:
        money = ev.payouts(c, 26116)
        assert money(26067, 3) == 875
        assert money(26058, 3) == 1470
        assert money(26117, 3) is None
