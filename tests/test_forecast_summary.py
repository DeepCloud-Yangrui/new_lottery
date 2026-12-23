import hashlib
import json

import pytest
from tools.forecast_summary import summarize_forecasts


def fixture(root, i, front=None, code="a"):
    def save(path, d):
        path.write_text(json.dumps(d), encoding="utf8")

    def snapshot(folder, num, balls):
        path = root / f"{folder}-{i}"
        path.mkdir()
        f = path / "history.csv"
        f.write_text(
            "期数,红球_1,红球_2,红球_3,红球_4,红球_5,蓝球_1,蓝球_2\n"
            + f"{num},"
            + ",".join(map(str, balls))
            + ",01,02\n",
            encoding="utf8",
        )
        return path.name, hashlib.sha256(f.read_bytes()).hexdigest()

    row = dict(
        lotteryGameNum="85",
        lotteryDrawNum=i,
        lotteryDrawResult="",
        lotterySaleBeginTime="2026-10-01 00:00:00",
        lotterySaleEndtime="2026-12-01 21:00:00",
    )
    hist, digest = snapshot("hist", i - 1, [1, 2, 3, 4, 5])
    models = {m: dict(model_id=m, issue=i, top5=[1, 2, 3, 4, 5], p=[1 / 7] * 35) for m in "NFRU"}
    pred = dict(
        issue=i,
        train_end=i - 1,
        records=models,
        created="2026-11-03T00:00:00+08:00",
        front=[1, 2, 3, 4, 5],
        back=list(range(1, 13)),
        sale_before=dict(row=row),
        sale_after=dict(row=row),
        snapshot=hist,
        snapshot_hash=digest,
        code=code * 40,
        config_hash="c" * 64,
    )
    pred["sale_before"]["retrieved"] = "2026-11-02T23:58:00+08:00"
    pred["sale_after"]["retrieved"] = "2026-11-02T23:59:00+08:00"
    save(root / f"{i}.json", pred)
    if front:
        dest, _ = snapshot("out", i, front)
        scores = {m: dict(hits=len(set(front) & set(range(1, 6))), brier=6 / 49) for m in models}
        save(root / f"{i}.result.json", dict(issue=i, front=front, snapshot=dest, scores=scores))
    return pred


def test_summary(tmp_path):
    assert not summarize_forecasts(tmp_path)["groups"]
    fixture(tmp_path, 26126, [1, 6, 7, 8, 9])
    fixture(tmp_path, 26127, [6, 7, 8, 9, 10])
    fixture(tmp_path, 26128, [1, 2, 3, 4, 5], "b")
    fixture(tmp_path, 26129)
    s = summarize_forecasts(tmp_path)
    assert s["counts"] == dict(verified=0, local=3, pending=1, invalid=0)
    assert len(s["groups"]) == 2
    row = next(iter(s["groups"].values()))[-1]["N"]
    assert row["mean_hits"] == 0.5 and row["distribution"] == [1, 1, 0, 0, 0, 0]
    assert row["brier"] == pytest.approx(6 / 49) and row["gain"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "late",
        "naive",
        "duplicate",
        "bad_score",
        "broken",
        "hash",
        "top5",
        "sale",
        "missing",
        "model",
        "duplicate_result",
        "retrieved",
        "reversed",
        "gap",
    ],
)
def test_invalid(tmp_path, case):
    i = 26126
    d = fixture(tmp_path, i, [1, 2, 3, 4, 5])
    p = tmp_path / f"{i}.result.json"
    if case == "model":
        d["records"]["N"]["model_id"] = "U"
    if case == "duplicate_result":
        (tmp_path / f"0{i}.result.json").write_bytes(p.read_bytes())
    if case == "retrieved":
        d["sale_before"]["retrieved"] = "2026-11-02T23:58:00"
    if case == "reversed":
        d["sale_before"]["retrieved"] = d["created"]
    if case == "gap":
        d["train_end"] -= 1
        snap = tmp_path / d["snapshot"] / "history.csv"
        snap.write_bytes(snap.read_bytes().replace(b"26125", b"26124"))
        d["snapshot_hash"] = hashlib.sha256(snap.read_bytes()).hexdigest()
    if case == "late":
        d["created"] = "2026-12-01T21:00:00+08:00"
    if case == "naive":
        d["created"] = "2026-11-03T00:00:00"
    if case == "duplicate":
        (tmp_path / f"0{i}.json").write_text(json.dumps(d))
    if case == "broken":
        p.write_text("{")
    if case == "bad_score":
        p.write_text(p.read_text().replace('"hits": 5', '"hits": 3'))
    if case == "hash":
        d["snapshot_hash"] = "0" * 64
    if case == "top5":
        d["records"]["R"]["top5"] = [1] * 5
    if case == "sale":
        d["sale_before"] = {"row": {}}
    if case == "missing":
        d["snapshot"] = "unavailable"
    (tmp_path / f"{i}.json").write_text(json.dumps(d))
    s = summarize_forecasts(tmp_path)
    assert s["counts"]["invalid"] == 1 and not s["groups"]
