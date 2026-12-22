import json
from pathlib import Path
import numpy as np
import pytest

from tools import v4_replay as v


def test_gpu_respects_visible_set(monkeypatch):
    monkeypatch.setattr(
        v.subprocess,
        "check_output",
        lambda *a, **kw: "0, GPU-a, 1, 0\n1, GPU-b, 0, 0\n2, GPU-c, 8000, 70\n",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b,GPU-c")
    assert v.choose_device() == ("cuda:0", "GPU-b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-c")
    with pytest.raises(ValueError):
        v.choose_device()


def test_replay_units(monkeypatch):
    cfg = json.loads(Path("configs/front_probability_f1.json").read_bytes())
    issues = np.arange(10000, 12860)
    data = {"issues": issues, "y": np.tile([1] * 5 + [0] * 30, (2860, 1))}
    monkeypatch.setattr(v, "make_dataset", lambda *a: data)
    calls = []

    def fake(fold, model, dataset, config, device):
        calls.append((model, fold["fold"]))
        assert dataset is data
        start = fold["target_index_start"]
        return dict(
            candidate=model,
            issues=issues[start : start + 200],
            train_end=issues[start - 1],
            top5=[[1, 2, 3, 4, 5]] * 200,
            p=np.full((200, 35), 1 / 7),
            y=data["y"][:200],
            feature_snapshot_hashes=["f"] * 200,
        )

    monkeypatch.setattr(v, "_fit_and_predict_unit", fake)
    result = v.replay_one(1, issues, cfg, "cpu")
    assert len(set(calls)) == len(calls) == 20
    assert result["max_hits"] == 800
    assert result["best_gain"] == pytest.approx(0.0)
    monkeypatch.setattr(v, "_fit_and_predict_unit", lambda *a: None)
    with pytest.raises(ValueError):
        v.replay_one(1, issues, cfg, "cpu")


def test_target_blind():
    from tools.v4_null import draw_null
    from tools.front_probability_models import fit_candidate, predict_candidate

    cfg = json.loads(Path("configs/front_probability_f1.json").read_bytes())
    issues = np.arange(10000, 10128)
    balls = draw_null(128, 1, stream=0)
    a = v.make_dataset(issues, balls, cfg)
    balls[125:] = draw_null(3, 2, stream=0)
    b = v.make_dataset(issues, balls, cfg)
    assert np.array_equal(a["X"][:6], b["X"][:6])

    def predict(x):
        model = fit_candidate("F", x["X"][:5], x["y"][:5], x["issues"][:5], cfg)
        return predict_candidate(model, x["X"][5:6], x["issues"][5:6], x["history"])[0]

    p, q = predict(a), predict(b)
    assert np.array_equal(p["p"], q["p"]) and p["top5"] == q["top5"]
