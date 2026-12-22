"""F1 negative controls. Synthetic training and test labels for every replicate."""

import csv
import hashlib
import json
import os
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import FRONT_COLS, BACK_COLS, build_front_training_dataset
from tools.eval_front_probability import _fit_and_predict_unit, fold_ranges, per_period_brier
from tools.f1_earnings_diagnostic import load_predictions
from tools.v4_null import draw_null, history, wilson
from tools.v4_reconcile import check_f1
from tools.run_v4_audit import write

MODELS = "UFLRN"


def make_dataset(issues, balls, config):
    hist = pd.DataFrame(balls, columns=FRONT_COLS + BACK_COLS)
    hist.insert(0, "期数", issues)
    feat = config["features"]
    x, y, ids = build_front_training_dataset(hist, tuple(feat["windows"]), feat["min_history"])
    if x.shape[1] != 252 or not np.all(y.sum(axis=1) == 5):
        raise ValueError("invalid synthetic features")
    return dict(X=x.astype(float), y=y, issues=ids, history=hist, min_history=feat["min_history"])


def score(models):
    out = {}
    for model in MODELS:
        units = models[model]
        y = np.vstack([u["y"] for u in units])
        p = np.vstack([u["p"] for u in units])
        picks = np.vstack([u["top5"] for u in units])
        if (
            p.shape != (800, 35)
            or y.shape != p.shape
            or picks.shape != (800, 5)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 5, rtol=0, atol=1e-6)
            or picks.min() < 1
            or picks.max() > 35
            or (np.diff(np.sort(picks, axis=1)) == 0).any()
        ):
            raise ValueError("invalid outputs")
        hits = np.take_along_axis(y, picks - 1, axis=1).sum(axis=1)
        out[model + "_hits"] = int((hits >= 3).sum())
        out[model + "_brier"] = float(per_period_brier(p, y).mean())
    out["max_hits"] = max(out[m + "_hits"] for m in MODELS)
    out["best_gain"] = out["U_brier"] - min(out[m + "_brier"] for m in "LRN")
    return out


def replay_one(replicate, issues, config, device, *, stream=2, guard=lambda: None):
    dataset = make_dataset(issues, draw_null(len(issues), replicate, stream=stream), config)
    units = {m: [] for m in MODELS}
    features, predictions = hashlib.sha256(), hashlib.sha256()
    for fold in fold_ranges(config):
        expected = issues[fold["target_index_start"] : fold["target_index_stop"]]
        for m in MODELS:
            guard()
            rec = _fit_and_predict_unit(fold, m, dataset, config, device)
            if (
                not rec
                or rec["candidate"] != m
                or rec["train_end"] >= expected[0]
                or len(expected) != 200
                or not np.array_equal(rec["issues"], expected)
            ):
                raise ValueError(f"incomplete fold {fold['fold']} model {m}")
            if m == "N" and device.startswith("cuda"):
                extras = rec["extras"]
                if (
                    extras["mlp_device"] != device
                    or [r["seed"] for r in extras["mlp_seeds"]]
                    != config["candidates"]["N"]["seeds"]
                ):
                    raise ValueError("MLP training device or seed mismatch")
            rec.pop("_model_obj", None)
            units[m].append(rec)
            features.update("".join(rec["feature_snapshot_hashes"]).encode())
            predictions.update(rec["p"].tobytes())
            predictions.update(np.asarray(rec["top5"], dtype="<i8").tobytes())
    return dict(
        replicate=replicate,
        stream=stream,
        features=features.hexdigest(),
        predictions=predictions.hexdigest(),
        **score(units),
    )


def archived(inputs, issues, balls):
    for name in [
        "feature_engineering.py",
        "tools/eval_front_probability.py",
        "tools/front_probability_models.py",
        "tools/front_probability_mlp.py",
        str(inputs["f1"]),
    ]:
        frozen = subprocess.check_output(["git", "show", "1cbb4d7:" + name])
        if Path(name).read_bytes().replace(b"\r\n", b"\n") != frozen.replace(b"\r\n", b"\n"):
            raise ValueError("F1 implementation changed: " + name)
    records = load_predictions(str(inputs["predictions"].parent))
    check_f1(records, issues[-800:])
    for group in records.values():
        for r, draw in zip(group, balls[-800:]):
            if r["y"] != [int(x in draw[:5]) for x in range(1, 36)]:
                raise ValueError("F1 label mismatch")
    ref = score(records)
    if [ref[m + "_hits"] for m in MODELS] != [11, 11, 8, 7, 19]:
        raise ValueError("F1 hit mismatch")
    for m, target in zip(MODELS, [0.122449, 0.122769, 0.167095, 0.123125, 0.122682]):
        if abs(ref[m + "_brier"] - target) > 0.00000051:
            raise ValueError(f"F1 Brier mismatch {m}")
    return ref


def choose_device():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = {s.strip() for s in visible.split(",")}
        if not all(s.startswith("GPU-") for s in allowed):
            # Enumerate logical ordinals in an isolated process respecting the scheduler mask.
            script = (
                "import torch; print(*[str(torch.cuda.get_device_properties(i).uuid) "
                "for i in range(torch.cuda.device_count())])"
            )
            allowed = {
                "GPU-" + v.removeprefix("GPU-")
                for v in subprocess.check_output([sys.executable, "-c", script], text=True).split()
            }
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for row in info.splitlines():
        idx, uuid, mem, util = [s.strip() for s in row.split(",")]
        if visible is not None and uuid not in allowed:
            continue
        if int(mem) < 256 and int(util) == 0:
            return "cuda:0", uuid
    raise ValueError("no idle GPU")


def execute(config, inputs, out, manifest, guard):
    cfg = config["C"]
    f1 = json.loads(inputs["f1"].read_bytes())
    issues, balls = history(inputs["history"])
    ref = archived(inputs, issues, balls)
    write(out / "historical.json", ref)
    device, uuid = choose_device()
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).removeprefix(
        "GPU-"
    ) != uuid.removeprefix("GPU-"):
        raise ValueError("GPU UUID mismatch")
    manifest.update(
        device=device,
        gpu_uuid=uuid,
        models=cfg["models"],
        training_seeds=f1["candidates"]["N"]["seeds"],
        rf_seed=f1["candidates"]["R"]["random_state"],
        tie_break_seed=f1["probability"]["tie_break_seed"],
    )
    n = cfg["smoke" if manifest["smoke"] else "rounds"]
    stream = 0 if manifest["smoke"] else cfg["stream"]
    metrics = ["max_hits", "best_gain", "N_hits"]
    exceed = dict.fromkeys(metrics, 0)
    with (out / "replays.csv").open("x", encoding="utf8", newline="") as f:
        for i in range(1, n + 1):
            manifest["current_replicate"] = i
            start = time.monotonic()
            row = replay_one(i, issues, f1, device, stream=stream, guard=guard)
            row["seconds"] = time.monotonic() - start
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            manifest["counts"].update(rounds=i, units=20 * i)
            for metric in metrics:
                exceed[metric] += int(row[metric] >= ref[metric])
            print(f"round {i}/{n} {row['seconds']:.1f}s", flush=True)
    if not manifest["smoke"] and n == 99:
        write(
            out / "replay_summary.json",
            {
                k: dict(
                    historical=ref[k],
                    count=b,
                    n=n,
                    tail=(b + 1) / (n + 1),
                    fraction_below=(n - b) / n,
                    wilson=wilson(b, n),
                )
                for k, b in exceed.items()
            },
        )
