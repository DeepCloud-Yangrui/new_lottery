"""Frozen F1 input-group ablations, evaluated on all 800 exposed dates."""

import json, sys
from pathlib import Path
import numpy as np
from tools.v9_factors import CFG
from tools.run_v6_profit import table, save
from tools.run_v8_small import PRED, read_csv, load_predictions
from tools.eval_front_probability import build_dataset, fold_ranges, _fit_and_predict_unit
from tools.front_probability_mlp import predict_mlp_candidate


def mask(x, version):
    if x.shape[1] != 252 or version not in range(5):
        raise ValueError("feature layout")
    a, b = CFG["masks"][version]
    z = x.copy()
    z[:, a:b] = 0
    return z


def ci(x, pack):
    x = np.asarray(x)
    if len(x) % 20:
        raise ValueError("incomplete blocks")
    rng = np.random.default_rng(np.random.SeedSequence([*CFG["seed"], pack, 0]))
    starts = rng.integers(len(x), size=(4999, len(x) // 20))
    v = sum(np.roll(x, -j) for j in range(20))
    return np.quantile(v[starts].sum(1) / len(x), [0.025, 0.975]).tolist()


def summarize(k, net, brier, base):
    b = base[0] == 3
    return dict(
        net=float(net.sum()),
        mean=float(net.mean()),
        roi=float(net.mean() / 132),
        k0=int(sum(k == 0)),
        k2=int(sum(k == 2)),
        k3=int(sum(k == 3)),
        brier=float(brier.mean()),
        lost3=int(sum(b & (k != 3))),
        new3=int(sum(~b & (k == 3))),
        base_minus_mean=float(np.mean(base[1] - net)),
        ci=ci(base[1] - net, 30),
        base_minus_brier=float(np.mean(base[2] - brier)),
    )


def ablate(out):
    config = json.loads(Path("configs/front_probability_f1.json").read_bytes())
    data = build_dataset(CFG["history"], config)
    orig = load_predictions(str(PRED.parent))["N"]
    ledger = [r for r in read_csv("outputs/v8/v8-01/ledger.csv") if r["model"] == "N"]
    ids = data["issues"][-800:]
    if not np.array_equal(ids, [r["issue"] for r in orig]) or not np.array_equal(
        ids, [int(r["issue"]) for r in ledger]
    ):
        raise ValueError("Dates")
    pays = np.array([[int(r[f"pay{j}"]) for j in range(6)] for r in ledger]) / 100
    summary = []
    logs = []
    daily = []
    base = {}
    gap = 0
    for v in range(5):
        model = f"M{v}"
        groups = {s: [] for s in ["ensemble", 17, 42, 2026]}
        z = mask(data["X"], v)
        for fold in fold_ranges(config):
            f = fold["fold"]
            unit = _fit_and_predict_unit(fold, "N", dict(data, X=z), config, "cuda:0")
            obj = unit["_model_obj"]
            if (
                unit["train_end"] >= unit["issues"][0]
                or [e["seed"] for e in obj["seeds"]] != [17, 42, 2026]
                or obj["device"] != "cuda:0"
            ):
                raise ValueError("Fold or seeds")
            dates = unit["issues"]
            if not np.array_equal(dates, ids[f * 200 : (f + 1) * 200]):
                raise ValueError("Alignment")
            logs.append(dict(model=model, fold=f, train_end=unit["train_end"], **unit["extras"]))
            for key in groups:
                if key == "ensemble":
                    prob, tops = unit["p"], unit["top5"]
                else:
                    single = dict(obj, seeds=[r for r in obj["seeds"] if r["seed"] == key])
                    rec = predict_mlp_candidate(single, z[-800:][f * 200 : (f + 1) * 200], dates)
                    prob = np.stack([r["p"] for r in rec])
                    tops = [r["top5"] for r in rec]
                if prob.shape != (200, 35) or not np.isfinite(prob).all():
                    raise ValueError("Nonfinite")
                if v == 0 and key == "ensemble":
                    ref = orig[200 * f : 200 * (f + 1)]
                    gap = max(gap, float(np.max(np.abs(prob - np.array([r["p"] for r in ref])))))
                    changed = sum(set(row) != set(r["top5"]) for row, r in zip(tops, ref))
                    if gap > 1e-6 or changed:
                        save(
                            out / "replay_error.json", dict(fold=f, max_gap=gap, top5_diff=changed)
                        )
                        raise ValueError("F1 baseline mismatch")
                y = unit["y"]
                hits = np.take_along_axis(y, np.array(tops) - 1, axis=1).sum(1).astype(int)
                groups[key].append((hits, ((prob - y) ** 2).mean(1)))
            print(model, f, flush=True)
        for key, parts in groups.items():
            k, brier = map(np.concatenate, zip(*parts))
            net = pays[np.arange(800), k] - 132
            if v == 0:
                base[key] = (k, net, brier)
                if key == "ensemble":
                    if (sum(k == 3), sum(k == 0), net.sum()) != (
                        19,
                        369,
                        -75231,
                    ) or not np.array_equal(k, [int(r["k"]) for r in ledger]):
                        raise ValueError("M0 ledger")
                    save(out / "replay.json", dict(max_gap=gap, top5_diff=0, n=800))
            for i in range(800):
                daily.append(
                    dict(
                        model=model,
                        seed=key,
                        issue=int(ids[i]),
                        k=k[i],
                        net=net[i],
                        brier=brier[i],
                    )
                )
            for i in [-1, 0, 1, 2, 3]:
                s = slice(None) if i == -1 else slice(200 * i, 200 * (i + 1))
                summary.append(
                    dict(
                        model=model,
                        seed=key,
                        fold=i,
                        **summarize(k[s], net[s], brier[s], [b[s] for b in base[key]]),
                    )
                )
        save(out / "fits.json", logs)
    table(out, "ablation", summary)
    table(out, "ablation_daily", daily)
