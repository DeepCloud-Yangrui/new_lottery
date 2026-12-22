"""Paired MLP negative controls. No historical jackpot substitution."""

import hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, binom
from tools.v9_ablation import mask, predict_mlp_candidate
from tools.v4_replay import make_dataset, fold_ranges, _fit_and_predict_unit
from tools.v4_null import history
from tools.run_v5_audit import require_server
from tools.run_v8_small import PRED, load_predictions, read_csv
from tools.run_v6_profit import save
from tools.v10_boundary import accounts

CFG = json.loads(Path("configs/v10_replay.json").read_bytes())


def generate(i, trial=False):
    zones = []
    for zone, (n, k) in enumerate([(35, 5), (12, 2)]):
        seed = np.random.SeedSequence([*CFG["seed"], 102 if trial else 2, i, zone])
        rng = np.random.Generator(np.random.PCG64(seed))
        pool = np.broadcast_to(np.arange(1, n + 1), (2860, n))
        zones.append(np.sort(rng.permuted(pool, axis=1)[:, :k]))
    return np.column_stack(zones)


def stat(h):
    if len(h) != 5 or any(i < 0 or i > 800 for i in h):
        raise ValueError("five versions required")
    diff = [h[0] - x for x in h[1:]]
    return max(diff), diff.index(max(diff)) + 1


def decision(values, folds, seeds):
    if len(values) != 199:
        raise ValueError("incomplete")
    b = sum(int(v >= 8) for v in values)
    ci = binomtest(b, 199).proportion_ci(0.95)
    p = (b + 1) / 200
    return dict(
        tails=b,
        p=p,
        ci=list(ci),
        positive_folds=folds,
        positive_seeds=seeds,
        advance=bool(p <= 0.05 and ci.high < 0.05 and folds >= 3 and seeds >= 2),
        quantiles=np.quantile(values, [0.025, 0.5, 0.975]).tolist(),
    )


def sensitivity():
    b = max(i for i in range(10) if binomtest(i, 199).proportion_ci(0.95).high < 0.05)
    return dict(
        max_b=b, power={str(q): float(binom.cdf(b, 199, q)) for q in (0.01, 0.02, 0.05, 0.1)}
    )


def forecast(seconds, n, remaining):
    return len(seconds) == 3 and min(seconds) > 0 and max(seconds) * n * 1.2 <= remaining


def metrics(k, y, p):
    return [int((k == 3).sum()), float(((y - p) ** 2).mean())]


def replay(i, trial=False, out=None):
    require_server()
    cfg = json.loads(Path("configs/front_probability_f1.json").read_bytes())
    ids, balls = history("data/dlt/data.csv")
    if i:
        balls = generate(i, trial)
    else:
        original = load_predictions(str(PRED.parent))["N"]
    ds = make_dataset(ids, balls, cfg)
    features = hashlib.sha256(ds["X"].tobytes()).hexdigest()
    preds = hashlib.sha256()
    records = {}
    summary = []
    gap = 0.0
    for v in range(5):
        version = f"M{v}"
        z = mask(ds["X"], v)
        groups = {s: [] for s in ["ensemble", *CFG["training"]]}
        scores = {str(k): [] for k in groups}
        for fold in fold_ranges(cfg):
            f = fold["fold"]
            u = _fit_and_predict_unit(fold, "N", dict(ds, X=z), cfg, "cuda:0")
            obj = u["_model_obj"]
            s = slice(200 * f, 200 * (f + 1))
            if (
                not np.array_equal(u["issues"], ids[-800:][s])
                or u["train_end"] >= u["issues"][0]
                or obj["device"] != "cuda:0"
                or [r["seed"] for r in obj["seeds"]] != CFG["training"]
            ):
                raise ValueError("Fold, device or seeds")
            y = u["y"]
            for seed in groups:
                if seed == "ensemble":
                    p, tops = u["p"], u["top5"]
                    if not i and not v:
                        ref = original[s]
                        gap = max(gap, float(np.abs(p - np.stack([r["p"] for r in ref])).max()))
                        if gap > 1e-6 or any(
                            set(a) != set(b["top5"]) for a, b in zip(tops, ref, strict=True)
                        ):
                            raise ValueError("Baseline changed")
                else:
                    single = dict(obj, seeds=[r for r in obj["seeds"] if r["seed"] == seed])
                    rec = predict_mlp_candidate(single, z[-800:][s], u["issues"])
                    p = np.stack([r["p"] for r in rec])
                    tops = [r["top5"] for r in rec]
                if (
                    p.shape != (200, 35)
                    or not np.isfinite(p).all()
                    or any(len(set(a)) != 5 or min(a) < 1 or max(a) > 35 for a in tops)
                ):
                    raise ValueError("Prediction")
                k = np.take_along_axis(y, np.asarray(tops) - 1, axis=1).sum(1).astype(int)
                preds.update(p.tobytes())
                preds.update(k.tobytes())
                groups[seed].append(k)
                scores[str(seed)].append(metrics(k, y, p))
        for key, parts in groups.items():
            records[version, str(key)] = np.concatenate(parts)
        summary.append(scores)
        if i == 0:
            print("historical", version, flush=True)
    h = [sum(r[0] for r in g["ensemble"]) for g in summary]
    t, j = stat(h)
    directions = [summary[0]["ensemble"][f][0] - summary[j]["ensemble"][f][0] for f in range(4)]
    seeds = [
        sum(r[0] for r in summary[0][str(s)]) - sum(r[0] for r in summary[j][str(s)])
        for s in CFG["training"]
    ]
    if not i:
        prior = read_csv("outputs/v9/M1/ablation_daily.csv")
        if len(prior) != 16000 or h != CFG["observed"]:
            raise ValueError("V9 totals")
        for key, k in records.items():
            g = [r for r in prior if (r["model"], r["seed"]) == key]
            if [int(r["issue"]) for r in g] != ids[-800:].tolist() or [
                int(r["k"]) for r in g
            ] != k.tolist():
                raise ValueError("V9 records")
        accounts(out, ids[-800:], records)
        rows = read_csv(out / "daily.csv")
        for v in range(5):
            old = [
                float(r["net"]) for r in prior if r["model"] == f"M{v}" and r["seed"] == "ensemble"
            ]
            cur = [float(r["small"]) for r in rows if r["model"] == (f"M{v}" if v else "N")]
            if old != cur or (not v and sum(cur) != -75231):
                raise ValueError("Net amounts")
    return dict(
        index=i,
        trial=trial,
        counts=h,
        T=t,
        winner=j,
        fold_delta=directions,
        seed_delta=seeds,
        max_gap=gap if not i else None,
        features=features,
        predictions=preds.hexdigest(),
        details=summary,
    )
