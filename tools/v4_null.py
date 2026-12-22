"""Fixed family of three retrospective diagnostics under uniform independent draws."""

import csv

import numpy as np
from scipy.stats import binom

from feature_engineering import FRONT_COLS, BACK_COLS, load_dlt_history
from tools.five_plus12_math import front_hit_distribution
from tools.run_v4_audit import write


def draw_null(n, replicate, *, stream):
    zones = []
    for zone, (total, k) in enumerate(((35, 5), (12, 2))):
        seed = np.random.SeedSequence([20261217, stream, replicate, zone])
        rng = np.random.Generator(np.random.PCG64(seed))
        pool = np.broadcast_to(np.arange(1, total + 1), (n, total))
        zones.append(np.sort(rng.permuted(pool, axis=1)[:, :k], axis=1))
    return np.column_stack(zones)


def validate_zone(a, limit, k):
    if (
        a.ndim != 2
        or a.shape[1] != k
        or not np.issubdtype(a.dtype, np.integer)
        or (a < 1).any()
        or (a > limit).any()
        or (a[:, 1:] <= a[:, :-1]).any()
    ):
        raise ValueError("invalid or unsorted balls")


def validate_history(issues, balls):
    if len(issues) != len(balls) or len(set(issues)) != len(issues):
        raise ValueError("issue alignment")
    for a, b in zip(issues, issues[1:]):
        if b != a + 1 and not (b // 1000 == a // 1000 + 1 and b % 1000 == 1):
            raise ValueError("unsorted or missing issue")
    validate_zone(balls[:, :5], 35, 5)
    validate_zone(balls[:, 5:], 12, 2)


def history(path):
    data = load_dlt_history(path)
    issues = data["期数"].to_numpy()
    balls = data[FRONT_COLS + BACK_COLS].to_numpy()
    validate_history(issues, balls)
    if (len(data), issues[0], issues[-1]) != (2860, 7001, 26042):
        raise ValueError("not F1 history")
    return issues, balls


def statistics(front):
    validate_zone(front, 35, 5)
    n = len(front)
    if n < 2:
        raise ValueError("need adjacent draws")
    freq = np.bincount(front.ravel(), minlength=36)[1:] / n
    i, j = np.triu_indices(5, 1)
    codes = (front[:, i].astype(np.int64) - 1) * 35 + front[:, j] - 1
    pairs = np.bincount(codes.ravel(), minlength=35 * 35).reshape(35, 35)[np.triu_indices(35, 1)]
    membership = np.zeros((n, 36), dtype=bool)
    rows = np.arange(n)[:, None]
    membership[rows, front] = True
    overlap = membership[rows[:-1], front[1:]].sum() / (n - 1)
    return np.array([abs(freq - 1 / 7).max(), abs(pairs / n - 10 / 595).max(), overlap - 5 / 7])


def single_strategy_reference(n=800, threshold=19):
    p = front_hit_distribution()
    q = sum(p[k] for k in (3, 4, 5))
    return dict(
        counts=[round(p[i] * 324632) for i in range(6)],
        mean=sum(k * v for k, v in p.items()),
        brier=(1 / 7) * (6 / 7),
        tail=float(binom.sf(threshold - 1, n, q)),
        interval=binom.interval(0.95, n, q),
        n=n,
        threshold=threshold,
        probability=q,
    )


def holm(p):
    p = np.asarray(p)
    order = p.argsort()
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted[order.argsort()]


def wilson(b, n):
    z = 1.959963984540054
    mid = (b + z * z / 2) / (n + z * z)
    half = z * np.sqrt(b * (1 - b / n) + z * z / 4) / (n + z * z)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def compare_null(observed, simulated):
    if (
        simulated.shape[1:] != (3,)
        or not np.isfinite(simulated).all()
        or not np.isfinite(observed).all()
    ):
        raise ValueError("invalid simulation")
    n = len(simulated)
    values = abs(simulated)
    b = (values >= abs(observed)).sum(axis=0)
    p = (b + 1) / (n + 1)
    return dict(
        effect_percentage_points_and_balls=(observed * [100, 100, 1]).tolist(),
        observed=abs(observed).tolist(),
        quantiles=np.quantile(values, [0.025, 0.5, 0.975], axis=0).tolist(),
        b=b.tolist(),
        p=p.tolist(),
        holm=holm(p).tolist(),
        wilson=[wilson(int(k), n) for k in b],
    )


def execute(config, inputs, out, manifest, guard):
    cfg = config["B"]
    _, balls = history(inputs["history"])
    obs = statistics(balls[:, :5])
    n = cfg["smoke" if manifest["smoke"] else "rounds"]
    stream = 0 if manifest["smoke"] else cfg["stream"]
    values = np.empty((n, 3))
    with (out / "null_stats.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["replicate", *cfg["tests"]])
        for r in range(1, n + 1):
            if r % 50 == 1:
                guard()
            values[r - 1] = statistics(draw_null(cfg["n"], r, stream=stream)[:, :5])
            writer.writerow([r, *abs(values[r - 1])])
            manifest["counts"]["rounds"] = r
    result = compare_null(obs, values)
    result.update(
        tests=cfg["tests"],
        stream=stream,
        review=[k for k, p in zip(cfg["tests"], result["holm"]) if p <= cfg["alpha"]],
    )
    write(out / "diagnostics.json", result)
    write(out / "reference.json", single_strategy_reference())
