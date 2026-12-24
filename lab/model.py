"""Shared logistic model. Never read the database or resolve a label implicitly."""

import warnings
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from tools.front_probability_models import apply_sum_constraint, top5_from_probabilities
from tools.v9_factors import ties

SEED = 20261221
IDS = [1, 3, 5, 6, 10, 12, 15, 19, 22, 24, 26, 28, 31, 32, 0]
LABELS = [
    "近5期频率",
    "近20期频率",
    "近100期频率",
    "历史频率",
    "30期频率差",
    "加权频率",
    "当前遗漏",
    "遗漏百分位",
    "间隔波动",
    "分布熵",
    "上期共现",
    "邻居稳定性",
    "邻居变化",
    "跨期转移",
    "上期出现",
]
PAIRS = [(0, 3), (15, 22), (10, 31)]
DEFAULT = dict(
    factors=IDS, interactions=[0, 1, 2], c=0.1, iterations=500, tol=1e-4, window=0
)
WARM = 201


def config(raw):
    if not isinstance(raw, dict) or set(raw) != set(DEFAULT):
        raise ValueError("参数清单不完整")
    for field, allowed in (("factors", IDS), ("interactions", range(3))):
        a = raw[field]
        if (
            type(a) is not list
            or any(type(i) is not int or i not in allowed for i in a)
            or len(a) != len(set(a))
        ):
            raise ValueError("未知或重复因子")
    if not raw["factors"] or any(
        not set(PAIRS[j]) <= set(raw["factors"]) for j in raw["interactions"]
    ):
        raise ValueError("请保留交互项需要的基础因子")
    for k, lo, hi in (("c", 0.01, 10), ("iterations", 100, 2000), ("tol", 1e-6, 0.001)):
        if type(raw[k]) not in (int, float) or not lo <= raw[k] <= hi:
            raise ValueError("参数超出范围 " + k)
    if (
        type(raw["iterations"]) is not int
        or type(raw["window"]) is not int
        or raw["window"] not in (0, 1000, 2000)
    ):
        raise ValueError("无效的训练窗口或迭代次数")
    return {
        **raw,
        "factors": [i for i in IDS if i in raw["factors"]],
        "interactions": sorted(raw["interactions"]),
    }


def encode(rows, allowed=None):
    x = np.zeros((len(rows), 35))
    for i, row in enumerate(rows):
        if allowed is not None and row["issue"] not in allowed:
            x[i] = np.nan
        else:
            x[i, np.asarray(row["balls"][:5]) - 1] = 1
    return x


def features(x, issue):
    """x contains strictly earlier draws. A masked row retains its calendar position."""
    if len(x) < WARM:
        raise ValueError("不足 201 期预热历史")
    out = np.full((len(IDS), 35), np.nan)
    for j, n in enumerate((5, 20, 100, len(x))):
        out[j] = x[-n:].mean(0)
    out[4] = x[-30:].mean(0) - x[-60:-30].mean(0)
    out[5] = np.average(x, axis=0, weights=2.0 ** (-np.arange(len(x))[::-1] / 10))
    unknown = np.flatnonzero(np.isnan(x[:, 0]))
    for j, v in enumerate(x.T):
        pos = np.flatnonzero(v == 1)
        if not len(pos) or (len(unknown) and unknown[-1] > pos[-1]):
            continue
        d = len(v) - 1 - pos[-1]
        out[6, j] = d
        if len(pos) >= 2 and not len(unknown):
            g = np.diff(pos) - 1
            out[7, j] = ((g < d).sum() + 0.5 * (g == d).sum()) / len(g)
            out[8, j] = g.std() / (1 + g.mean())
    w = x[-100:].reshape(10, 10, 35).mean(1)
    w /= np.maximum(w.sum(0), 1e-10)
    out[9] = -(w * np.log(np.maximum(w, 1e-20))).sum(0) / np.log(10)
    out[14] = x[-1]
    if not np.isnan(x[-200:, 0]).any():

        def pair(v):
            a = v.T @ v
            np.fill_diagonal(a, 0)
            return a

        out[10] = pair(x[-200:]) @ x[-1] / (5 - x[-1]) / 200
        diff = pair(x[-100:]) - pair(x[-200:-100])
        out[11] = -np.sqrt((diff**2).sum(1) / 34) / 100
        tie = ties([issue])[0]

        def near(v):
            p = pair(v)
            np.fill_diagonal(p, -1)
            ix = np.lexsort((np.broadcast_to(tie, p.shape), -p))[:, :5]
            z = np.zeros_like(p)
            np.put_along_axis(z, ix, 1, axis=1)
            return z

        common = (near(x[-50:]) * near(x[-200:-50])).sum(1)
        out[12] = 1 - common / (10 - common)
        if not np.isnan(x[-201, 0]):
            old = x[-201:-1, x[-1] == 1]
            den = old.sum(0)[:, None]
            out[13] = np.divide(
                old.T @ x[-200:], den, out=np.full((5, 35), 1 / 7), where=den != 0
            ).mean(0)
    return out.T


def design(x, params, prep=None):
    cols = [IDS.index(k) for k in params["factors"]]
    a = x[:, cols]
    missing = np.isnan(a)
    if prep is None:
        if missing.all(0).any():
            raise ValueError("存在全空因子，请检查训练历史")
        m = np.nanmedian(a, axis=0)
        filled = np.where(missing, m, a)
        sd = filled.std(0)
        prep = dict(
            median=m.tolist(),
            mean=filled.mean(0).tolist(),
            scale=np.where(sd < 1e-10, 1, sd).tolist(),
        )
    z = (np.where(missing, prep["median"], a) - prep["mean"]) / prep["scale"]
    labels = [LABELS[i] for i in cols]
    parts = [z, missing.astype(float)]
    names = labels + [k + "缺失" for k in labels]
    for k in params["interactions"]:
        i, j = [params["factors"].index(t) for t in PAIRS[k]]
        parts.append((z[:, i] * z[:, j])[:, None])
        names.append(labels[i] + " × " + labels[j])
    return np.column_stack(parts), prep, names


def fit(matrix, y, params):
    p = config(params)
    start = -p["window"]
    a, prep, names = design(matrix[start:].reshape(-1, len(IDS)), p)
    lr = LogisticRegression(
        C=p["c"],
        max_iter=p["iterations"],
        tol=p["tol"],
        solver="lbfgs",
        random_state=SEED,
    )
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr.fit(a, y[start:].reshape(-1))
    return dict(
        params=p,
        prep=prep,
        coef=lr.coef_[0].tolist(),
        bias=lr.intercept_[0].item(),
        names=names,
        steps=int(lr.n_iter_[0]),
        count=len(a) // 35,
        seed=SEED,
    )


def infer(model, feat):
    x, _, _ = design(feat, model["params"], model["prep"])
    contrib = x * model["coef"]
    probs = apply_sum_constraint(expit(contrib.sum(1) + model["bias"]))
    return probs, contrib


def prediction(model, rows, target):
    if rows[-1]["issue"] >= target:
        raise ValueError("目标期必须晚于输入")
    return _projection(model, rows, target, target)


def simulation(model, rows):
    # No verified target. Break ties deterministically using the input boundary.
    return _projection(model, rows, None, rows[-1]["issue"])


def _projection(model, rows, target, tie_key):
    p, c = infer(model, features(encode(rows), tie_key))
    return dict(
        issue=target,
        through=rows[-1]["issue"],
        p=p.tolist(),
        top=top5_from_probabilities(p, tie_key),
        names=model["names"],
        contributions=c.tolist(),
    )
