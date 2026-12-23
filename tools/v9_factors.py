"""Transparent prefix reference and native batch adapter. Zero-based internal labels."""

import ctypes
import json
import math
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.stats import rankdata

CFG = json.loads(Path("configs/v9_factors.json").read_bytes())


def generate(i, n=800):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*CFG["seed"], 2, i])))
    return np.sort(
        rng.permuted(np.broadcast_to(np.arange(35), (n, 35)), axis=1)[:, :5], axis=1
    ).astype(np.int32)


def ties(ids):
    return np.array(
        [np.argsort(np.random.default_rng(20261013 + int(i)).permutation(35)) for i in ids],
        np.int32,
    )


def binary(a):
    x = np.zeros((len(a), 35))
    np.put_along_axis(x, a, 1, axis=1)
    return x


def ranks(values, y):
    if not ((y == 0) | (y == 1)).all() or not (y.sum(1) == 5).all():
        raise ValueError("Bad labels")
    z = rankdata(values, axis=-1) - 18
    return (z * y[:, None]).sum(-1) / np.maximum(1, np.sqrt((z * z).sum(-1) * 30 / 7))


def reference(a, tie):
    x = binary(a)

    def f(w, s=0):
        return x[len(a) - w - s : len(a) - s].mean(0)

    p = 1 / 7
    z = [f(w) for w in [5, 10, 20, 50, 100, len(a)]]
    z += [
        f(5) - f(50),
        (f(100) - p) / np.sqrt(p * (1 - p) / 100),
        f(10) - f(10, 10),
        f(30) - f(30, 30),
        f(20) - f(100),
        np.average(x, axis=0, weights=2.0 ** (-np.arange(len(a))[::-1] / 10)),
        f(10) - 2 * f(10, 10) + f(10, 20),
        f(20) - x.mean(0),
    ]
    gaps = []
    for v in x.T:
        idx = np.flatnonzero(v)
        g = np.diff(idx) - 1
        if not len(g):
            raise ValueError("Incomplete history")
        d = len(a) - 1 - idx[-1]
        gaps.append(
            [
                d,
                g.mean(),
                d / (1 + g.mean()),
                g.std(),
                ((g < d).sum() + 0.5 * (g == d).sum()) / len(g),
                np.quantile(g, 0.9, method="inverted_cdf"),
                g.std() / (1 + g.mean()),
            ]
        )
    d, m, r, s, h, q, cv = np.array(gaps).T
    blocks = x[-100:].reshape(10, 10, 35).mean(1)
    weights = blocks / np.maximum(1e-10, blocks.sum(0))
    z += [
        d,
        m,
        r,
        s,
        h,
        q,
        blocks.std(0),
        cv,
        -np.std([f(5), f(20), f(100)], axis=0),
        -(weights * np.log(np.maximum(1e-20, weights))).sum(0) / np.log(10),
        -np.ptp(x[-200:].reshape(4, 50, 35).mean(1), axis=0),
    ]

    def pair(b):
        w = b.T @ b
        np.fill_diagonal(w, 0)
        return w

    def std(v, k):
        mu = math.comb(5, k) / math.comb(35, k)
        return (v - 200 * mu) / np.sqrt(200 * mu * (1 - mu))

    w = pair(x[-200:])
    last = x[-1]
    diff = pair(x[-100:]) - pair(x[-200:-100])
    triples = Counter(t for b in a[-200:] for t in combinations(sorted(b), 3))
    peaks = np.zeros(35)
    for t, n in triples.items():
        for i in t:
            peaks[i] = max(peaks[i], n)

    def near(v, i):
        row = v[i].copy()
        row[i] = -1
        return set(np.lexsort((tie, -row))[:5])

    u, v = pair(x[-50:]), pair(x[-200:-50])
    j = np.array([len(near(u, i) & near(v, i)) for i in range(35)])
    old = x[-201:-1, a[-1]]
    den = old.sum(0)[:, None]
    trans = np.divide(old.T @ x[-200:], den, out=np.full((5, 35), p), where=den != 0)
    z += [
        w @ last / (5 - last) / 200,
        std(w.max(1), 2),
        -np.sqrt((diff**2).sum(1) / 34) / 100,
        std(peaks, 3),
        np.maximum(std(w, 2), 0).sum(1),
        1 - j / (10 - j),
        trans.mean(0),
    ]
    return np.array(z)


def compute(lib, a, tie, raw=False):
    a = np.ascontiguousarray(a, np.int32)
    tie = np.ascontiguousarray(tie, np.int32)
    n = len(tie)
    if (
        a.shape != (2060 + n, 5)
        or tie.shape != (n, 35)
        or a.min() < 0
        or a.max() > 34
        or not (np.diff(a, axis=1) > 0).all()
    ):
        raise ValueError("Invalid array")
    out = np.empty((n, 32))
    vals = np.empty((n, 32, 35)) if raw else None
    fn = ctypes.CDLL(str(Path(lib).resolve())).screen
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    if (
        fn(a.ctypes.data, tie.ctypes.data, out.ctypes.data, vals.ctypes.data if raw else None, n)
        != 0
    ):
        raise ValueError("Native calculation failed")
    return out, vals
