"""Fixed blocks for the two frozen endpoints. No adaptive time scans."""
from itertools import combinations

import numpy as np
from scipy.stats import hypergeom

from tools.v4_null import holm


def block_summary(events: np.ndarray, blocks: int = 4) -> list[dict]:
    n = len(events)
    if (events.ndim != 1 or blocks < 2 or n < blocks or n % blocks
            or not np.isin(events, [0,1]).all()):
        raise ValueError("Invalid block or events")
    size = n//blocks
    total = int(events.sum())
    dist = hypergeom(n, total, size)
    lo, hi = map(int, dist.interval(.95))
    rows = []
    for block in np.split(events, blocks):
        count = int(block.sum())
        p = min(1., 2*min(dist.cdf(count), dist.sf(count-1)))
        rows.append(dict(count=count, size=size, lo=lo, hi=hi, p=float(p)))
    return rows


def periods(base):
    rows = base["rows"]
    result = []
    for tag, p0 in (("S", 1/7), ("P", 2/119)):
        t = base["targets"][tag]
        events = np.array([set(t["ids"]).issubset(row[2]) for row in rows])
        if events.sum() != t["count"]:
            raise ValueError("Event mismatch")
        for idx, data in enumerate(block_summary(events)):
            size, count = data["size"], data["count"]
            outside = (t["count"]-count)/(len(rows)-size)
            result.append(dict(key=f"{tag}{idx+1}", start=rows[idx*size][1],
                               end=rows[(idx+1)*size-1][1], **data,
                               raw_pp=100*(count/size-p0), outside_pp=100*(outside-p0)))
    return result


def adjust_family(pairs: list[dict], periods: list[dict]) -> list[dict]:
    expected = {f"{i}-{j}" for i,j in combinations(range(1,36), 2)}
    blocks = {f"{t}{i}" for t in "SP" for i in range(1,5)}
    for items, required in [(pairs, expected), (periods, blocks)]:
        if len(items) != len(required) or {r["key"] for r in items} != required:
            raise ValueError("Invalid test family")
    rows = pairs+periods
    p = [r["p"] for r in rows]
    if not all(0 <= x <= 1 for x in p):
        raise ValueError("Invalid p")
    return [dict(key=r["key"], p=r["p"], holm=float(adj), triggered=bool(adj <= .05))
            for r,adj in zip(rows, holm(p), strict=True)]
