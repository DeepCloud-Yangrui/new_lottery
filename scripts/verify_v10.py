"""Independent V10 ledger and paired-tail checks. Run from server repository root."""

import csv, json, hashlib, platform, sys
from pathlib import Path
from scipy.stats import beta
from math import isclose, ceil


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit(out):
    assert __debug__ and __import__("hashlib").sha256(platform.node().split(".")[0].lower().encode()).hexdigest() == "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
    m = load(out / "manifest.json")
    assert m["status"] == "complete"
    for p, h in (m["freeze"]["inputs"] | m["freeze"]["source"]).items():
        assert sha(p) == h
    for name, h in m["artifacts"].items():
        assert sha(out / name) == h
    assert len(m["completed"]) == 203
    for j in range(1, 4):
        r = load(out / f"trial{j:03}.json")
        assert r["trial"] and r["index"] == j
    obs = load(out / "round000.json")
    old = rows(Path("outputs/v9/M1/ablation_daily.csv"))
    for v in range(5):
        for seed in ["ensemble", "17", "42", "2026"]:
            data = [r for r in old if r["model"] == f"M{v}" and r["seed"] == seed]
            assert len(data) == 800
            for f in range(4):
                g = data[f * 200 : f * 200 + 200]
                hits, brier = obs["details"][v][seed][f]
                assert hits == sum(a["k"] == "3" for a in g)
                assert abs(brier - sum(float(a["brier"]) for a in g) / 200) < 1e-8
    assert obs["counts"] == [19, 13, 12, 11, 17]
    daily = rows(out / "daily.csv")
    summary = rows(out / "accounts.csv")
    assert len(summary) == 9 and len(daily) == 7200
    for r in summary:
        g = [a for a in daily if a["model"] == r["model"]]
        assert len(g) == 800 and sum(float(a["small"]) for a in g) == float(r["total"])
        assert sum(float(a["full"]) for a in g) == float(r["full_net"])
        for a in rows(out / "limits.csv"):
            if a["model"] != r["model"]:
                continue
            balance = 500
            used = 0
            for x in g[: int(a["n"])]:
                if balance < 132:
                    break
                balance += float(x[a["basis"]])
                used += 1
            assert used == int(a["used"]) and balance - 500 == float(a["balance"]) and balance >= 0
    d = next(r for r in rows(out / "stress.csv") if r["model"] == "N" and r["band"] == "D")
    assert float(d["gap"]) == 34213 and int(d["to2"]) == 117 and int(d["to3"]) == 24
    b = 0
    ts = []
    for i in range(1, 200):
        r = load(out / f"round{i:03}.json")
        assert not r["trial"] and r["index"] == i
        h = [sum(v[0] for v in g["ensemble"]) for g in r["details"]]
        t = h[0] - min(h[1:])
        assert h == r["counts"] and t == r["T"] and h[1:].index(min(h[1:])) + 1 == r["winner"]
        b += int(t >= 8)
        ts.append(t)
    gate = load(out / "gate.json")
    ci = [
        beta.ppf(0.025, b, 200 - b) if b else 0,
        beta.ppf(0.975, b + 1, 199 - b) if b < 199 else 1,
    ]
    assert max(abs(x - y) for x, y in zip(ci, gate["ci"])) < 1e-9
    assert gate["tails"] == b and gate["p"] == (b + 1) / 200
    folds = sum(
        a[0] > c[0] for a, c in zip(obs["details"][0]["ensemble"], obs["details"][3]["ensemble"])
    )
    seeds = sum(
        sum(x[0] for x in obs["details"][0][s]) > sum(x[0] for x in obs["details"][3][s])
        for s in ["17", "42", "2026"]
    )
    assert gate["advance"] == bool(
        ci[1] < 0.05 and (b + 1) / 200 <= 0.05 and folds >= 3 and seeds >= 2
    )
    print(json.dumps(dict(status="verified", b=b, folds=folds, seeds=seeds, gate=gate)))


if __name__ == "__main__":
    audit(Path("outputs/v10") / sys.argv[1])
