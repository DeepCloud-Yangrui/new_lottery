"""Independent V5 evidence check. Run only inside the research server repository."""
import csv
import hashlib
import json
import platform
from pathlib import Path
from math import comb
import numpy as np
from scipy.stats import nchypergeom_fisher
from scipy.special import betainc

assert __import__("hashlib").sha256(platform.node().split(".")[0].lower().encode()).hexdigest() == "a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
root = Path("outputs/v5/v5-01")
def read(p):
    return json.loads(p.read_bytes())
def table(name):
    with (root/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for d in [root, root.parent/"v5-check"]:
    m = read(d/"manifest.json")
    assert m["status"] == "complete"
    for f,h in (m["inputs"] | m["fingerprint"]["source"]).items():
        assert sha(Path(f)) == h
    for f,h in m["artifacts"].items():
        assert sha(d/f) == h
    assert not m["registered"] and m["strict_samples"] == 0

src = Path("outputs/2026-10-13_5plus12_profitability_verification/sources")
pages = sorted(src.glob("official_api_page_*.json"))
assert len(pages) == 30
raw = {}
for i,p in enumerate(pages, 1):
    page = read(p)
    assert page["success"] and int(page["value"]["pageNo"]) == i
    for r in page["value"]["list"]:
        issue = int(r["lotteryDrawNum"])
        if not 7001 <= issue <= 26042:
            continue
        assert issue not in raw and str(r["lotteryGameNum"]) == "85"
        raw[issue] = (r["lotteryDrawTime"], list(map(int, r["lotteryDrawResult"].split())))
with open("data/dlt/data.csv", encoding="utf-8-sig") as f:
    hist = list(csv.DictReader(f))
assert len(raw) == len(hist) == 2860
for row in hist:
    assert raw[int(row["期数"])][1] == [int(row[f"{c}_{i+1}"]) for c,n in [("红球",5),("蓝球",2)] for i in range(n)]
data = [raw[i] for i in sorted(raw)]
assert sorted(data) == data
n = len(data)
x = np.array([[i in r[1][:5] for i in range(1,36)] for r in data],dtype=np.int64)
c = x.T @ x
diag = c.diagonal()
a,b = np.triu_indices(35,1)
peak = np.argmax(abs(c[a,b]*119-2*n))
targets = read(root/"targets.json")
assert targets["S"]["ids"] == [np.argmax(abs(7*diag-n))+1]
assert targets["P"]["ids"] == [a[peak]+1,b[peak]+1]
rows = table("pairs.csv")
assert len(rows) == 595
errors = []
for row in rows:
    i,j = (int(s)-1 for s in row["key"].split("-"))
    l,r,t = int(c[i,i]),int(c[j,j]),int(c[i,j])
    assert [l,r,t] == [int(row[k]) for k in ("a","b","count")]
    # Independent probability implementation.
    prob = nchypergeom_fisher.pmf(np.arange(min(l,r)+1),n,l,r,58/75)
    tail = min(1., 2*prob[:t+1].sum(), 2*prob[t:].sum())
    assert abs(np.dot(prob,np.arange(len(prob))) - float(row["mean"])) < 1e-7
    errors.append(abs(tail-float(row["p"])))
assert max(errors) < 1e-8
blocks = table("periods.csv")
assert len(blocks) == 8
for row in blocks:
    tag,idx = row["key"]
    lo = 715*(int(idx)-1)
    hits = x[:,np.array(targets[tag]["ids"])-1].prod(axis=1)
    k,t = int(hits.sum()),int(hits[lo:lo+715].sum())
    assert t == int(row["count"]) and [data[lo][0],data[lo+714][0]] == [row["start"],row["end"]]
    w = [comb(715,z)*comb(n-715,k-z) for z in range(k+1)]
    assert abs(min(1.,2*min(sum(w[:t+1]),sum(w[t:]))/sum(w))-float(row["p"])) < 1e-10
adj = {row["key"]:float(row["holm"]) for row in table("adjusted.csv")}
assert len(adj) == 603
acc = 0
for j,row in enumerate(sorted(rows+blocks, key=lambda r: float(r["p"]))):
    acc = max(acc, min(1., (603-j)*float(row["p"])))
    assert abs(acc-adj[row["key"]]) < 1e-12
key = next(r["key"] for r in rows if r["target"] == "True")
# Independently invert each upper-tail test by binary search using regularized beta.
ns = np.arange(1,20001)
profiles = {}
for tag,p in [("S",1/7),("P",2/119)]:
    assert targets[tag]["sign"] == 1
    low,high = np.zeros_like(ns),ns+1
    for _ in range(15):
        mid = (low+high)//2
        valid = betainc(mid,ns-mid+1,p) <= .025
        high = np.where(valid,mid,high)
        low = np.where(valid,low,mid)
    profiles[tag] = high
for scenario in read(root/"design.json")["scenarios"]:
    curves = []
    for tag,p in [("S",1/7),("P",2/119)]:
        k = profiles[tag]
        v = np.where(k>ns,0.,betainc(k,ns-k+1,p+targets[tag]["delta"]*scenario["fraction"]))
        assert np.flatnonzero(v>=.8)[0]+1 == scenario["first"][tag]
        curves.append(v>=.8)
    assert np.flatnonzero(curves[0]&curves[1])[0]+1 == scenario["common_n"]
print(json.dumps(dict(pages=len(pages), matched=n, first_block=715, max_pair_p_error=max(errors),
                      raw_pair_adjusted=adj[key], minimum_pair_adjusted=min(adj[r["key"]] for r in rows),
                      triggered_blocks=[r["key"] for r in blocks if adj[r["key"]]<=.05],
                      designs_verified=3, status="verified"), indent=2))
