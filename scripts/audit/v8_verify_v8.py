import csv,json,hashlib,sys,platform
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
assert __debug__ and __import__("hashlib").sha256(platform.node().lower().split('.')[0].encode()).hexdigest()=="a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
root=Path("outputs/v8")
out=root/sys.argv[1]
def read(p):
 with Path(p).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=load(out/"manifest.json")
assert m["status"]=="complete" and m["smoke_sha"]==sha(root/m["trial"]/"manifest.json")
for k in ["inputs","source"]:
 for p,h in m["freeze"][k].items():assert sha(p)==h
for p,h in m["artifacts"].items():assert sha(out/p)==h
rows=read(out/"ledger.csv")
models=read(out/"models.csv")
pools=read(out/"pools.csv")
prev=read("outputs/v4/v4-a-01/A/ledger.csv")
old={(r["model"],r["issue"]):r for r in prev}
assert len(rows)==len(old)==4000
for r in rows:
 prior=old[r["model"],r["issue"]]
 k=int(prior["hits"])
 assert k==int(r["k"]) and F(r["net"])==(F(prior["profit"]) if k<=3 else -132)
 pay=[int(r["pay"+str(j)]) for j in range(6)]
 assert pay[-2:]==[0,0]
 for g in ["dense","greedy"]:
  assert sum(pay[int(k)] for k in r[g+"_hits"])==100*(F(r[g+"_net"])+396)
 if int(r["issue"])%29==0:
  values=[pay[sum(i<int(r["h"]) for i in ix)] for ix in combinations(range(9),5)]
  assert abs(3*(sum(values)/12600-132)-float(r["c2_net"]))<1e-8
for model in models:
 data=[r for r in rows if r["model"]==model["model"]]
 assert len(data)==800 and sum(F(x["net"]) for x in data)==F(model["total"])
 for p in pools:
  if p["model"]==model["model"]:
   assert abs(sum(float(r[p["method"]+"_net"]) for r in data)-float(p["total"]))<1e-5
states=read("outputs/v7/v7-01/state_check.csv")
seq=defaultdict(list)
for i in range(0,len(states),6):
 values=[int(a["floor_net_cents"]) for a in states[i:i+4]]+[0,0]
 seq["history"].append(values)
 seq[states[i]["cell"]]=[values]*30
exact=load(out/"exact.json")
assert set(exact)==set(seq)
N=324632
weights=[142506,137025,40600,4350,150,1]
for key,series in exact.items():
 hist={0:1}
 for t,(r,pay) in enumerate(zip(series,seq[key],strict=True),1):
  # Keep all balances, even when stopped or guaranteed positive.
  change=Counter()
  for w,v in zip(weights,pay):change[v-13200]+=w
  dst=defaultdict(int)
  for b,v in hist.items():
   if b < -36800:dst[b]+=v*N
   else:
    for delta,w in change.items():dst[b+delta]+=v*w
  hist=dst
  den=N**t
  assert sum(hist.values())==den and min(hist)>=-50000
  assert F(sum(v for b,v in hist.items() if b>0),den)==F(r["profit"])
  assert F(sum(v for b,v in hist.items() if b< -36800),den)==F(r["cannot_next"])
  assert F(sum(b*v for b,v in hist.items()),den*100)==F(r["expected_net"])
print(json.dumps(dict(verified=True,ledger=len(rows),pools=len(pools),risk=sum(len(a) for a in exact.values()))))
