import csv, json, hashlib, itertools, collections, math
from pathlib import Path
from decimal import Decimal
pages=sorted(Path('outputs/2026-10-13_5plus12_profitability_verification/sources').glob('official_api_page_*.json'))
raw={}
dates={}
assert len(pages)==30
for n,page in enumerate(pages,1):
    d=json.loads(page.read_bytes())
    assert d["success"] and int(d["value"]["pageNo"])==n
    for row in d["value"]["list"]:
        assert str(row["lotteryGameNum"])=="85"
        i=int(row["lotteryDrawNum"])
        assert i not in raw
        raw[i]=list(map(int,row["lotteryDrawResult"].split()))
        dates[i]=row["lotteryDrawTime"]
assert len(raw)==2934
def read(path):
    with open(path,encoding="utf-8-sig") as f: return list(csv.DictReader(f))
wide=read("outputs/2026-10-13_5plus12_v3_bonus/data/official_dlt_draws.csv")
hist=read("data/dlt/data.csv")
ids=[int(r['期数']) for r in hist]
assert ids==sorted((i for i in raw if i<=26042),reverse=True)
assert len(wide)==len(raw)==len(set(int(r["issue"]) for r in wide))
def fields(r,names): return [int(r[k]) for k in names]
for r in wide:
    i=int(r["issue"])
    assert raw[i]==fields(r,[f'front_{j}' for j in range(1,6)]+['back_1','back_2'])
    assert dates[i]==r["draw_date"]
for r in hist:
    assert raw[int(r['期数'])]==fields(r,[f'红球_{j}' for j in range(1,6)]+['蓝球_1','蓝球_2'])
front=[raw[i][:5] for i in reversed(ids)]
singles=collections.Counter(itertools.chain.from_iterable(front))
pairs=collections.Counter(pair for f in front for pair in itertools.combinations(f,2))
N=len(ids)
v=[max(abs(singles[i]/N-1/7) for i in range(1,36)),max(abs(pairs[p]/N-10/595) for p in itertools.combinations(range(1,36),2)),abs(sum(len(set(a)&set(b)) for a,b in zip(front,front[1:]))/(N-1)-5/7)]
b=Path("outputs/v4/v4-b-01/B")
report=json.loads((b/"diagnostics.json").read_bytes())
assert v==report['observed']
stats=read(b/"null_stats.csv")
assert [int(r['replicate']) for r in stats]==list(range(1,10000))
assert all(math.isfinite(float(r[k])) for r in stats for k in report["tests"])
assert report["b"]==[sum(float(r[k])>=t for r in stats) for k,t in zip(report['tests'],v)]
a=Path("outputs/v4/v4-a-01/A")
ledger=read(a/"ledger.csv")
assert len(ledger)==len({(r["issue"],r["model"]) for r in ledger})==4000
assert all(Decimal(r['gross'])-Decimal(r['tax'])-132==Decimal(r['profit']) for r in ledger)
diff=read(a/'diff.csv')
assert diff==[r for r in ledger if Decimal(r["eligibility_delta"]) or Decimal(r["precision_delta"])]
assert not json.loads((a/"unresolved.json").read_bytes())
assert len({dates[i] for i in ids})==N
print(json.dumps(dict(pages=len(pages),official=len(raw),frozen=N,unique_dates=N,missing=0,conflicting_balls=0,observed=v,tail_counts=report["b"],ledger=len(ledger),diff=len(diff),duplicates=0),indent=2))
