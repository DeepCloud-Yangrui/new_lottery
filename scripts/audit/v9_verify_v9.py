import sys,json,csv,platform,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from collections import defaultdict
assert __debug__ and __import__("hashlib").sha256(platform.node().lower().split('.')[0].encode()).hexdigest()=="a79f6b674bd50bbc5f513961a10ad4a0166c4f48a425633c4853ad59589616c8"
root=Path('outputs/v9')
n,m,s=[root/k for k in ['N1','M1','S2']]
def read(path):
 with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for d in (n,m,s):
 manifest=load(d/'manifest.json')
 assert manifest["status"]=="complete"
 for k,h in manifest["artifacts"].items():assert sha(d/k)==h
 for k,h in (manifest['freeze']['source']|manifest['freeze']['inputs']).items():assert sha(k)==h
obs=np.load(n/'observed.npz')
v=obs['values']
orig=[json.loads(a) for a in next(Path('outputs').glob('f1*/predictions.jsonl')).read_text().splitlines()]
orig=sorted([r for r in orig if r['candidate']=='N'],key=lambda r:r['issue'])
y=np.array([r['y'] for r in orig])
assert np.array_equal(obs['ids'],[r['issue'] for r in orig])
z=rankdata(v,axis=2)-18
q=np.einsum('ijk,ik->ij',z,y-1/7)/np.maximum(1,np.linalg.norm(z,axis=-1)*np.sqrt(30/7))
assert np.max(abs(q-obs['ic']))<1e-12
null=np.load(n/'null.npy')
assert np.array_equal(null,np.concatenate([np.load(p) for p in sorted(n.glob('batch*.npy'))]))
p=(np.count_nonzero(abs(null[:,0])>=abs(q.mean(0)),axis=0)+1)/10000
p[7]=1
idx=np.argsort(p)
adj=np.minimum(1,np.maximum.accumulate((p[idx]*np.arange(32,0,-1))))[np.argsort(idx)]
r=read(s/'screen.csv')
np.testing.assert_allclose(adj,[float(x["holm"]) for x in r])
assert adj.min()>.05 and load(s/'gate.json')['n']==0
old=read(Path('outputs/v8/v8-01/ledger.csv'))[:800]
pay=np.array([[int(a['pay'+str(k)]) for k in range(6)] for a in old])/100-132
daily=read(s/'daily.csv')
assert len(daily)==51200
tie=np.array([np.argsort(np.random.default_rng(20261013+int(i)).permutation(35)) for i in obs['ids']])
econ=read(s/'economics.csv')
for i,e in enumerate(econ):
 a=daily[i*800:i*800+800]
 sign=-1 if e['direction']=='high' else 1
 j=int(e['id'][1:])-1
 # Stable secondary sort, then stable primary sort
 o=np.argsort(tie,axis=1)
 ix=np.take_along_axis(o,np.argsort(sign*np.take_along_axis(v[:,j],o,axis=1),axis=1,kind='stable'),axis=1)[:,:5]
 k=np.take_along_axis(y,ix,axis=1).sum(1)
 assert np.array_equal(k,[int(b["k"]) for b in a])
 assert pay[np.arange(800),k].sum()==float(e['total'])
 assert sum(float(b["full"]) for b in a)==float(e['full_mean'])*800 or abs(sum(float(b["full"]) for b in a)/800-float(e['full_mean']))<1e-9
data=defaultdict(list)
for r in read(m/'ablation_daily.csv'):
 data[r["model"],r["seed"]].append([int(r["k"]),float(r["net"])])
for g in read(m/'ablation.csv'):
 j=int(g['fold'])
 a=slice(None) if j<0 else slice(j*200,j*200+200)
 b=np.array(data['M0',g['seed']])[a]
 c=np.array(data[g['model'],g['seed']])[a]
 assert sum(c[:,0]==3)==int(g['k3'])
 assert abs((b[:,1]-c[:,1]).mean()-float(g['base_minus_mean']))<1e-9
 assert np.array_equal(pay[np.arange(800)[a],c[:,0].astype(int)],c[:,1])
assert len(data)==20 and len(read(s/'combination.csv'))==4000
print(json.dumps(dict(status='verified',holm=32,random=len(null),bets=len(daily),ablation=len(data)*800,fold_comparisons=100)))
