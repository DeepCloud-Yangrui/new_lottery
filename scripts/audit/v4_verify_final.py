import csv, json, hashlib, sys, math
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from tools.run_v4_audit import checked_run,sha,CONFIG,sources,validate_protocol
cfg=json.loads(CONFIG.read_bytes())
validate_protocol(cfg)
audit={}
for package in "ABCD":
    elapsed=0
    for smoke in (True, False):
        ident="v4-"+package.lower()+("-check" if smoke else "-01")
        m=checked_run(ident,package,smoke)
        assert m["source"]==sources() and m["config"]==sha(CONFIG)
        for key in cfg["requires"][package]:
            assert sha(Path(cfg["inputs"][key][0]))==m["inputs"][key]
        elapsed+=m["elapsed"]
        if not smoke:
            assert m['previous']==ident[:-2]+"check"
            if package=="C": assert m["baseline"]=="v4-b-01"
    assert elapsed < cfg['limits_seconds'][package]
    audit[package]=dict(elapsed=elapsed, counts=m['counts'],peak=m['peak_storage_bytes'])
p=Path("outputs/v4/v4-c-01/C")
r=json.loads((p/"replay_summary.json").read_bytes())
hist=json.loads((p/"historical.json").read_bytes())
rows=list(csv.DictReader((p/"replays.csv").open()))
assert [int(row['replicate']) for row in rows]==list(range(1,100))
for col in ['features','predictions']:
    assert len({x[col] for x in rows})==99
for x in rows:
    assert int(x['stream'])==2 and float(x['seconds'])>0
    assert int(x['max_hits'])==max(int(x[m+'_hits']) for m in 'UFLRN')
    assert float(x['best_gain'])==float(x['U_brier'])-min(float(x[m+'_brier']) for m in 'LRN')
    assert all(math.isfinite(float(x[m+'_brier'])) for m in 'UFLRN')
for key in ['max_hits','best_gain','N_hits']:
    n=sum(float(row[key])>=hist[key] for row in rows)
    assert r[key]['count']==n and r[key]['tail']==(n+1)/100 and r[key]['n']==99
    audit[key]=n
audit['output_bytes']=sum(f.stat().st_size for f in Path('outputs/v4').rglob('*') if f.is_file())
assert audit['output_bytes']<cfg['max_output_bytes']
print(json.dumps(audit,indent=2))
