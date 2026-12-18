from pathlib import Path
import csv,json,hashlib,shutil,sys,os,tarfile,subprocess,re
import numpy as np
root=Path(__file__).resolve().parent
os.chdir(root)
src=root/'pu1_20261217_061647'
dst=root/'R1'
dst.mkdir(exist_ok=True)
def rows(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
tmp=root/'verification'
tmp.mkdir(exist_ok=True)
with tarfile.open('PdSB_R1_20261217.tar.gz') as a:
    for m in a:
        if m.isfile():
            p=tmp/Path(m.name).relative_to('PdSB_R1_20261217')
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(a.extractfile(m).read())
man=json.loads((src/'manifest.json').read_text())
for f,h in man.items():
    assert sha(tmp/f)==h,f
shutil.copytree(src/'full/jobs',tmp/'full/jobs',dirs_exist_ok=True)
for f in ['plan.json','winners.json']:shutil.copy(src/'full'/f,tmp/'full'/f)
subprocess.run([sys.executable,'-B','report.py'],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
t=src/'full/tables'
for p in t.glob('*.csv'):
    u,v=rows(p),rows(tmp/'full/tables'/p.name)
    assert len(u)==len(v)
    for x,y in zip(u,v):
        for k in x:
            if x[k]!=y[k]:
                assert np.isclose(float(x[k]),float(y[k]),rtol=1e-11,atol=1e-14,equal_nan=True),(p,k,x[k],y[k])
shutil.copytree(t,dst/'tables',dirs_exist_ok=True)
shutil.copytree('archive_analysis',dst/'archive',dirs_exist_ok=True)
base=root.parent if root.name=='analysis' else root/'inputs'
cert=base/'PdSB'/'certificates'
for d in rows(cert/'results.csv'):assert sha(cert/d['solution_file'])==d['solution_sha256']
print('verified',len(man),len(rows(cert/'results.csv')))
from collections import Counter,defaultdict
jobs=[json.loads(p.read_text()) for p in (src/'full/jobs').glob('*.json')]
print(Counter(j['job']['stage'] for j in jobs),Counter(r['stage'] for r in rows(t/'tuning.csv')))
assert len(set(j['job']['seed'] for j in jobs))==len(jobs)
w=json.loads((src/'full/winners.json').read_text())
arr=defaultdict(list)
im=[]
for d in jobs:
    j=d['job'];c=d['configs'][0];g=j['graph'];k=j['K']
    if j['stage']=='diagnostic':
        v=np.array(c['every']);x=(d['ref']-v)*100/d['ref']
        im.append(dict(**c['params'],steps=j['T'],eps=j['eps'],hits=int((x<=.1).sum()),n=len(x),gap=x.mean(),se=x.std(ddof=1)/10))
    if j['stage'] in ('heldout','retuned') and j['T']==100000 and j['runs']==1000:
        m=j['method']
        if m=='onehot_dsb' and c['params']!=w[f'{g}:{k}']:continue
        arr[k,m,g].extend((d['ref']-np.array(c['best']))*100/d['ref'])
save(dst/'tables/diagnostics_extra.csv',im)
print(im)
rng=np.random.default_rng(20261217)
out=[]
for k in [3,4]:
    x={}
    for m in ['pdsb_fused','onehot_dsb','pdsb']:
        a=np.array([arr[k,m,g] for g in ['G1','G2','G3','G4','G5']])
        assert a.shape==(5,3000)
        x[m]=np.r_[a.mean(),sum((rng.multinomial(3000,c/3000,size=10000)@v) for v,c in [np.unique(r,return_counts=True) for r in a])/15000]
    b=x['onehot_dsb'];a=x['pdsb_fused']
    for m,y in {**x,'ratio':b/a,'difference_pp':b-a,'joint_over_pytorch':b/x['pdsb']}.items():
        lo,hi=np.quantile(y[1:],[.025,.975])
        out.append(dict(K=k,metric=m,value=y[0],low=lo,high=hi))
        print(k,m,*np.round([y[0],lo,hi],6))
save(dst/'tables/quality_bootstrap.csv',out)
byA=defaultdict(list)
for r in rows(t/'tuning.csv'):
    if r['stage']=='shortlist':
        byA[r['graph'],r['K'],json.loads(r['params'])['A']].append(float(r['mean_pct']))
penalty=[]
for g,k in sorted(set((g,k) for g,k,a in byA)):
    values={a:min(byA[g,k,a]) for a in [1,2,4]}
    winner=min(values,key=values.get)
    assert winner==w[f'{g}:{k}']['A']==2
    penalty.append(dict(graph=g,K=k,**{f'best_A{a}_pct':v for a,v in values.items()},winner=winner))
save(dst/'tables/penalty.csv',penalty)
for f in ['packages.txt','environment.json','plan.json','winners.json']:shutil.copy(src/'full'/f,dst/f)
shutil.copy(src/'manifest.json',dst)
shutil.copy(cert/'verification/baseline_sources.csv',dst)
print('archive SHA',sha(base/'PdSB'/'SHA256SUMS.txt'))

