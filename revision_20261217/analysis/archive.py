"""Offline-only reproduction of published selection, with no solver calls."""
import sys, os, itertools, shutil
from collections import defaultdict
from pathlib import Path
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
base=here.parent if here.name=='analysis' else here/'inputs'
code=base/'PdSB'/'code'
sys.path.insert(0,str(here/'kit'))
from stats_core import *
sys.path.insert(0,str(code))
import analyze as A, plans
out=here/'archive_analysis'
out.mkdir(exist_ok=True)
root=code/'results'
names='E1 E1v E2 E2L E3 E3v E4 E4L'.split()
data={p:A.load_runs(root/p) for p in names}
refs=A.reference_values([r for records in data.values() for r in records])
meta=[]; chosen={}; jobs={}; rows=[]; summaries=[]; tests=[]; detail=[]; timing=[]
def identity(r,p):
    return (r['method'],r['graph'],int(r['K']),int(r['T']),int(r['seed']),int(r['runs']),key(p))
def select(plan,source,mode):
    sel=A.best_settings(root/source,mode)
    wanted=getattr(plans,'plan_'+plan)(sel)
    ok={identity(r,p) for r in wanted for p in r['grid']}
    found=set()
    for r in data[plan]:
        for c in r['configs']:
            k=identity(r,c['params'])
            if k not in ok or k in found: continue
            if r.get('tracked_mismatch',0):raise ValueError(k)
            found.add(k)
            m,g,K,T,seed,n,_=k
            ref=refs[g,K]
            v=gap(c['best'],ref)
            if n!=len(v): raise ValueError(k)
            if len(r['configs'])!=1 or r['R_total']!=n:raise ValueError('unexpected multi-setting batch '+str(k))
            token=(plan,m,g,K,T)
            if token in chosen:raise ValueError(token)
            chosen[token]=(v,float(r['t_dyn']),n,c['params'])
            info=dict(plan=plan,method=m,graph=g,K=K,steps=T,seed=seed,R=n,params=k[-1],ref=ref)
            rows.append(dict(**info,**describe(v),final_pct=gap(c['final'],ref).mean(),
                             batch_s=r['t_dyn'],per_run_ms=r['t_dyn']*1000/n))
            for target in TARGETS:
                detail.append(dict(**info,**metrics(v,r['t_dyn'],n,target)))
    print(plan,len(found),'matched out of',len(ok),'planned')
    meta.append(dict(plan=plan,jobs=len(data[plan]),configs=sum(len(r['configs']) for r in data[plan]),
                     planned=len(ok),matched=len(found),missing=len(ok-found)))
    if ok-found:
        (out/(plan+'_missing.txt')).write_text(repr(sorted(ok-found)),encoding='utf8')
        if plan in ('E1v','E2L','E3v'):raise ValueError('incomplete archive '+plan)
for plan,source in [('E1v','E1'),('E2','E1'),('E2L','E1'),('E3v','E3'),('E4L','E4')]:
    select(plan,source,'per_T' if plan.endswith('v') else 'per_graph')
table(out/'inventory.csv',meta)
table(out/'per_graph.csv',rows)
table(out/'hits.csv',detail)
for plan,m,K,T in sorted({(p,m,k,t) for p,m,g,k,t in chosen}):
    entries=[(g,x) for (p,u,g,k,t),x in chosen.items() if (p,u,k,t)==(plan,m,K,T)]
    meanrep=np.mean([x[0] for g,x in entries],axis=0)
    summaries.append(dict(plan=plan,method=m,K=K,steps=T,graphs=' '.join(sorted(g for g,x in entries)),
        **describe(meanrep),mean_batch_s=np.mean([x[1] for g,x in entries])))
table(out/'gap_summary.csv',summaries)
# External sensitivity (not a replacement for the unknown raw literature trials).
# Frederiksen et al. arXiv:2605.06425v2 Tables S7.28/S7.29, 100 runs per graph.
rng=np.random.default_rng(20261217)
external=[]
for K,refmean,sd in [(3,.098,[.05,.04,.04,.05,.07]),(4,.180,[.06,.06,.06,.05,.06])]:
    z=np.mean([chosen['E1v','pdsb_fused','G'+str(i),K,100000][0] for i in range(1,6)],axis=0)
    boot=np.concatenate([z[rng.integers(0,len(z),(100,len(z)))].mean(1) for _ in range(100)])
    litse=np.linalg.norm(sd)/50
    conditional=refmean/boot
    sensitivity=rng.normal(refmean,litse,len(boot))/boot
    external.append(dict(K=K,pd_pct=z.mean(),ext_pct=refmean,ratio=refmean/z.mean(),
        pd_lo=np.quantile(boot,.025),pd_hi=np.quantile(boot,.975),
        fixed_lo=np.quantile(conditional,.025),fixed_hi=np.quantile(conditional,.975),
        ext_se_assumed=litse,model_lo=np.quantile(sensitivity,.025),model_hi=np.quantile(sensitivity,.975)))
table(out/'external_sensitivity.csv',external)
graphs=['G'+str(i) for i in range(1,6)]
for K in (3,4,5,6,8):
    p='E1v' if K<5 else 'E3v'
    for g in graphs:
        a=chosen[p,'pdsb_fused',g,K,100000][0]
        for method in ('onehot_dsb','sa')+(('ref_im',) if K<5 and g=='G1' else ()):
            T=1000000 if method=='ref_im' else 100000
            b=chosen[p,method,g,K,T][0]
            tests.append(dict(graph=g,K=K,baseline=method,pdsb_steps=100000,base_steps=T,
                              **test(a,b)))
table(out/'holm.csv',holm(tests))
# Full-data minima are descriptive. A fixed split by replica number keeps all
# budgets of a replica together. The second half never selects the budget.
choices={}; group=defaultdict(list)
for (plan,m,g,K,T),(v,t,r,params) in chosen.items():
    if plan not in ('E2','E2L'):continue
    for subset in ['all']+(['common'] if T in (1000,3000,10000,30000) else []):
        for target in TARGETS:
            for mode in ('apparent','split'):
                a,b=(v,v) if mode=='apparent' else (v[::2],v[1::2])
                group[plan,subset,m,g,K,target,mode].append((metrics(a,t,r,target)['amort_ms'],T,
                       metrics(b,t,r,target),params))
for (plan,subset,m,g,K,target,mode),z in sorted(group.items()):
    score,T,met,params=min(z,key=lambda x:(x[0],-x[1]))
    timing.append(dict(plan=plan,subset=subset,method=m,graph=g,K=K,mode=mode,steps=T,
        selected_without_hits=int(not math.isfinite(score)),params=key(params),**met))
    if plan=='E2L' and subset=='all' and mode=='apparent':
        d=choices.setdefault(f'{m}:{g}:{K}',dict(params=params,budgets=[]))
        if d['params']!=params:raise ValueError('different params across budgets')
        d['budgets'].append(T)
        d.setdefault('targets',{})[str(target)]={'T':T,'no_train_hit':not math.isfinite(score)}
table(out/'budget_selection.csv',timing)
def aggregate(items):
    return {k:gm(r[k] for r in items) for k in ('amort_ms','wall_s')}
results=[]
for (p,sub,m,K,mode,targ) in sorted({(r['plan'],r['subset'],r['method'],r['K'],r['mode'],r['target_pct']) for r in timing}):
    if m not in ('sa','ref_im','onehot_dsb','pdsb'):continue
    def pick(method):
        return {r['graph']:r for r in timing if (r['plan'],r['subset'],r['method'],r['K'],r['mode'],r['target_pct'])==(p,sub,method,K,mode,targ)}
    for pd in ('pdsb_fused','pdsb'):
        if m==pd:continue
        a,b=pick(m),pick(pd)
        common=sorted(set(a)&set(b))
        if not common: continue
        x=aggregate([a[g] for g in common]);y=aggregate([b[g] for g in common])
        # Bonferroni-Wilson bounds over both solvers and all matched graphs.
        def bounds(method,s):
            z=[]
            for g in common:
                r=s[g];v,t,n,_=chosen[p,method,g,K,r['steps']]
                if mode=='split':v=v[1::2]
                z.append(metrics(v,t,n,targ,.05/(2*len(common))))
            return [gm(r[k] for r in z) for k in ('low_ms','high_ms')]
        al,ah=bounds(m,a);bl,bh=bounds(pd,b)
        results.append(dict(plan=p,subset=sub,mode=mode,K=K,target_pct=targ,graphs=' '.join(common),
            baseline=m,pdsb=pd,base_ms=x['amort_ms'],pdsb_ms=y['amort_ms'],
            ratio=ratio(x['amort_ms'],y['amort_ms']),low_cond=ratio(al,bh),high_cond=ratio(ah,bl),
            base_wall_s=x['wall_s'],pdsb_wall_s=y['wall_s'],
            wall_ratio=ratio(x['wall_s'],y['wall_s'])))
table(out/'ratios.csv',results)
# Freeze the prespecified reference and parameter choices, never read old results on pu1.
for K in (3,4):
    for g in graphs:
        for m in ('pdsb_fused','pdsb','onehot_dsb'):
            d=choices[f'{m}:{g}:{K}']
            d['ref']=refs[g,K]
            d['budgets']=sorted(set(d['budgets']))
        choices[f'onehot_dsb:{g}:{K}']['stage1']=chosen['E1v','onehot_dsb',g,K,10000][3]
manifest={'choices':choices,'inputs':{p:digest(root/p/'runs.jsonl') for p in names}}
dump(here/'kit'/'frozen.json',manifest)
for K in (3,4):
    gm0=next(x['mean_pct'] for x in summaries if x['method']=='pdsb_fused' and x['K']==K and x['plan']=='E1v' and x['steps']==100000)
    if abs(gm0-{3:.03538644446730838,4:.032445938503553845}[K])>1e-10:raise ValueError('paper mismatch')
for r in tests:
    if r['graph']=='G1' and r['K']==8:print(r)
for r in results:
    if r['plan']=='E2L' and r['subset']=='all' and r['target_pct']==.1 and r['pdsb']=='pdsb_fused':
        print(r['K'],r['baseline'],r['mode'],round(r['ratio'],3),round(r['low_cond'],3),round(r['high_cond'],3))
print('ARCHIVE_OK',len(rows),len(detail),len(results))

