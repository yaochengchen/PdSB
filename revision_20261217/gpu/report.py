"""Aggregate fresh, independently seeded batches. Do not minimize over new tests."""
from campaign import *
from collections import defaultdict
import gzip,tarfile
from stats_core import test as superiority
def report(test=False):
    work=HOME/('TEST_ONLY' if test else 'full')
    save=work/'tables'
    save.mkdir(exist_ok=True)
    winners=json.loads((work/'winners.json').read_text())
    plan=json.loads((work/'plan.json').read_text())
    if plan!=[j for k,g in itertools.product([3,4],GRAPHS) for j in schedule(g,k,winners[f'{g}:{k}'])]:
        raise RuntimeError('incorrect validation plan')
    pending={key(j) for j in plan}
    groups=defaultdict(list)
    diagnostics=[]; tuning=[]; batches=[]
    for path in sorted((work/'jobs').glob('*.json')):
        d=json.loads(path.read_text());j=d['job']
        if path.stem!=hashlib.sha256(key(j).encode()).hexdigest()[:24]:raise ValueError(path)
        stage=j['stage'];m=j['method'];g=j['graph'];k=j['K'];t=j['T'];n=j['runs']
        if stage in ('screen','shortlist'):
            for c in d['configs']:
                tuning.append(dict(stage=stage,graph=g,K=k,steps=t,n=n,params=key(c['params']),
                                   **describe(gap(c['best'],d['ref']))))
            continue
        c=d['configs'][0]
        if stage=='diagnostic':
            a,b,f=[gap(c[x],d['ref']) for x in ('every','best','final')]
            diff=b-a
            diagnostics.append(dict(graph=g,K=k,T=t,eps=j['eps'],params=key(c['params']),n=n,
                every_pct=a.mean(),every10_pct=b.mean(),final_pct=f.mean(),
                loss10_pp=diff.mean(),loss10_se=diff.std(ddof=1)/math.sqrt(n),
                affected=int((diff>0).sum()),loss_final_pp=(f-a).mean()))
            continue
        pending.remove(key(j))
        label='onehot_joint' if stage=='retuned' else m
        groups[label,g,k,t,n].append((gap(c['best'],d['ref']),d['t_dyn'],j['seed']))
        batches.append(dict(method=label,graph=g,K=k,T=t,R=n,rep=j['rep'],seed=j['seed'],
                            batch_s=d['t_dyn'],params=key(c['params']),cuda_graph=d.get('cuda_graph','')))
    if pending:raise RuntimeError(f'{len(pending)} jobs left, resume full')
    if len(diagnostics)!=6:raise RuntimeError('Need all six paired IM diagnostic jobs')
    if len(tuning)<1440:raise RuntimeError('Incomplete tuning data')
    table(save/'tuning.csv',tuning)
    table(save/'im_readout.csv',diagnostics)
    table(save/'batches.csv',batches)
    lookup={};base=[];tests=[];comp=[];agg=[]
    for (m,g,k,t,n),arr in sorted(groups.items()):
        assert len(arr)==3 and len(set(x[2] for x in arr))==3
        x=np.concatenate([a[0] for a in arr])
        tm=[a[1] for a in arr]
        cost=np.median(tm)
        lookup[m,g,k,t,n]=(x,cost)
        for z in TARGETS:
            base.append(dict(method=m,graph=g,K=k,T=t,R=n,batch_min_s=min(tm),batch_max_s=max(tm),
                 batch_median_s=cost,**describe(x),**metrics(x,cost,n,z)))
    table(save/'validation.csv',base)
    for k,g in itertools.product((3,4),GRAPHS):
        if winners[f'{g}:{k}']==old('onehot_dsb',g,k)['params']:
            for (m,h,l,t,n),v in list(lookup.items()):
                if m=='onehot_dsb' and h==g and l==k: lookup['onehot_joint',g,k,t,n]=v
        a=lookup['pdsb_fused',g,k,100000,1000][0]
        b=lookup['onehot_joint',g,k,100000,1000][0]
        orig=lookup['onehot_dsb',g,k,100000,1000][0]
        tests.append(dict(graph=g,K=k,params=key(winners[f'{g}:{k}']),pdsb_pct=a.mean(),
           old_pct=orig.mean(),new_pct=b.mean(),old_minus_new_pp=orig.mean()-b.mean(),**superiority(a,b)))
    table(save/'joint_effects.csv',holm(tests))
    for k,n,z,alt,pd,kind in itertools.product((3,4),(100,1000),TARGETS,
            ('onehot_dsb','onehot_joint','ref_im','pdsb'),('pdsb','pdsb_fused'),('frozen','fixed')):
        if alt==pd:continue
        if kind=='fixed' and alt=='ref_im':continue
        gs=['G1'] if alt=='ref_im' else GRAPHS
        allpairs=[]
        for g in gs:
            pair=[]
            for m in (alt,pd):
                sel=old('onehot_dsb' if m=='onehot_joint' else m,g,k)['targets'][str(z)]
                t=sel['T'] if kind=='frozen' else 100000
                x,cost=lookup[m,g,k,t,n]
                pair.append(dict(T=t,no_train_hit=int(kind=='frozen' and sel['no_train_hit']),
                                 **metrics(x,cost,n,z,.05/(2*len(gs)))))
            a,b=pair
            allpairs.append(pair)
            comp.append(dict(K=k,R=n,target=z,baseline=alt,pdsb=pd,protocol=kind,graph=g,
                T_base=a['T'],T_pd=b['T'],no_train_hits=max(a['no_train_hit'],b['no_train_hit']),
                base_hits=a['hits'],pd_hits=b['hits'],runs=a['n'],base_ms=a['amort_ms'],pd_ms=b['amort_ms'],
                ratio=ratio(a['amort_ms'],b['amort_ms']),base_s=a['wall_s'],pd_s=b['wall_s']))
        def geo(i,name):return gm(pair[i][name] for pair in allpairs)
        agg.append(dict(K=k,R=n,target=z,baseline=alt,pdsb=pd,protocol=kind,ngraphs=len(gs),
            baseline_ms=geo(0,'amort_ms'),pd_ms=geo(1,'amort_ms'),
            ratio=ratio(geo(0,'amort_ms'),geo(1,'amort_ms')),
            low_cond=ratio(geo(0,'low_ms'),geo(1,'high_ms')),
            high_cond=ratio(geo(0,'high_ms'),geo(1,'low_ms')),
            baseline_batch_s=geo(0,'wall_s'),pd_batch_s=geo(1,'wall_s'),
            batch_ratio=ratio(geo(0,'wall_s'),geo(1,'wall_s'))))
    table(save/'comparisons.csv',comp)
    table(save/'ratios.csv',agg)
    s=['# '+('SYNTHETIC TEST ONLY' if test else 'PdSB independent validation'),
        '','Positive delta means a lower mean gap for PdSB. Holm family includes ten graph/K tests.',
        'TTS ratios use baseline / PdSB. Conditional bounds hold measured median batch times fixed.',
        'Frozen budgets come from the archive. Joint one-hot uses the original one-hot budgets.',
        'Zero hits imply an unbounded upper estimate. Report hits and uncertainty with all ratios.',
        '','## Gap at 100,000 steps and R=1000','']
    for k in (3,4):
        f=[x for x in tests if x['K']==k]
        for col in ('pdsb_pct','old_pct','new_pct'):
            s.append(f"- K={k} {col}: {np.mean([x[col] for x in f]):.6f}%")
    s+=['','## Frozen budget, 0.1% target','']
    for r in agg:
        if r['target']==.1 and r['protocol']=='frozen' and r['baseline']=='onehot_joint':
            s.append("- K={K}, R={R}, {pdsb}, amortized {ratio:.4g}x [{low_cond:.4g}, {high_cond:.4g}], full batches {batch_ratio:.4g}x".format(**r))
    (save/'summary.md').write_text('\n'.join(s)+'\n',encoding='utf8')
    if not test:
        tmp=HOME/'return.partial'
        with tarfile.open(tmp,'w:gz') as tf:
            for path in [work,HOME/'manifest.json',HOME/'frozen.json',HOME/'run.log']:
                if path.exists():tf.add(path,arcname=path.name)
        tmp.replace(HOME/'return.tar.gz')
    print('\n'.join(s))
    print('TEST_ONLY_OK' if test else 'REPORT_OK',len(batches),len(base),len(agg))
if __name__=='__main__':report(sys.argv[1:]==['--selftest'])

