"""Single-GPU, resumable revision. No connection to any old results directory."""
import sys, os, time, platform, argparse, itertools, subprocess, random
from pathlib import Path
from stats_core import *
HOME=Path(__file__).resolve().parent
os.chdir(HOME)
sys.dont_write_bytecode=True
sys.path.insert(0,str(HOME/'solver'))
LOCK=json.loads((HOME/'frozen.json').read_text())['choices']
GRAPHS=['G1','G2','G3','G4','G5']
METHODS=('pdsb_fused','pdsb','onehot_dsb')
def old(m,g,k):return LOCK[f'{m}:{g}:{k}']
def seed(*parts):
    return 10000+int(hashlib.sha256(key(parts).encode()).hexdigest()[:8],16)%9000000
def joint(g,k):
    p=old('onehot_dsb',g,k)
    z=[dict(A=a,zeta=b,xi=c,dt=d) for a,b,c,d in itertools.product(
        [1,2,4],[.5,.75,1.],[.25,.5,.75,1.],[.35,.5,.75,1.])]
    for x in (p['params'],p['stage1']):
        if x not in z:z.append(x)
    return z
def job(m,g,k,T,n,grid,stage,rep,**extra):
    return dict(method=m,graph=g,K=k,T=T,runs=n,grid=grid,stage=stage,rep=rep,
                seed=seed(m,g,k,T,n,stage,rep,grid,extra),**extra)
def diagnostic(j):
    # Track best every step and every tenth step on exactly the same random path.
    from machines import RefIM,DeviceGraph
    class Dual(RefIM):
        def state(self):
            return super().state()+[self.all_best,self.all_col]
        def _chunk(self):
            for i in range(self.C):
                self._step(self.s_buf[i])
                col=self.decode()
                val=self.dg.cut(col,self.K)
                imp=val>self.all_best
                self.all_best.copy_(torch.where(imp,val,self.all_best))
                self.all_col.copy_(torch.where(imp[None,:],col,self.all_col))
            self._eval()
    g=runner.load_graph(j['graph'])
    dg=DeviceGraph(g,'cuda:0',dense_max=4096)
    k,n=j['K'],j['runs']
    p=j['grid'][0]
    mach=Dual(dg,k,n,j['T'],p['BA_n'],p['zeta'],eps_beta=j['eps'],seed=j['seed'],eval_every=10)
    mach.all_best=torch.full((n,),-torch.inf,dtype=torch.float64,device=dg.device)
    mach.all_col=mach.decode().clone()
    y=mach.run()
    every=runner.exact_cuts(g,mach.all_col)
    ten=runner.exact_cuts(g,y['best_col'])
    final=runner.exact_cuts(g,y['final_col'])
    if not (np.allclose(every,mach.all_best.cpu().numpy(),rtol=0,atol=1e-6)
            and np.allclose(ten,y['best_cut'].cpu().numpy(),rtol=0,atol=1e-6)
            and np.all(every>=ten) and np.all(ten>=final)):
        raise ValueError('readout consistency failure')
    return dict(t_dyn=y['t_dyn'],ref=runner.reference_cut(g.name,k),R_total=n,
                cuda_graph=mach.graph_used,tracked_mismatch=0,
                configs=[dict(params=p,best=ten.tolist(),every=every.tolist(),final=final.tolist())])
def fake(j):
    # Plumbing test only. Isolated from all observed data and never exported.
    rng=np.random.default_rng(j['seed'])
    r=old('pdsb',j['graph'],j['K'])['ref']
    cfg=[]
    for p in j['grid']:
        a=r-rng.integers(0,32,size=j['runs'])
        c=dict(params=p,best=a.tolist(),final=(a-3).tolist())
        if 'eps' in j:c['every']=(a+1).tolist()
        cfg.append(c)
    return dict(t_dyn=.01,ref=r,tracked_mismatch=0,R_total=j['runs']*len(cfg),configs=cfg)
def execute(j):
    tag=hashlib.sha256(key(j).encode()).hexdigest()[:24]
    path=work/'jobs'/(tag+'.json')
    if path.exists():
        d=json.loads(path.read_text())
        if d['job']!=j:raise RuntimeError('resume identity mismatch')
        return d
    print('START',j['stage'],j['graph'],j['K'],j['method'],j['T'],j['runs'],len(j['grid']),j['rep'],flush=True)
    if mock:d=fake(j)
    elif 'eps' in j:d=diagnostic(j)
    else:d=runner.run_job(j,cache,'cuda:0',cert_dir=None)
    if d.get('tracked_mismatch',0) or d['ref']!=old('pdsb',j['graph'],j['K'])['ref']:
        raise ValueError('invalid reference or FP64 check')
    if not mock and not d.get('cuda_graph',False) and not (j['method']=='pdsb_fused' and j['T']<1000):
        raise RuntimeError('CUDA graph capture failed; do not mix eager and captured timings')
    if len(d['configs'])!=len(j['grid']) or d['R_total']!=j['runs']*len(j['grid']) or d['t_dyn']<=0:
        raise ValueError('batch shape/time mismatch')
    for p,c in zip(j['grid'],d['configs']):
        if c['params']!=p or len(c['best'])!=j['runs']:raise ValueError('configuration mismatch')
        gap(c['best'],d['ref'])
    d['job']=j
    dump(path,d)
    print('DONE',tag,'seconds',round(d['t_dyn'],3),flush=True)
    return d
def screening(g,k):
    p=old('onehot_dsb',g,k)
    grid=joint(g,k)
    def evaluate(xs,T,n,stage,batch):
        rows=[]
        for i in range(0,len(xs),batch):
            d=execute(job('onehot_dsb',g,k,T,n,xs[i:i+batch],stage,i//batch))
            for c in d['configs']:
                rows.append((float(gap(c['best'],d['ref']).mean()),c['params']))
        return sorted(rows,key=lambda x:(x[0],key(x[1])))
    screen=evaluate(grid,10000,32,'screen',24)
    shortlist=[p['params']]
    for _,v in screen[:5]+[next(x for x in screen if x[1]['A']==a) for a in (1,2,4)]:
        if v not in shortlist:shortlist.append(v)
    finalists=evaluate(shortlist,100000,100,'shortlist',8)
    return finalists[0][1]
def schedule(g,k,best):
    jobs=[]
    for m in METHODS:
        d=old(m,g,k)
        # Original E2L budgets are frozen. Include the common long budget.
        extra=[10000] if (g,k,m)==('G2',4,'onehot_dsb') else []
        for t in sorted(set(d['budgets']+[100000]+extra)):
            for r in (100,1000):
                for rep in range(3):
                    jobs.append(job(m,g,k,t,r,[d['params']],'heldout',rep))
        if m=='onehot_dsb' and best!=d['params']:
            for t in sorted(set(d['budgets']+[100000]+extra)):
                for r in (100,1000):
                    for rep in range(3):
                        jobs.append(job(m,g,k,t,r,[best],'retuned',rep))
    if g=='G1':
        d=old('ref_im',g,k)
        for t in sorted(set(d['budgets']+[1000000])):
            for r in (100,1000):
                for rep in range(3):
                    jobs.append(job('ref_im',g,k,t,r,[d['params']],'heldout',rep))
    random.Random(seed(g,k,'order')).shuffle(jobs)
    if len({x['seed'] for x in jobs})!=len(jobs):raise RuntimeError('seed collision')
    return jobs
def provenance():
    import importlib.metadata as md
    def capture(a):
        try:return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT).strip()
        except Exception as e:return str(e)
    packages=sorted(set((m.get("Name") or "unknown")+"=="+(m.get("Version") or "unknown") for m in (d.metadata for d in md.distributions())))
    return dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),cc=list(torch.cuda.get_device_capability(0)),
                driver=capture(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader']),
                nvcc=capture(['nvcc','--version']),packages=packages,
                manifest=digest(HOME/'manifest.json'))
def main():
    global work,cache,torch,runner,mock
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['smoke','full','selftest'])
    a.add_argument('--part',choices=['all','joint','im','validate'],default='all')
    args=a.parse_args()
    mock=args.mode=='selftest'
    work=HOME/('TEST_ONLY' if mock else args.mode)
    (work/'jobs').mkdir(parents=True,exist_ok=True)
    if not mock:
        for f,h in json.loads((HOME/'manifest.json').read_text()).items():
            if digest(HOME/f)!=h:raise RuntimeError('input changed: '+f)
        import fcntl
        lock=(HOME/'campaign.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch, run as runner, fused
        from maxkcut import load_graph
        if not torch.cuda.is_available():raise RuntimeError('CUDA not available')
        torch.cuda.set_device(0)
        def local_graph(name):
            if name not in GRAPHS:raise ValueError(name)
            return load_graph(name,download=False)
        runner.load_graph=local_graph
        env=provenance()
        envfile=work/'environment.json'
        if envfile.exists() and json.loads(envfile.read_text())!=env:
            raise RuntimeError('Environment changed. Use a new revision directory.')
        dump(envfile,env)
        (work/'packages.txt').write_text('\n'.join(env['packages'])+'\n')
        print('device:',env['gpu'],env['torch'],env['cuda'],flush=True)
        fused.ext()
        cache={}
        # Warm up each implementation, including before a resumed timing-only step.
        for m in METHODS+('ref_im',):
            j=job(m,'G1',3,100,16,[old(m,'G1',3)['params']],'warm',0)
            runner.run_job(j,cache,'cuda:0',cert_dir=None)
    if args.mode=='smoke':
        for k in [3,4]:
            for m in METHODS+('ref_im',):
                d=old(m,'G1',k)
                execute(job(m,'G1',k,1000,32,[d['params']],'smoke',0))
            execute(job('onehot_dsb','G1',k,1000,32,joint('G1',k)[:24],'smoke_batch',0))
        execute(job('ref_im','G1',3,1000,32,[dict(BA_n=200.,zeta=.55)],'diagnostic',0,eps=1e-5))
        print('SMOKE_OK')
        return
    if args.part in ('all','joint'):
        winners={}
        for k,g in itertools.product([3,4],GRAPHS):
            winners[f'{g}:{k}']=screening(g,k)
        dump(work/'winners.json',winners)
        print('JOINT_OK')
    if args.part in ('all','validate'):
        winners=json.loads((work/'winners.json').read_text())
        jobs=[j for k,g in itertools.product([3,4],GRAPHS) for j in schedule(g,k,winners[f'{g}:{k}'])]
        dump(work/'plan.json',jobs)
        for i,j in enumerate(jobs):
            execute(j)
            if i%20==0:print('PROGRESS',i+1,'/',len(jobs),flush=True)
        print('VALIDATION_OK')
    if args.part in ('all','im'):
        for b,z in [(200.,.55),(300.,.50)]:
            for T,eps in [(1000000,2e-5),(1000000,1e-5),(2000000,1e-5)]:
                execute(job('ref_im','G1',3,T,100,[dict(BA_n=b,zeta=z)],'diagnostic',0,eps=eps))
        print('DIAGNOSTIC_OK')
    print('FINISHED',args.mode,args.part)
if __name__=='__main__':main()

