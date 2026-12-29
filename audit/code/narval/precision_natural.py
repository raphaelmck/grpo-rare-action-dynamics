"""Rescore the archived deletion displacements and endpoints, with no new groups."""
import os,sys,time,json,gzip
from pathlib import Path
import torch
from restore_measure import Parent,load,digest
from precision_replay import place,panel
from measurement import flat,Fork,read,compressed

class HeldFork(Fork):
    @torch.no_grad()
    def forward(self):
        # The original archive already covers the other two panels.
        return read(self.logits(self.sets[2])).mean(0)

def displacements(p,t):
    s=p.checked(f'pre-{t}.pt')
    p.restore(s,t-1)
    z=p.archive(f'probe-{t}')
    sets=[i.to(p.raw.device) for i in s['sets']]
    f=HeldFork(p.params,p.opt,p.logits,sets,p.roles,p.raw[sets[0][0]],p.cfg,t,s['draws'].to(p.raw.device),p.dir)
    assert z['mixed'] and z['draws']==f.actual.tolist() and f.record['pre']==z['pre']
    ds=[]
    for k,mode in [('real','full'),('realminus','minusM')]:
        obj=f.one(k,z['actual'],mode,actual=True)
        old=z['branches'][k]
        assert old['post'][6:9]==obj['post'].tolist()
        assert all(f.log[k][name]==old[name] for name in ('n','mode','actual','step_norm','gradient_norm','arm'))
        ds.append(obj['delta'].cpu())
    f.restore(True)
    return t,f.bases.cpu(),ds,z['realized'][6:9]

def run(root,i,out):
    start=time.monotonic()
    p=Parent(root,i)
    assert torch.get_float32_matmul_precision()=='highest' and not torch.backends.cuda.matmul.allow_tf32
    fixed=json.loads(gzip.decompress((out/'fixed.json.gz').read_bytes()))
    assert fixed['index']==i and fixed['post600']==digest(out/'post600.pt')
    post=load(out/'post600.pt')
    p.restore(post,600)
    initial=p.src['init'].double()
    final=flat(post['params']).double()
    for b,row in [(initial,p.parent['initial']),(final,p.parent['history'][-1]['eval'])]:
        place(p,b.cuda())
        assert panel(p,p.ev,128).tolist()==row
    times=[r['step'] for r in p.parent['history'] if 0<r['natural'].count(2)<8]
    loaded=time.monotonic()-start
    states=[displacements(p,t) for t in times]
    recovered=time.monotonic()-start-loaded
    print('recovered',i,len(times),loaded,recovered,flush=True)
    torch.cuda.empty_cache()
    p.net.float()
    torch.cuda.empty_cache()
    assert all(v.dtype==torch.float32 for v in p.net.parameters() if v.is_floating_point())
    def evaluate(b,d=None,n=16):
        place(p,b.cuda(),None if d is None else d.cuda())
        return panel(p,p.ev,n)
    first,last=[evaluate(b).tolist() for b in (initial,final)]
    rows=[]
    for t,b,ds,old in states:
        def contrast(n):
            return (evaluate(b,ds[0],n)-evaluate(b,ds[1],n)).tolist()
        r=dict(t=t,bf16=old,fp32=contrast(16))
        if not rows: r['fp32_four']=contrast(4)
        rows.append(r)
    result=dict(index=i,seed=p.cfg['seed'],job=os.environ.get('SLURM_JOB_ID'),post600=fixed['post600'],
                initial=first,final=last,load_s=loaded,recover_s=recovered,rows=rows,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    compressed(out/'natural.json.gz',result)
    print('complete',i,len(times),result['seconds'],result['peak'])
if __name__=='__main__': run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
