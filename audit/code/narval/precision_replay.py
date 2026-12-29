"""Paired forward precision sensitivity at frozen BF16-training displacements."""
import argparse, json, time, os
from pathlib import Path
import numpy as np
import torch
from restore_measure import Parent, same
from measure_math import IND
from measurement import Fork, read, flat, grad, compressed

PAIRS={'pure':('M','minusM'),'reference':('FA','FB'),'Q':('M','H')}
SPEC={'M':((7,0,1),'full',None),'minusM':((7,0,1),'minusM',None),
      'FA':((7,1,0),'full','A'),'FB':((7,1,0),'full','B'),'H':((8,0,0),'full',None)}

def bf16(parent,t,natural=False):
    s=parent.pre(t)
    z=parent.archive(f'probe-{t}')
    sets=[i.cuda() for i in s['sets']]
    f=Fork(parent.params,parent.opt,parent.logits,sets,parent.roles,parent.raw[sets[0][0]],
           parent.cfg,t,s['draws'].cuda(),parent.dir)
    assert f.record['pre']==z['pre']
    obj={}
    if natural:
        assert z['mixed']
        pairs={'realized':('real','realminus')}
        for k,mode in [('real','full'),('realminus','minusM')]:
            obj[k]=f.one(k,z['actual'],mode,actual=True)
    else:
        pairs=PAIRS
        for k,(cnt,mode,arm) in SPEC.items(): obj[k]=f.one(k,IND[cnt],mode,arm)
    f.finish()
    delta={}
    for k,b in obj.items():
        old=z['branches'][k]
        for field in ('post','gradient_norm','step_norm','chunk4','actual','arm','mode'):
            if field in f.log[k]: assert f.log[k][field]==old[field],(t,k,field)
        delta[k]=b['delta'].cpu()
    # Use original projections to the actual BF16-trained parameter differences.
    rec={}
    for key,(a,b) in pairs.items():
        r=dict(full=np.subtract(z['branches'][a]['post'][:9],z['branches'][b]['post'][:9]).tolist())
        if not natural:
            d=z['contrasts'][key]
            assert d['value'][:9]==r['full']
            r.update(chunk=np.subtract(z['branches'][a]['chunk4'],z['branches'][b]['chunk4']).tolist(),
                bf_grad=d['actual_proj'],shadow=d['direct'],
                reconstruction=np.subtract(z['branches'][a]['recon_proj_err'],
                                           z['branches'][b]['recon_proj_err']).tolist())
        rec[key]=r
    return (t,pairs,rec,f.bases.cpu(),delta,s['sets'])

@torch.no_grad()
def place(p,base,d=None,scale=1.):
    v=base if d is None else base+scale*d
    vals=v.float().split([a.numel() for a in p.params])
    for a,b in zip(p.params,vals): a.copy_(b.reshape_as(a))
    if scale==1.: assert torch.equal(flat(p.params).double(),v)

@torch.no_grad()
def panel(p,idx,chunk):
    return torch.cat([read(p.logits(u)) for u in idx.split(chunk)]).mean(0)

def derivatives(p,idx,cols=(1,2),chunk=4):
    total=torch.zeros((len(cols),sum(v.numel() for v in p.params)),device=idx.device,dtype=torch.float64)
    for u in idx.split(chunk):
        y=read(p.logits(u)).sum(0)
        for k,j in enumerate(cols):
            total[k].add_(grad(y[j],p.params,k+1<len(cols)).double())
    return total/len(idx)

def fp32(p,state,calibrate):
    t,pairs,rec,base,delta,sets=state
    base=base.cuda()
    sets=[idx.cuda() for idx in sets]
    delta={k:v.cuda() for k,v in delta.items()}
    natural='realized' in pairs
    place(p,base)
    deriv=None if natural else derivatives(p,sets[2])
    def forward(scale,chunk,all_panels):
        out={}
        for k,d in delta.items():
            place(p,base,d,scale)
            out[k]=torch.cat([panel(p,idx,chunk) for idx in (sets if all_panels else sets[-1:])])
        return {key:(out[a]-out[b]).tolist() for key,(a,b) in pairs.items()}
    vals=forward(1.,16,not natural)
    if not natural:
        half=forward(.5,16,False)
        if calibrate: small=forward(1.,4,False)
    for key,(a,b) in pairs.items():
        r=rec[key]
        r['fp32']=vals[key]
        if not natural:
            r['half']=half[key]
            if calibrate: r['fp32_four']=small[key]
            r['fp32_grad']=(deriv@(delta[a]-delta[b])).tolist()
    return dict(t=t,contrasts=rec)

def run(root,index,out,mode):
    start=time.monotonic()
    p=Parent(root,index)
    assert torch.get_float32_matmul_precision()=='highest'
    assert not torch.backends.cuda.matmul.allow_tf32
    out.mkdir(exist_ok=True,parents=True)
    result=dict(index=index,config=p.cfg,mode=mode,torch=str(torch.__version__),job=os.getenv('SLURM_JOB_ID'))
    if mode!='natural':
        if index in (0,1,2,3): p.adjacent(196)
        if index==73: p.adjacent(599)
        result['post600']=p.verify600(out/'post600.pt')
    result['load_verify_s']=time.monotonic()-start
    if mode=='natural':
        times=[r['step'] for r in p.parent['history'] if 0<r['natural'].count(2)<8]
    else: times=[200,400,600]
    states=[]
    for t in times:
        states.append(bf16(p,t,mode=='natural'))
        print('BF16 verified',index,t,flush=True)
    result['bf16_s']=time.monotonic()-start-result['load_verify_s']
    torch.cuda.empty_cache()
    p.net.float()
    torch.cuda.empty_cache()
    assert all(v.dtype==torch.float32 for v in p.net.parameters() if v.is_floating_point())
    result['rows']=[]
    for st in states:
        result['rows'].append(fp32(p,st,st[0]==200 and index<4))
        print('FP32',index,st[0],flush=True)
    result['total_s']=time.monotonic()-start
    result['peak']=torch.cuda.max_memory_allocated()
    compressed(out/(mode+'.json.gz'),result)
    print('done',index,result['total_s'],result['peak'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('index',type=int,choices=range(80))
    a.add_argument('out',type=Path)
    a.add_argument('mode',choices=('fixed','natural'))
    args=a.parse_args()
    run(**vars(args))
