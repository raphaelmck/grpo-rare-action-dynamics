"""Separate six-arm release, preserving the original four file indices and updates."""
import argparse,json,os
from pathlib import Path
import torch
from restore_measure import Parent,load,digest,same,flat,read
from reference_switch import assignment,authorize,ARMS,compressed

NAMES=ARMS+('AB-reset','BB-reset')
def assign(i):
    if not 0<=i<120: raise ValueError(i)
    if i<80: return assignment(i)
    j,r=divmod(i-80,2)
    return 4*j+r,NAMES[4+r]

def locked(folder):
    if not __debug__: raise RuntimeError("Run with checks enabled")
    release=authorize(folder)
    binding=json.loads((folder/'switch-release.json').read_text())
    if binding.get('six_arm_launch_authorized') is not True:
        raise PermissionError("Separate explicit authorization required for amended launch")
    if binding.get('six_hash')!=digest(folder/'switch-six.sha256'):
        raise ValueError("Amendment mismatch")
    for line in (folder/'switch-six.sha256').read_text().splitlines():
        h,name=line.split()
        assert digest(folder/name)==h
    return release

def reset_optimizer(p):
    old=p.opt.param_groups[0]
    assert len(p.opt.param_groups)==1 and (old['lr'],old['betas'],old['eps'],old['weight_decay'])==(1e-5,(.9,.999),1e-8,0.)
    assert all(v['step'].item()==600 for v in p.opt.state.values()) and len(p.opt.state)==len(p.params)
    before=flat([a.detach() for a in p.params]).clone()
    p.opt.zero_grad(set_to_none=True)
    opt=torch.optim.AdamW(p.params,lr=1e-5,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    for k,v in old.items():
        if k!='params': assert v==opt.param_groups[0][k],k
    p.opt=opt
    assert not p.opt.state and torch.equal(before,flat(p.params))

def check_first(before,after,gradient):
    # Test the coordinate-wise first-step identity including actual FP32 parameter rounding.
    g=gradient.double()
    target=before.double()-1e-5*g/(g.abs()+1e-8)
    err=(after.double()-target).abs()
    tol=4*torch.finfo(torch.float32).eps*(before.abs().double()+1e-5)+2e-11
    assert torch.isfinite(after).all() and torch.isfinite(g).all() and (err<=tol).all()
    return dict(max_roundoff=err.max().item(),max_coordinate=(after.double()-before.double()).abs().max().item(),
                ideal_step_norm=(target-before.double()).norm().item())

class SixMixin:
    def logits(self,idx):
        z=super().logits(idx)
        if idx is self.ev: self._held=z.detach()
        return z

    def begin(self,state,reset):
        self.restore(state,600)
        self.reset=reset
        if reset:
            reset_optimizer(self)
            same(self.params,state['params'])
            same(torch.get_rng_state(),state['cpu'])
            if self.raw.is_cuda: same(torch.cuda.get_rng_state(),state['cuda'])

    def resume(self,s,t):
        assert s['completed']==t and s['reset']==self.reset and 600<t<=2400
        # The production restore checks its argument against the Adam clock.
        clock=t-600 if self.reset else t
        self.restore(dict(s,completed=clock),clock)

    def advance(self,t,late):
        assert 601<=t<=2400 and late in ('A','B') and (not self.reset or late=='B')
        clock=t-600 if self.reset else t
        dense=t<=700 or t%50==0
        before=flat([v.detach() for v in self.params]) if dense else None
        self._held=None
        row=super().step(t,late,not self.reset)
        with torch.no_grad():
            if self.reset:
                scores=self._held
                assert scores is not None
                row['anchor_panel']=scores.log_softmax(1).exp()[:,2].tolist()
                prob=scores.double().softmax(1)
                row['eval_f']=prob[:,1].mean().item()
                row['eval_kl']=(prob*(scores.double().log_softmax(1)-self.raw[self.ev].double().log_softmax(1))).sum(1).mean().item()
            if dense:
                assert all(self.opt.state[v]['step'].item()==clock for v in self.params)
                after=flat(self.params)
                row['step_norm']=(after.double()-before.double()).norm().item()
                row['optimizer']={k:flat([self.opt.state[v][k] for v in self.params]).double().norm().item()
                                  for k in ('exp_avg','exp_avg_sq')}
                row['optimizer'].update(clock=clock,adapter=after.double().norm().item())
                if self.reset and t==601:
                    row['reset_check']=check_first(before,after,flat([a.grad for a in self.params]))
        return row

class SixParent(SixMixin,Parent):
    pass

def run(root,states,index,folder):
    release=locked(folder)
    source,arm=assign(index)
    postpath=states/str(source)/'post600.pt'
    checksum=digest(postpath)
    hashes={k:h for h,k in (r.split() for r in (folder/'post600.sha256').read_text().splitlines())}
    assert checksum==hashes[f'{source}/post600.pt']
    assert digest(root/'preserved.sha256')==digest(folder/'preserved.sha256')
    p=SixParent(root,source)
    assert p.cfg['task']=='max' and p.cfg['arm']==arm[0]
    p.begin(load(postpath),index>=80)
    with torch.no_grad(): assert read(p.logits(p.ev)).mean(0).tolist()==p.parent['history'][-1]['eval']
    out=folder/'results'/str(index)
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(index=index,source=source,arm=arm,seed=p.cfg['seed'],post_sha=checksum,release=release)
    checkpoint=out/'resume.pt'
    rows=[]
    if checkpoint.exists():
        snap=load(checkpoint)
        assert snap['metadata']==metadata
        rows=snap['rows']
        assert len(rows) in range(300,1801,300) and rows[-1]['step']==600+len(rows)
        p.resume(snap['state'],600+len(rows))
    for t in range(601+len(rows),2401):
        rows.append(p.advance(t,arm[1]))
        if t%300==0:
            state=dict(p.snapshot(t),reset=p.reset)
            tmp=out/'resume.partial'
            torch.save(dict(metadata=metadata,rows=rows,state=state),tmp)
            saved=load(tmp)
            same(saved['state'],state)
            assert saved['rows']==rows
            tmp.replace(checkpoint)
            print('progress',index,t,flush=True)
    assert len(rows)==1800
    compressed(out/'run.json.gz',dict(**metadata,history=rows,job=os.environ['SLURM_JOB_ID'],
        letters=p.roles[p.ev,2].tolist(),torch=str(torch.__version__)))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('states',type=Path)
    a.add_argument('index',type=int,choices=range(120))
    run(**vars(a.parse_args()),folder=Path.cwd())
