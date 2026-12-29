"""In-place state forks for the 600-update conversion study."""
import copy
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import anchor
import mechanism
import pilot
from measure_math import N, REW, IND, REPLACED, MIX, KEYS, Shadow, counts, select, stats

TIMES = json.loads(Path(__file__).with_name("measurement_times.json").read_text())
LANDMARKS=(200,400,600)


def config(index,technical=False):
    j,v=divmod(index,4)
    cfg=dict(index=index,block=j,task=("max","copy")[v//2],arm="AB"[v%2],
             seed=138001 if technical else 137001+10*j,technical=technical,
             kappa=.1,scale=(1.,.1)[v%2],competitor=-1.7,temperature=3. if v>=2 else 2.5)
    if v<2:
        cfg.update(target=pilot.SWEEP[0][0],odds_multiplier=pilot.SWEEP[0][1])
    return cfg


def flat(xs):
    return torch.cat([x.reshape(-1) for x in xs])


def grad(x,params,keep=False):
    return flat(torch.autograd.grad(x,params,retain_graph=keep))


def read(z):
    z=z.double()
    return torch.column_stack((z[:,1:]-z[:,:1],z.softmax(1)[:,2]))


def report(zs,letters):
    blocks=[read(z) for z in zs]
    vals=flat([b.mean(0) for b in blocks])
    byletter=torch.stack([blocks[2][letters[2]==j,2].mean() for j in range(3)])
    match=flat([b[ids==letters[0][0]].mean(0) for b,ids in zip(blocks[1:],letters[1:])])
    other=flat([b[ids!=letters[0][0]].mean(0) for b,ids in zip(blocks[1:],letters[1:])])
    return torch.cat((vals,byletter,match,other))


def compressed(path,obj):
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",compresslevel=2) as f:
        json.dump(obj,f,allow_nan=False,separators=(",",":"))
    tmp.replace(path)


def pack(state):
    return {k:v for k,v in state.items() if not k.startswith("_")}


class Fork:
    def __init__(self,params,opt,logits,sets,roles,raw,cfg,t,draws,save_dir):
        self.params,self.opt,self.logits=params,opt,logits
        self.sets=sets
        self.letters=[roles[s,2] for s in sets]
        self.raw=raw
        self.cfg=cfg
        self.t=t
        self.actual=draws
        self.p0=[p.detach().clone() for p in params]
        self.opt0=copy.deepcopy(opt.state_dict())
        self.cpu=torch.get_rng_state()
        self.cuda=torch.cuda.get_rng_state() if raw.is_cuda else None
        self.save_dir=save_dir
        self.bases=flat(self.p0).double()
        self.states=list(self.opt0["state"].values())
        assert len(self.states)==(len(params) if t>1 else 0) and all(s["step"].item()==t-1 for s in self.states)
        self.rewards=raw.new_tensor([0.,-1.7,.3])
        self.refs={arm:anchor.log_reference(raw,s) for arm,s in zip("AB",[1.,.1])}
        self.ref=raw.double().softmax(0).cpu().numpy()
        self.q=self.ref.copy()
        if cfg["arm"]=="B":
            self.q[0]+=.9*self.q[1]
            self.q[1]*=.1
        with torch.no_grad():
            self.z=[self.logits(s) if i!=1 else torch.cat([self.logits(b) for b in s.split(128)])
                    for i,s in enumerate(sets)]
            self.pre=report(self.z,self.letters)
        self.p=self.z[0][0].double().softmax(0).cpu().numpy()
        self.w,self.k=counts(self.p,self.q)
        self.actual_id=IND[tuple(torch.bincount(draws,minlength=3).tolist())]
        self.log={}
        self.record=dict(t=t,prompt=sets[0].item(),letter=self.letters[0].item(),
                         p=self.p.tolist(),q=self.q.tolist(),ref=self.ref.tolist(),
                         pre=self.pre.tolist(),actual=self.actual_id,draws=draws.tolist(),
                         branches=self.log,when=time.time())
        self.ab=None

    def snapshot(self):
        path=self.save_dir/f"pre-{self.t}.pt"
        torch.save(dict(params=self.p0,optimizer=self.opt0,cpu=self.cpu,cuda=self.cuda,
                        step=self.t,logits=self.z,sets=self.sets,config=self.cfg,draws=self.actual),path)
        self.record["snapshot"]=str(path)

    @torch.no_grad()
    def restore(self,check=False):
        torch._foreach_copy_(self.params,self.p0)
        self.opt.load_state_dict(copy.deepcopy(self.opt0))
        self.opt.zero_grad(set_to_none=True)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        if check:
            assert torch.equal(flat(self.params).double(),self.bases)
            for s,d in zip(self.opt.state.values(),self.states):
                assert all(torch.equal(s[k],v) for k,v in d.items())
            assert torch.equal(self.cpu,torch.get_rng_state())
            if self.cuda is not None: assert torch.equal(self.cuda,torch.cuda.get_rng_state())
            assert torch.equal(self.logits(self.sets[0]),self.z[0])

    @torch.no_grad()
    def forward(self):
        src,train,ev=self.sets
        return report([self.logits(src),torch.cat([self.logits(b) for b in train.split(128)]),
                       self.logits(ev)],self.letters)

    def panel_grad(self,idx,chunk=4,cols=(0,1,2)):
        # Uniform mean over prompts. Differentiate probabilities before averaging.
        total=self.bases.new_zeros((len(cols),len(self.bases)))
        for part in idx.split(chunk):
            u=read(self.logits(part)).sum(0)
            for j,col in enumerate(cols):
                total[j].add_(grad(u[col],self.params,j+1<len(cols)).double())
        return total/len(idx)

    def prepare(self):
        self.restore()
        ls=torch.cat([self.panel_grad(s) for s in self.sets])
        self.ab=ls[:2]
        def moment(key):
            return flat([s[key] for s in self.states])
        self.shadow=Shadow(self.t,moment("exp_avg"),moment("exp_avg_sq"),ls)
        self.record["geometry"]=self.shadow.geometry(self.ab)
        self.record["panel_grad_norms"]=ls.norm(dim=1).tolist()
        if self.cfg["technical"] or (self.cfg["block"]==0 and self.t==200):
            alt=self.panel_grad(self.sets[2],8,(1,))[0]
            self.record["chunk_rel"]=((alt-ls[7]).norm()/ls[7].norm()).item()
            self.record["chunk_projection"]=(alt@self.ab.T).tolist()
            with torch.no_grad():
                alt_z=torch.cat([self.logits(b) for b in self.sets[2].split(4)])
                self.record["chunk_forward_max"]=(alt_z-self.z[2]).abs().max().item()
        if self.t in LANDMARKS:
            # Two prespecified other-training and held-out targets for signed projections.
            projs=[]
            for pool in self.sets[1:]:
                for dst in pool[:2].split(1):
                    lines=self.panel_grad(dst,1,(0,1))
                    item=dict(target=dst.item())
                    for tag,metric in [("raw",1.),("fixed",self.shadow.P)]:
                        e=self.ab[1]-self.record["geometry"][tag]["lam"]*self.ab[0]
                        item[tag]=(lines@(metric*e)).tolist()
                    projs.append(item)
            self.record["subsample"]=projs

    def one(self,name,n,mode="full",arm=None,actual=False):
        self.restore()
        arm=arm or self.cfg["arm"]
        draws=self.actual if actual else torch.tensor(np.repeat(np.arange(3),N[n]),device=self.raw.device)
        z=self.logits(self.sets[0])[0]
        assert torch.equal(z.detach(),self.z[0][0])
        lp=z.log_softmax(0)
        r=self.rewards[draws]
        adv=(r-r.mean())/(r.std(correction=1)+1e-4)
        if int(N[n].max())==8: adv.zero_()
        diff=self.refs[arm][draws]-lp[draws]
        loss=.1*(diff.expm1()-diff).mean()
        if mode not in ("kl","zero"):
            loss=-(adv*lp[draws]).mean()+loss
        rf,rm=REW[n,1:].copy()
        if mode in ("minusM","minusF"):
            j=2 if mode=="minusM" else 1
            loss=loss+(adv*(draws==j)).mean().detach()*(z[j]-z[0])
            if j==2: rm=0.
            else: rf=0.
        if mode=="kl": rf=rm=0.
        if mode=="zero":
            for p in self.params: p.grad=torch.zeros_like(p)
        else:
            loss.backward()
        g=-flat([p.grad for p in self.params]).double()
        self.opt.step()
        delta=flat([p.detach() for p in self.params]).double()-self.bases
        post=self.forward()
        assert torch.isfinite(post).all() and torch.isfinite(g).all()
        q=self.ref.copy()
        if arm=="B":
            q[0]+=.9*q[1]
            q[1]*=.1
        k=counts(self.p,q)[1][n] if mode!="zero" else np.zeros(2)
        if mode=="zero": rf=rm=0.
        c=k+[rf,rm]
        row=dict(n=int(n),mode=mode,arm=arm,post=post.tolist(),weight=self.w[n],
                 reward=[rf,rm],kl=k.tolist(),coef=c.tolist(),gradient_norm=g.norm().item(),
                 step_norm=delta.norm().item(),actual=actual)
        self.log[name]=row
        if self.t in LANDMARKS and name in ("M","minusM","H","FA","FB","minusF","FM","FMminus"):
            with torch.no_grad():
                alt=torch.cat([read(self.logits(chunk)) for chunk in self.sets[2].split(4)])
                row["chunk4"]=alt.mean(0).tolist()
        if self.ab is not None:
            s=self.shadow
            recon=g.new_tensor(c)@self.ab
            d=s.step(g)
            error=g-recon
            row.update(grad_err=error.norm().item(),grad_rel=(error.norm()/g.norm().clamp_min(1e-30)).item(),
                       grad_proj=(s.L@error).tolist(),step_err=(delta-d).norm().item(),
                       step_proj_err=(s.L@(delta-d)).tolist(),proj=(s.L@d).tolist(),
                       recon_proj_err=(s.L@(s.step(recon)-d)).tolist())
        return dict(post=post,g=g,delta=delta,c=c)


    def contrast(self,key,left,right):
        g1,g0=left["g"],right["g"]
        parts,direct,err=self.shadow.split(g1,g0)
        diff=left["post"]-right["post"]
        projection=self.shadow.L@(left["delta"]-right["delta"])
        dc=left["c"]-right["c"]
        self.record.setdefault("contrasts",{})[key]=dict(
            value=diff.tolist(),parts=parts.tolist(),direct=direct.tolist(),split_err=err.item(),
            residual=(diff[:9]-direct).tolist(),rounding=(projection-direct).tolist(),
            actual_proj=projection.tolist(),coef=dc.tolist(),coef_norm=np.linalg.norm(dc),
            raw=(self.shadow.L@(g1-g0)).tolist(),grad_norm=(g1-g0).norm().item())

    def fixed(self):
        m,h,f,c=IND[7,0,1],IND[8,0,0],IND[7,1,0],IND[6,1,1]
        full=self.one("M",m)
        minus=self.one("minusM",m,"minusM")
        self.contrast("pure",full,minus)
        self.contrast("Q",full,self.one("H",h))
        a=self.one("FA",f,arm="A")
        b=self.one("FB",f,arm="B")
        self.contrast("reference",a,b)
        self.contrast("flag",a if self.cfg["arm"]=="A" else b,self.one("minusF",f,"minusF"))
        self.contrast("composition",self.one("FM",c),self.one("FMminus",c,"minusM"))
        zero=self.one("zero",h,"zero")
        self.contrast("carry",zero,dict(post=self.pre,g=zero["g"],delta=zero["delta"]*0,c=zero["c"]))
        # No-step has zero displacement, unlike an explicit zero gradient.
        carry=self.record["contrasts"]["carry"]
        direct=self.shadow.L@self.shadow.step(zero["g"])
        carry.update(direct=direct.tolist(),parts=None,split_err=0.,
                     residual=(zero["post"][:9]-self.pre[:9]-direct).tolist(),
                     rounding=(self.shadow.L@zero["delta"]-direct).tolist())
        self.one("observed",self.actual_id,actual=True)
        if self.cfg["technical"] or (self.cfg["block"]==0 and self.t==200):
            same=self.one("repeat",m)
            for k in ("post","g","delta"):
                assert torch.equal(full[k],same[k]),k
            self.controls(full,minus)

    @torch.no_grad()
    def controls(self,a,b):
        s=self.shadow
        out={}
        for label in ("frozen","no_history","half","quarter"):
            vals=[]
            for branch in (a,b):
                self.restore()
                g=branch["g"]
                if label=="frozen": d=s.lr*s.P*(s.h+s.q*g)
                elif label=="no_history": d=s.lr*s.recip(g)*s.q*g
                else: d=branch["delta"]*(.5 if label=="half" else .25)
                for p,v in zip(self.params,(self.bases+d).float().split([p.numel() for p in self.params])):
                    p.copy_(v.view_as(p))
                vals.append((self.forward(),s.L@d))
            observed=vals[0][0]-vals[1][0]
            predicted=vals[0][1]-vals[1][1]
            out[label]=dict(value=observed.tolist(),linear=predicted.tolist(),
                            residual=(observed[:9]-predicted).tolist())
        terms=np.asarray(self.record["contrasts"]["pure"]["parts"])
        np.testing.assert_allclose(out["frozen"]["linear"],terms[0],rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(out["no_history"]["linear"],terms[:3].sum(0),rtol=1e-9,atol=1e-10)
        self.record["controls"]=out

    def natural(self):
        lin=self.shadow.natural(self.ab,self.k)
        weights,draws,tail=select(self.w,self.cfg["block"],self.t)
        self.record.update(linear=lin.tolist(),w=self.w.tolist(),k=self.k.tolist(),
                           sampled=draws,tail=tail,weights=weights)
        # Exact branches for non-mixed, dominant groups and each distinct sampled tail group.
        zero=self.one("zero",IND[8,0,0],"zero")
        self.record["zero_linear"]=(self.shadow.L@self.shadow.step(zero["g"])).tolist()
        for n in weights:
            a=self.one(f"full{n}",n)
            b=self.one(f"kl{n}",n,"kl") if REW[n,1:].any() else a
            if b is a: self.log[f"kl{n}"]=self.log[f"full{n}"]
            if MIX[n]:
                d=self.one(f"drop{n}",n,"minusM")
                self.contrast(f"pure{n}",a,d)
            else:
                self.log[f"drop{n}"]=self.log[f"full{n}"]
        self.one("observed",self.actual_id,actual=True)

    def realized(self):
        n=self.actual_id
        assert MIX[n]
        full=self.one("real",n,actual=True)
        drop=self.one("realminus",n,"minusM",actual=True)
        self.record["realized"]=(full["post"]-drop["post"]).tolist()

    def finish(self):
        self.restore(True)
        assert torch.equal(self.pre,self.forward())
        return self.record


def train(cfg,steps,params,opt,logits,trainset,ev,raw,roles,output,save_dir,probe):
    prompts,uniforms=pilot.schedule(cfg["seed"],steps)
    u=torch.tensor(uniforms,device=raw.device,dtype=torch.float64)
    rewards=raw.new_tensor([0.,-1.7,.3])
    start=time.perf_counter()
    history=[]
    times=TIMES[cfg["block"]] if not cfg["technical"] else [80]
    if probe: print("random steps",times,flush=True)
    for t,i in enumerate(prompts,1):
        mark=t in LANDMARKS
        strat=t in times
        src=trainset[i:i+1]
        logref=anchor.log_reference(raw[i],cfg["scale"])
        scores=logits(src)[0]
        if t==1: assert torch.equal(scores.detach(),raw[i])
        prob=scores.detach().double().softmax(0)
        draws=(u[t-1,:,None]>=prob.cumsum(0)[:2]).sum(1)
        mixed=bool((draws==2).any() and (draws!=2).any())
        rec=None
        if probe and (mark or strat or mixed):
            prev=scores.detach()
            del scores
            tick=time.perf_counter()
            obj=Fork(params,opt,logits,[src,trainset[trainset!=i],ev],roles,raw[i],cfg,t,draws,save_dir)
            obj.snapshot()
            if mark or strat: obj.prepare()
            if mark: obj.fixed()
            if strat: obj.natural()
            if mixed: obj.realized()
            rec=obj.finish()
            del obj
            scores=logits(src)[0]
            assert torch.equal(prev,scores.detach())
            rec.update(mark=mark,strat=strat,mixed=mixed,seconds=time.perf_counter()-tick,
                       peak=torch.cuda.max_memory_allocated() if raw.is_cuda else 0)
            print("measurement",t,mark,strat,mixed,round(rec["seconds"],2),rec["peak"],flush=True)
        info=mechanism.update(scores,logref,draws,draws,rewards,.1,"k3",opt,
                              t<=5 or mark or strat)
        with torch.no_grad():
            z=logits(ev)
            panel=read(z)
            if rec:
                name="real" if mixed else "observed"
                np.testing.assert_array_equal(rec["branches"][name]["post"][6:9],panel.mean(0).tolist())
                compressed(output/f"probe-{t}.json.gz",rec)
            row=dict(step=t,prompt=i,letter=roles[i,2].item(),p=prob.tolist(),
                     ref=raw[i].double().softmax(0).tolist(),q=logref.exp().tolist(),
                     uniform=uniforms[t-1],eval=panel.mean(0).tolist(),
                     positions=[panel[roles[ev,2]==j,2].mean().item() for j in range(3)],
                     **info)
            history.append(row)
            if t%50==0:
                print("progress",t,round(time.perf_counter()-start,1),flush=True)
    return history


def run(args,cfg,policy,opt,logits,trainset,ev,raw,roles,ids,mask,adjustment):
    params=[p for p in policy.parameters() if p.requires_grad]
    assert not policy.training and all(p.dtype==torch.float32 for p in params)
    group=opt.param_groups[0]
    assert group["betas"]==(.9,.999) and group["eps"]==1e-8 and group["weight_decay"]==0
    save_dir=Path(os.environ["MEASURE_SNAP"])/str(cfg["index"])
    save_dir.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    initial=flat([p.detach() for p in params]).clone()
    original=copy.deepcopy(opt.state_dict())
    cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state()
    torch.save(dict(ids=ids,mask=mask,roles=roles,raw=raw,adjustment=adjustment,
                    init=initial,cpu=cpu,cuda=cuda,config=cfg,
                    names=[n for n,p in policy.named_parameters() if p.requires_grad]),
               save_dir/"base.pt")
    with torch.no_grad():
        start_panel=read(logits(ev)).mean(0).tolist()
    def execute(probe):
        return train(cfg,args.steps,params,opt,logits,trainset,ev,raw,roles,args.out,save_dir,probe)
    if cfg["technical"]:
        baseline=execute(False)
        final=flat([p.detach() for p in params]).clone()
        final_state=copy.deepcopy(opt.state_dict())
        with torch.no_grad():
            for p,v in zip(params,initial.split([p.numel() for p in params])): p.copy_(v.view_as(p))
        opt.load_state_dict(original)
        opt.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
        print("baseline",time.perf_counter()-start,flush=True)
    history=execute(True)
    if cfg["technical"]:
        assert history==baseline
        assert torch.equal(flat(params).detach(),final)
        for key,state in opt.state_dict()["state"].items():
            assert all(torch.equal(v,final_state["state"][key][k]) for k,v in state.items())
        print("baseline replay identical",flush=True)
    payload=dict(config=cfg,history=history,initial=start_panel,elapsed=time.perf_counter()-start,
                 peak=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),
                 torch=str(torch.__version__),job=os.environ["SLURM_JOB_ID"],snapshots=str(save_dir))
    compressed(args.out/"parent.json.gz",payload)
    print("complete",payload["elapsed"],payload["peak"],flush=True)
