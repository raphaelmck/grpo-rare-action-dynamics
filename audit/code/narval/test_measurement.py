import unittest
import itertools
import tempfile
from pathlib import Path
import numpy as np
import torch
import measurement as m
from measure_estimators import reduce_state,forecast_row,predictions
from measure_math import ADV,REW,N,IND,MIX,counts,select,Shadow

torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def test_ordered(self):
        # Enumerate all ordered groups and differentiate the production loss.
        draws=torch.tensor(list(itertools.product(range(3),repeat=8)))
        z=torch.tensor([1.,-2.,-4.],dtype=torch.float64,requires_grad=True)
        q=torch.tensor([.875,.12,.005],dtype=torch.float64)
        r=z.new_tensor([0.,-1.7,.3])[draws]
        a=(r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True)+.0001)
        lp=z.log_softmax(0)[draws]
        d=q.log()[draws]-lp
        p=z.detach().softmax(0)
        prob=p[draws].prod(1)
        v=(a*lp-.1*(d.expm1()-d)).mean(1)
        w,k=counts(p.numpy(),q.numpy())
        for j in (0,1,2):
            loss=v if not j else v-(a*(draws==j)).mean(1)*(z[j]-z[0])
            got=torch.autograd.grad(prob@loss,z,retain_graph=True)[0]
            keep=np.array([1!=j,2!=j])
            np.testing.assert_allclose(got[1:],w@(k+REW[:,1:]*keep),atol=5.e-14)
        self.assertAlmostEqual(w[MIX].sum(),1-(1-p[2]).item()**8-p[2].item()**8)

    def test_adam(self):
        torch.manual_seed(43)
        z=torch.nn.Parameter(torch.randn(30,dtype=torch.float64))
        opt=torch.optim.AdamW([z],lr=1.e-5,weight_decay=0.)
        for _ in range(11):
            z.grad=torch.randn_like(z)
            opt.step()
        state=m.copy.deepcopy(opt.state_dict())
        s=Shadow(12,opt.state[z]["exp_avg"],opt.state[z]["exp_avg_sq"],torch.eye(30))
        x,y=torch.randn_like(z),torch.randn_like(z)
        d=[]
        for g in (x,y):
            opt.load_state_dict(m.copy.deepcopy(state))
            z.grad=-g
            start=z.detach().clone()
            opt.step()
            d.append(z.detach()-start)
        terms,direct,_=s.split(x,y)
        torch.testing.assert_close(direct,d[0]-d[1],rtol=0,atol=1.e-15)
        torch.testing.assert_close(direct,terms.sum(0),rtol=0,atol=1.e-17)

    def test_sampling(self):
        times=np.random.default_rng(260121).integers(1,101,(20,6))+np.arange(6)*100
        np.testing.assert_array_equal(m.TIMES,times)
        w,_=counts(np.array([.55,.15,.3]),np.array([.6,.1,.3]))
        vals=np.sin(np.arange(45))
        draws=[]
        for i in range(3000):
            weights,ids,tail=select(w,i,102)
            draws.append(sum(v*vals[j] for j,v in weights.items()))
        self.assertLess(abs(np.mean(draws)-w@vals),5*np.std(draws)/np.sqrt(len(draws)))

    def test_forks(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(4)
            p=torch.nn.Parameter(torch.randn(5,3)*.01)
            opt=torch.optim.AdamW([p],lr=1.e-5,weight_decay=0.)
            train,ev=torch.arange(256),torch.arange(256,384)
            h=torch.randn(384,5)
            raw=torch.tensor([2.,-1.,-2.]).repeat(384,1)
            roles=torch.stack([torch.roll(torch.arange(3),i%3) for i in range(384)])
            def logits(idx):return raw[idx]+h[idx]@p
            raw0=logits(torch.arange(384)).detach()
            a=m.copy.deepcopy(p.data)
            for j in range(2):
                if j: p.data.copy_(a)
                opt=torch.optim.AdamW([p],lr=1e-5,weight_decay=0.)
                run=m.train(m.config(2,True),200,[p],opt,logits,train,ev,raw0,roles,Path(folder),Path(folder),j==1)
                if not j:
                    ref=run
                    end=p.data.clone()
                else:
                    self.assertEqual(ref,run)
                    self.assertTrue(torch.equal(end,p.data))
                    with m.gzip.open(Path(folder)/"probe-200.json.gz") as f: z=m.json.load(f)
                    self.assertLess(z["branches"]["M"]["grad_rel"],1e-5)
                    self.assertLess(z["contrasts"]["pure"]["split_err"],1e-10)
                    self.assertAlmostEqual(z["contrasts"]["pure"]["coef"][1],REW[IND[7,0,1],2])
                    r=forecast_row(z)
                    fake=[[[r]*3 for _ in range(4)] for _ in range(20)]
                    res=predictions(fake,np.random.default_rng(45).integers(0,20,(100,20)))
                    self.assertFalse(res["R"]["pass"] or res["Q"]["pass"] or res["absolute"]["pass"])
                    with m.gzip.open(Path(folder)/"probe-80.json.gz") as f: z=m.json.load(f)
                    natural=reduce_state(z,0)
                    np.testing.assert_allclose(natural["I"]+natural["B"],natural["total"],atol=1e-11)
                    self.assertTrue((natural["var_I"]>=0).all())

if __name__=="__main__":unittest.main()
