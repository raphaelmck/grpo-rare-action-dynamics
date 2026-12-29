"""Only CPU fixtures and previously archived groups. No scored post-600 state."""
from pathlib import Path
import tempfile,unittest,json
from unittest.mock import patch
import summarize_switch
import numpy as np
import torch
from pilot import schedule
from measurement import config, Fork
from measure_math import IND
from preserve_measure import store,digest
from precision_replay import place,derivatives,panel
from precision_natural import displacements
from restore_measure import Parent,same,load,atomic_save
from reference_switch import assignment,authorize,ARMS
from summarize_switch import H,WEIGHTS,estimate,score

torch.set_num_threads(1)

class Fixture(Parent):
    def __init__(self,index=0):
        self.index=index
        self.cfg=config(index)
        self.hashes={f'states/{index}/base.pt':'test'}
        self.prompts,self.u=schedule(self.cfg['seed'],H)
        torch.manual_seed(65)
        self.raw=torch.randn(384,3)*.1
        self.ev=torch.arange(256,384)
        self.roles=torch.tensor([[0,1,2],[1,2,0],[2,0,1]]*128)
        self.rewards=torch.tensor([0.,-1.7,.3])
        self.params=[torch.nn.Parameter(torch.zeros(3)),torch.nn.Parameter(torch.zeros(3))]
        self.opt=torch.optim.AdamW(self.params,lr=1.e-5,weight_decay=0.)
    def logits(self,idx):
        return self.raw[idx]*(1+self.params[0])+self.params[1]

class Tests(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            src,dst=root/'in',root/'nested'/'out'
            src.write_bytes(b'123')
            self.assertEqual(store(src,dst),digest(src))
            store(src,dst)
            dst.write_bytes(b'124')
            with self.assertRaises(AssertionError): store(src,dst)
            self.assertEqual(src.read_bytes(),b'123')
            with self.assertRaises(FileNotFoundError): authorize(root)
    def test_assign(self):
        for j in range(20):
            rows=[assignment(j*4+r) for r in range(4)]
            self.assertEqual(rows,[(j*4+r//2,arm) for r,arm in enumerate(ARMS)])
            seq=[schedule(config(i)['seed'],2400) for i,a in rows]
            self.assertTrue(all(v==seq[0] for v in seq))
            self.assertEqual(schedule(config(j*4)['seed'],600),tuple(v[:600] for v in seq[0]))
    def test_restart_no_probe_effect(self):
        for index,arm in enumerate(('A','B')):
            p=Fixture(index)
            for t in range(1,600): p.step(t,arm)
            state=p.snapshot(599)
            row=p.step(600,arm)
            post=p.snapshot(600)
            continued=[p.step(t,arm) for t in range(601,606)]
            final=p.snapshot(605)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'post.pt'
                p.restore(state,599)
                i=p.prompts[599]
                train=torch.arange(256)
                f=Fork(p.params,p.opt,p.logits,[train[i:i+1],train[train!=i],p.ev],p.roles,p.raw[i],
                       p.cfg,600,torch.tensor(row['natural']),Path(tmp))
                f.one('FA',IND[7,1,0],arm='A')
                f.one('FB',IND[7,1,0],arm='B')
                f.finish()
                self.assertEqual(p.step(600,arm),row)
                same(p.snapshot(600),post)
                atomic_save(post,path)
                p.restore(load(path),600)
                for t in range(601,606):
                    got=p.step(t,arm,True)
                    want=continued[t-601]
                    self.assertEqual({k:got[k] for k in want},want)
                same(p.snapshot(605),final)
                # Independent reference, identical first group, different optimizer moments.
                p.restore(load(path),600)
                other=p.step(601,'B' if arm=='A' else 'A',True)
                original=continued[0]
                for k in ('p','uniform','natural','ref','prompt'): self.assertEqual(original[k],other[k])
                a,b=(original,other) if arm=='A' else (other,original)
                np.testing.assert_allclose(b['q'],[a['ref'][0]+.9*a['ref'][1],.1*a['ref'][1],a['ref'][2]],rtol=1.e-6)
                self.assertEqual(other['optimizer']['clock'],601)
                self.assertNotEqual(other['kl_weights'],original['kl_weights'])
    def test_archived_deletion(self):
        p=Fixture()
        p.step(1,'A')
        i=p.prompts[1]
        train=torch.arange(256)
        with tempfile.TemporaryDirectory() as d:
            f=Fork(p.params,p.opt,p.logits,[train[i:i+1],train[train!=i],p.ev],p.roles,p.raw[i],p.cfg,
                   2,torch.tensor([0,2,1,1,0,2,0,0]),Path(d))
            f.snapshot()
            f.realized()
            record=f.finish()
            record['mixed']=True
            p.dir=Path(d)
            p.checked=lambda name:load(Path(d)/name)
            p.archive=lambda name:record
            t,b,ds,old=displacements(p,2)
            responses=[]
            for delta in ds:
                place(p,b,delta)
                responses.append(panel(p,p.ev,128))
            self.assertEqual((responses[0]-responses[1]).tolist(),old)
    def test_forward(self):
        p=Fixture()
        base=torch.zeros(6,dtype=torch.double)
        d=torch.tensor([.0008,-.0002,.0003,.0001,.0004,.0007]).double()
        g=derivatives(p,p.ev)
        pre=panel(p,p.ev,4)
        place(p,base,d)
        diff=(panel(p,p.ev,16)-pre)[1:]
        torch.testing.assert_close(diff,g@d,atol=2e-7,rtol=1e-4)
        place(p,base)
        self.assertTrue(torch.equal(pre,panel(p,p.ev,4)))
    def test_horizon(self):
        x=np.zeros(H)
        x[590:610]=.1
        p=np.zeros((H,3))
        p[-20:]=.5
        a=score(x,p)
        self.assertEqual(a['main']['time'],610)
        self.assertEqual(a['strict']['time'],2400)
        self.assertEqual(a['strict']['incidence'],1)
        p[-2,1]=.49
        x[600]=.09
        b=score(x,p)
        self.assertEqual(b['strict']['Y'],a['strict']['Y'])
        self.assertEqual(b['strict']['incidence'],0)
        self.assertIsNone(b['main']['time'])
    def test_theory(self):
        import switch_forecasts as sf
        sf.verify(Path(__file__).parent)
        idx=np.random.default_rng(42).integers(20,size=(500,20))
        x=np.zeros((20,4,H))
        x[:,:2,599]=2.
        y=x*.5
        x[:,:2,1000:1200]=-.5
        y[:,:2,1000:1200]=.5
        x[:,:2,[999,1200]]=9999.
        meta=[dict(events=dict(main=dict(capped=t,incidence=int(t<2400)))) for t in (800,1600,1200,2400)*20]
        r=sf.score(dict(x=x,y=y),meta,idx)
        self.assertEqual(r['relaxation']['status'],'pass')
        self.assertEqual(r['relaxation']['terms']['Ex']['mean'],-.5)
        self.assertEqual(r['relaxation']['terms']['retention']['mean'],.5)
        self.assertEqual(r['timing']['status'],'pass')
        self.assertEqual(r['timing']['joint_censor_matrix'][3][3],20)
        y[:,:2,1000:1200]=.25
        for row in meta[1::4]: row['events']['main']['capped']=1200
        r=sf.score(dict(x=x,y=y),meta,idx)
        self.assertEqual([r[k]['status'] for k in ('relaxation','timing')],['fail','fail'])
        r=sf.score(dict(x=x),meta[:-1],idx)
        self.assertEqual([r[k]['status'] for k in ('relaxation','timing')],['incomplete','incomplete'])
        # Check that the absolute value follows pooling across seeds.
        x[10:,:2,1000:1200]=.5
        r=sf.score(dict(x=x,y=y),meta,idx)
        self.assertEqual(r['relaxation']['status'],'pass')
        self.assertEqual(r['relaxation']['terms']['Ex']['mean'],0.)

    def test_scoring_fixture(self):
        # Artificial boundary cases only. Exercise aggregation and serialization.
        rows=[]
        for i in range(80):
            m=np.zeros(H)
            if i%4==1: m[-20:]=.25
            rows.append(dict(events=score(m,np.zeros((H,3)))))
        series={key:np.zeros((20,4,H)) for key in
                ('main','strict','m','x','y','expected','draws','rM','rF','kM','kF')}
        with tempfile.TemporaryDirectory() as d,patch.object(summarize_switch,'trajectories',return_value=(rows,series)):
            # Use a small block sample only in this serialization test.
            rng=np.random.default_rng(42)
            with patch.object(summarize_switch.np.random,'default_rng') as factory:
                factory.return_value.integers.return_value=rng.integers(20,size=(500,20))
                summarize_switch.analyze(None,None,Path(d))
            result=json.loads((Path(d)/'results.json').read_text())['estimates']
            self.assertEqual(result['main_incidence']['censored']['AB'],0)
            for k in ('strict_Y','main_incidence','strict_incidence','m_600'):
                self.assertNotIn('positive_gate',result[k]['effects']['early_B'] if 'effects' in result[k] else result[k]['early_B'])
            self.assertIn('positive_gate',result['main_Y']['effects']['early_B'])
            self.assertEqual(result['main_incidence']['effects']['early_B']['discordant_plus'],20)
            self.assertEqual(result['main_Y']['effects']['early_B']['mean'],0.)
    def test_effects(self):
        idx=np.random.default_rng(42).integers(20,size=(500,20))
        x=np.tile([7.,2.,3.,1.],(20,1))
        z=estimate(x,idx,primary=True)
        self.assertEqual([z[k]['mean'] for k in WEIGHTS],[1,4,5,2,2.5,3.5,3,6])
        self.assertFalse(z['early_B']['positive_gate'])
        x[:5,1]=.5
        self.assertEqual(estimate(x,idx)['early_B']['negative'],5)
        self.assertTrue(estimate(x,idx,primary=True)['early_B']['positive_gate'])
if __name__=='__main__': unittest.main(verbosity=2)
