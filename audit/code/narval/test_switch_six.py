"""Only synthetic policies, mathematical stress inputs and previously recorded prefix summaries."""
from pathlib import Path
import tempfile,unittest,copy,json,gzip,tarfile,math
from unittest.mock import patch
import numpy as np
import torch
from test_switch_prep import Fixture
from switch_six import SixMixin,reset_optimizer,check_first,assign,locked,NAMES
from summarize_six import weights,continuous,late_score,summarize,verify_run
from restore_measure import same,flat,load
from reference_switch import assignment
from switch_forecasts import timing
from pilot import schedule

class Tiny(SixMixin,Fixture):
    pass

def fixture(i):
    p=Tiny(i)
    p.prompts,p.u=schedule(987654,H)
    for t in range(1,601): p.step(t,p.cfg['arm'])
    return p,p.snapshot(600)
H=2400

class Checks(unittest.TestCase):
    def test_isolation(self):
        for i in range(80): self.assertEqual(assign(i),assignment(i))
        for j in range(20):
            self.assertEqual([assign(80+j*2+r) for r in range(2)],[(j*4,'AB-reset'),(j*4+1,'BB-reset')])
        with self.assertRaises(ValueError): assign(120)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError): locked(Path(d))

    def test_equivalence_and_resume(self):
        for i in (0,1):
            p,s=fixture(i)
            for late in 'AB':
                p.restore(s,600)
                ordinary=[p.step(t,late,True) for t in range(601,705)]
                final=p.snapshot(704)
                p.begin(s,False)
                extra=[p.advance(t,late) for t in range(601,705)]
                same(p.snapshot(704),final)
                for a,b in zip(ordinary,extra):
                    self.assertEqual(a,{k:b[k] for k in a})
            kept=extra[0]
            p.begin(s,True)
            self.assertFalse(p.opt.state)
            same(p.params,s['params'])
            reset=p.advance(601,'B')
            for k in ('uniform','natural','p','q','prompt','ref','advantages','kl_weights'):
                self.assertEqual(kept[k],reset[k])
            self.assertEqual(reset['optimizer']['clock'],1)
            self.assertEqual(kept['optimizer']['clock'],601)
            self.assertLessEqual(reset['reset_check']['max_coordinate'],1.01e-5)
            for t in range(602,901): p.advance(t,'B')
            mid=dict(p.snapshot(900),reset=True)
            a=[p.advance(t,'B') for t in range(901,951)]
            end=p.snapshot(950)
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'state.pt'
                torch.save(mid,path)
                p.begin(s,True)
                p.resume(load(path),900)
            self.assertEqual(a,[p.advance(t,'B') for t in range(901,951)])
            same(p.snapshot(950),end)
            self.assertEqual(a[-1]['optimizer']['clock'],350)
            with self.assertRaises(AssertionError): p.advance(951,'A')
            with self.assertRaises(AssertionError): p.resume(dict(mid,reset=False),900)

    def test_first_step(self):
        for g in (torch.zeros(12),torch.tensor([0.,1e-14,-1.e-12,1.e-9,1e-8,-1e-8,1.e-7,1.e-5,-.001,1.,10.,-50.])):
            w=torch.nn.Parameter(torch.linspace(-.01,.01,len(g)))
            opt=torch.optim.AdamW([w],lr=1e-5,weight_decay=0.)
            before=w.detach().clone()
            w.grad=g
            opt.step()
            stats=check_first(before,w.detach(),g)
            self.assertLess(stats['max_coordinate'],1.001e-5)
            self.assertEqual(opt.state[w]['step'].item(),1)
            torch.testing.assert_close(opt.state[w]['exp_avg'],.1*g)
            torch.testing.assert_close(opt.state[w]['exp_avg_sq'],.001*g.square())
        with self.assertRaises(AssertionError): check_first(before,before-2.1e-5*g.sign(),g)

    def test_windows(self):
        m=np.zeros((20,6,1801))
        m[:,:,0]=.8
        m[:,:,1:51]=.1
        m[:,:,51:101]=.2
        m[:,:,600]=.3
        m[:,:,1800]=.4
        v=continuous(m,m,m)
        np.testing.assert_allclose(v['restricted_mean_m'],15.7/1800)
        np.testing.assert_allclose(v['m_601_650_minus_600'],-.7)
        np.testing.assert_allclose(v['y_651_700'],.2)
        np.testing.assert_allclose(v['x_1200'],.3)
        np.testing.assert_allclose(v['y_2400'],.4)
        y,inc=late_score(m)
        self.assertTrue((y==1730).all() and (inc==1).all())
        m[:]=0
        m[:,:,50:70]=.1
        self.assertFalse(late_score(m)[1].any())
        m[:,:,-20:]=.1
        y,inc=late_score(m)
        self.assertTrue((y==0).all() and (inc==1).all())

    def test_contrasts(self):
        v=np.tile([10.,4.,8.,1.,3.,2.],(20,1))
        idx=np.random.default_rng(42).integers(20,size=(500,20))
        z=summarize(v,idx)['contrasts']
        for k,r in [('early_B',3),('reset_early',1),('history_sensitivity',2),('BA_minus_AB',4)]:
            self.assertEqual(z[k]['mean'],r)
            self.assertNotIn('positive_gate',z[k])
        a=timing(2400-v[0,:4])
        self.assertEqual(a['AB_BA'],z['BA_minus_AB']['mean'])
        v[:,4:]=100.
        self.assertEqual(a['AB_BA'],summarize(v,idx)['contrasts']['BA_minus_AB']['mean'])


    def test_primary_report_bridge(self):
        import summarize_switch as original
        from summarize_six import write_diagnostics
        idx=np.random.default_rng(42).integers(20,size=(500,20))
        # Artificial cap ties make the middle inequality true and the joint order false.
        v=np.tile([0.,0.,5.,0.,7.,8.],(20,1))
        v[:,2]+=np.arange(20)
        rows=[]
        for y in v[:,:4].flat:
            m=np.zeros(H)
            if y: m[H-int(y)-20:H-int(y)]=.25
            rows.append(dict(events=original.score(m,np.zeros((H,3)))))
        series={key:np.zeros((20,4,H)) for key in
                ('main','strict','m','x','y','expected','draws','rM','rF','kM','kF')}
        with tempfile.TemporaryDirectory() as d,patch.object(original,'trajectories',return_value=(rows,series)):
            out=Path(d)
            with patch.object(original.np.random,'default_rng') as factory:
                factory.return_value.integers.return_value=idx
                original.analyze(None,None,out/'primary')
            data=dict(main_Y=summarize(v,idx),main_incidence=summarize((v>0).astype(float),idx),
                      strict_Y=summarize(v*0,idx),strict_incidence=summarize(v*0,idx))
            raw=(out/'primary/results.json').read_bytes()
            write_diagnostics(out,data,data,[])
            bundle=json.loads((out/'diagnostic.json').read_text())
            self.assertTrue(bundle['middle_only']['strictly_positive'])
            self.assertEqual(bundle['joint_timing_status'],'fail')
            self.assertEqual(bundle['middle_only']['loo_positive'],20)
            self.assertEqual(raw,(out/'primary/results.json').read_bytes())

def stress():
    # Match the empirical norm range using artificial directions only. No model or suffix draws.
    n=1605632
    archive=Path(__file__).resolve().parents[2]/'results/narval-measure1/measure.tar'
    with tarfile.open(archive) as a:
        z=[json.loads(gzip.decompress(a.extractfile(f'results/{i}/probe-600.json.gz').read()))['branches']
           for i in range(80) if i%4<2]
    g=torch.Generator().manual_seed(519722)
    direction=torch.randn(n,generator=g)
    direction=direction/direction.norm()
    print('Synthetic first-step stress. Parameter count',n,'L2 bound',1.e-5*math.sqrt(n))
    print('Clock kept at 600 with zero moments. Large-gradient unit-step factor',.1*math.sqrt(1-.999**601)/math.sqrt(.001)/(1-.9**601))
    for k in ('observed','FB','M'):
        for field in ('gradient_norm','step_norm'):
            print(k,field,'min median max',*np.quantile([r[k][field] for r in z],[0,.5,1]))
    for kind in ('dense','single'):
        for norm in [0.,*np.quantile([r['observed']['gradient_norm'] for r in z],[0,.5,1]),max(r['FB']['gradient_norm'] for r in z)]:
            w=torch.nn.Parameter(torch.zeros(n))
            opt=torch.optim.AdamW([w],lr=1e-5,weight_decay=0.)
            grad=direction*norm
            if kind=='single':
                grad.zero_()
                grad[0]=float(norm)
            w.grad=grad
            opt.step()
            stats=check_first(torch.zeros_like(w),w.detach(),grad)
            print(kind,'norm',float(norm),'max_coordinate',stats['max_coordinate'],'L2',w.detach().double().norm().item(),
                  'max_error',stats['max_roundoff'])
if __name__=='__main__':
    stress()
    unittest.main(verbosity=2)
