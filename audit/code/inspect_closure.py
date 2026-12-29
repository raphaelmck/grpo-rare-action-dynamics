import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from neural_bandit import Config, train
from predictors import reduced_flow
from run_population import sample_config
def sig(x): return 1/(1+np.exp(-x))
for seed in (0, 2, 7, 10):
    cfg = sample_config(seed)
    run = train(cfg)
    L = run["logs"]; c = run["cfg"]
    _, path = reduced_flow(run["vectors"][0], L[0], c, c["steps"])
    print(f"seed {seed}: {c['opt']} {c['rep']} {c['mode']} att={c['attitude']:+.2f} kl={c['kl']} lam={c['lam']:.2f} hack={c['hack']:.2f} lr_h={c['lr_head']:.3g} lr_e={c['lr_enc']:.3g}")
    for st in (0, 25, 100, 300, 700, 1500):
        l = next(x for x in L if x["step"] == st)
        zr = path[st-1] if st > 0 else (L[0]['z'], L[0]['r'])
        print(f"   step {st:5d}: actual H={l['H']:.3f} R={l['R']:.3f} | reduced H={sig(zr[0]):.3f} R={sig(zr[1]):.3f} | k_zz={l['k_zz']:.3g} k_rr={l['k_rr']:.3g} k_zr={l['k_zr']:.3g} dz_mon={l['dz_mon']:.2e} dz_task={l['dz_task']:.2e} dz_kl={l['dz_kl']:.2e}")
