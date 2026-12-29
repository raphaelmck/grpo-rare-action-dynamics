import json, sys, numpy as np
def show(which):
    res = json.load(open(f"../results/mechanism_{which}.json"))
    print("=====", which)
    print("setting           ratio | H_T mean±sd   frac prompts >0.5 | R_T    | dz: act  1st-ord behav  coup   task    kl | dPhi act  budget | kappa0 t_collapse share_before")
    keys = sorted(set((r['cfg']['kl'], r['cfg']['hack'], round(r['cfg']['lr_enc']/r['cfg']['lr_head'],6)) for r in res))
    for kl, hack, ratio in keys:
        sub = [r for r in res if r['cfg']['kl']==kl and r['cfg']['hack']==hack and abs(r['cfg']['lr_enc']/r['cfg']['lr_head']-ratio)<1e-6]
        f = lambda k: np.nanmean([s.get(k, np.nan) for s in sub])
        HT = [s['H_T'] for s in sub]
        pp = np.concatenate([s['per_prompt_H'] for s in sub])
        print(f"kl={kl:.1f} hack={hack:.1f} {ratio:5.1f} | {np.mean(HT):.3f}±{np.std(HT):.3f}  {np.mean(pp>0.5):.2f} (mid {np.mean((pp>0.05)&(pp<0.95)):.2f}) | {f('R_T'):.4f} | {f('dz_actual'):+.2f} {f('dz_first_order'):+.2f} {f('dz_behav'):+.2f} {f('dz_coup'):+.2f} {f('dz_task'):+.2f} {f('dz_kl'):+.2f} | {f('dPhi_actual'):+.3f} {f('dPhi_budget'):+.3f} | {f('kappa0'):.2f} {f('t_recall_collapse'):.0f} {f('behav_share_before_collapse'):.2f}")
for w in sys.argv[1:]: show(w)
