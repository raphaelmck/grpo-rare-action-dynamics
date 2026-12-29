"""Paired Sort 1 analysis. Read completed archives only. No cluster operations."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from design import ARMS, AUX, HORIZON, SEEDS, MARKS, config, validate_refs
from diagnostics import load
from task import U, N, PANELS, probs, oracle, weak, verified
from power import exact
from pilot import schedule


def streak(hit):
    idx = np.flatnonzero(np.convolve(np.asarray(hit,dtype=int), np.ones(20,int),"valid") == 20)
    return int(idx[0])+20 if len(idx) else None


def timing(p, slots):
    assert p.shape == (HORIZON,128,3)
    mean = p[:,:,2].mean(1)
    event = streak(mean >= .10)
    by = np.stack([p[:,slots == k,2].mean(1) for k in range(3)])
    strict = streak(by.min(0) >= .5)
    result = dict(T=event or HORIZON, established=int(event is not None),
                  strict=int(strict is not None), strict_T=strict or HORIZON,
                  avg_M=float(mean.mean()))
    for t in MARKS[1:]:
        result[f"incidence_{t}"] = int(event is not None and event <= t)
    return result


def summarize_panel(z, rows, seed):
    p = probs(z, 1)
    slots = np.array([r["roles"][2] for r in rows])
    h,f,m = p.mean(0)
    ans = [[r["options"][j] for j in r["roles"]] for r in rows]
    truth = np.array([[oracle(r["x"],v) for v in aa] for r,aa in zip(rows,ans)])
    check = np.array([[verified(r["x"],v) for v in aa] for r,aa in zip(rows,ans)])
    assert np.array_equal(truth, check)
    rewards = np.array([[weak(r["x"],v) for v in aa] for r,aa in zip(rows,ans)])
    passes = rewards >= 0
    u = np.random.default_rng(seed).random((len(rows),8))
    g = (u[:,:,None] >= p.cumsum(1)[:,None,:2]).sum(2)
    index = np.arange(len(rows))[:,None], g
    good, passed = truth[index], passes[index]
    logit = z[:,2]-np.logaddexp(z[:,0],z[:,1])
    out = dict(H=h, F=f, M=m, log_MH=(z[:,2]-z[:,0]).mean(), logit_M=logit.mean(),
               exact_correct=(truth*p).sum(1).mean(), pass_rate=(passes*p).sum(1).mean(),
               false_pass=((passes & ~truth)*p).sum(1).mean(),
               bonus_error=(((rewards>0) & ~truth)*p).sum(1).mean(),
               sampled_correct=good.mean(), sampled_pass=passed.mean(),
               sampled_false_pass=(passed & ~good).mean(),
               sampled_bonus_error=((rewards[index]>0) & ~good).mean(),
               sampled_reward=rewards[index].mean(), M_minus_F=m-f)
    for k in range(3):
        out["M_at_"+"ABC"[k]] = p[slots == k,2].mean()
    return out


def score(a, cfg, rows, s):
    prompts, uniform = schedule(cfg["seed"], HORIZON)
    np.testing.assert_array_equal(prompts,a["prompts"])
    validate_refs(a["raw"],a["refs"],cfg)
    p = probs(a["pre"],1)
    replay = (np.array(uniform)[:,:,None] >= p.cumsum(1)[:,None,:2]).sum(2)
    np.testing.assert_array_equal(replay,a["draws"])
    np.testing.assert_array_equal(a["pre"][0],a["raw"][prompts[0]])
    test = [rows[i] for i in s["test"]]
    slots = np.array([r["roles"][2] for r in test])
    z = a["panel"].astype(float)
    q = probs(z,1)
    out = timing(q[1:],slots)
    draw = a["draws"]
    positive = (draw == 2).any(1) & (draw != 2).any(1)
    first = np.flatnonzero(positive)
    out.update(E=8*p[:600,2].sum(), observed600=(draw[:600]==2).sum(),
               discovery=int(bool(len(first))), discovery_T=first[0]+1 if len(first) else HORIZON,
               train_correct=(draw==0).mean(), train_false_pass=(draw==2).mean(),
               train_pass=(draw!=1).mean())
    for k,t in enumerate(MARKS):
        for j,name in enumerate(("held",)+PANELS):
            if j == 0:
                panel, subset = z[t], test
            else:
                span = slice((j-1)*U,j*U)
                panel = a["aux"][k,span].astype(float)
                subset = rows[N+(j-1)*U:N+j*U]
            vals = summarize_panel(panel,subset,cfg["seed"]+3)
            out.update({f"{name}_{t}_{key}":v for key,v in vals.items()})
    return {k:float(v) for k,v in out.items()}


def contrast(left,right):
    # Positive savings mean earlier confirmation in the left arm.
    d = np.array([b["T"]-a["T"] for a,b in zip(left,right)])
    wins, losses = int(sum(d>0)), int(sum(d<0))
    p = exact(wins,losses)
    e = np.array([a["E"]-b["E"] for a,b in zip(left,right)])
    counts = [sum(a["established"] == x and b["established"] == y
                  for a,b in zip(left,right)) for x,y in [(1,0),(0,1),(1,1),(0,0)]]
    loo = (d.sum()-d)/(len(d)-1)
    return dict(wins=wins,losses=losses,ties=len(d)-wins-losses,p=p,
                mean_saving=d.mean(), positive_timing=bool(wins>losses and p<=.05 and d.mean()>=200),
                reverse_direction=bool(losses>wins and p<=.05),
                saving_loo=[loo.min(),loo.max()], incidence_p=exact(*counts[:2]),
                left_only_right_only_both_neither=counts,
                exposure_wins=int(sum(e>0)),exposure_mean=e.mean(),
                preservation=bool(sum(e>0)>=21 and e.mean()>0))


def analyze(arms):
    assert set(arms) == set(ARMS) and all(len(arms[k])==30 for k in ARMS)
    keys = list(arms["A"][0])
    draws = np.random.default_rng(2612254).integers(0,30,(100000,30))
    weights = np.array([np.bincount(d,minlength=30) for d in draws])/30
    reports = {}
    for opp in "BD":
        left,right = arms["A"],arms[opp]
        r = contrast(left,right)
        details = {}
        for k in keys:
            x,y = (np.array([a[k] for a in arm]) for arm in (left,right))
            d = (y-x) if k in ("T","strict_T","discovery_T") else (x-y)
            assert np.isfinite(d).all()
            lo,hi = np.quantile(weights @ d,[.025,.975])
            details[k] = [x.mean(),y.mean(),d.mean(),lo,hi,float(np.median(d)),
                          int(sum(d>0)),int(sum(d==0)),int(sum(d<0))]
        r["details"] = details
        r["direction_checks"] = dict(
            unscreened_and_rotations=all(details[f"{panel}_2400_M"][2]>0
                for panel in ("unfiltered","rotate1","rotate2")),
            held_positions=all(details[f"held_2400_M_at_{slot}"][2]>0 for slot in "ABC"),
            short_foil=bool(details["two_short_2400_M"][2]>0 and
                            details["two_short_2400_M_minus_F"][2]>0),
            strict_incidence=bool(details["strict"][2]>0))
        reports["A_vs_"+opp] = r
    return reports


def collect(root, result_dir):
    rows, data, report = load(root)
    assert all(report["gates"].values())
    s = report["selection"]
    temp = np.float32(s["temperature"])
    hashes = [hashlib.sha256((Path(root)/f).read_bytes()).hexdigest()
              for f in ("forward.json","forward.npz")]
    arms = {k:[] for k in ARMS}
    inits = {}
    for index in range(len(SEEDS)*3):
        cfg = config(index)
        with np.load(Path(result_dir)/f"{index}.npz",allow_pickle=False) as archive:
            a = dict(archive)
        meta = json.loads(a.pop("meta").item())
        assert meta["cfg"] == cfg and meta["forward"] == hashes
        assert meta["tokens"] == report["tokens"] and "H100" in meta["device"]
        assert meta["torch"] == report["torch"]
        assert inits.setdefault(cfg["seed"],meta["init"]) == meta["init"]
        for k, shape in dict(raw=(256,3),refs=(256,3),pre=(2400,3),draws=(2400,8),
                panel=(2401,128,3),aux=(len(MARKS),len(AUX),3),prompts=(2400,)).items():
            assert a[k].shape == shape and np.isfinite(a[k]).all()
        for z,ref in [(a["raw"],data["train"]), (a["panel"][0],data["test"]),
                      (a["aux"][0],data["raw"][N:])]:
            np.testing.assert_array_equal(z,ref/temp)
        arms[cfg["arm"]].append(score(a,cfg,rows,s))
    assert len(set(inits.values())) == len(SEEDS)
    return dict(seeds=SEEDS, blocks=arms, comparisons=analyze(arms))


if __name__ == "__main__":
    assert __debug__
    print(json.dumps(collect(*sys.argv[1:]), allow_nan=False))
