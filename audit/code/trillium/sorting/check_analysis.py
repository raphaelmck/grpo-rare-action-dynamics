"""Synthetic fixtures only. Does not fit a policy, load weights or simulate training."""
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.stats import binomtest
from analyze import timing, score, analyze, summarize_panel
from design import SEEDS, ARMS, MARKS, AUX, config
from diagnostics import diagnostics
from pilot import schedule
from power import exact
from run_sort import run
from task import N, U, PANELS, digest, population, select, probs


def main():
    try:
        run(0, None, None)
        raise AssertionError("release guard failed")
    except PermissionError:
        pass
    assert len(set(s+j for s in SEEDS for j in range(4))) == 120
    assert [config(i)["arm"] for i in range(90)] == list(ARMS)*30
    for n in range(1,31):
        for w in range(n+1):
            assert abs(exact(w,n-w)-binomtest(w,n,.5).pvalue) < 1e-12
    assert exact(0,0) == 1
    slots = np.arange(128)%3
    a = np.zeros((2400,128,3))
    a[-19:,:,2] = .2
    assert timing(a,slots)["established"] == 0
    a[-20,:,2] = .2
    last = timing(a,slots)
    assert last["established"] == 1 and last["T"] == 2400
    a[:20,:,2] = .6
    assert timing(a,slots)["strict_T"] == 20
    a[:20,slots == 0,2] = 0
    assert not timing(a,slots)["strict"] and timing(a,slots)["T"] == 20
    print("Release guard, seeds, exact tests, cap, streak and position checks passed")

    rows = population()
    z = np.tile(np.log([.945,.05,.005]).astype("f"),(N+U*len(PANELS),1))
    s = select(z[:N])
    assert s["temperature"] == 1
    info = dict(selection=s, data=digest(rows), width=1,
                gates=dict(train=True,test=True,positions=True))
    with TemporaryDirectory() as path:
        root = Path(path)
        (root/"forward.json").write_text(json.dumps(info))
        np.savez(root/"forward.npz",raw=z,train=z[:256],test=z[:128],lengths=np.ones(len(rows)))
        check = diagnostics(root)
        assert check["distributions"]["1.0"]["mean_within_source_M_range"] == 0
    cfg = config(0)
    prompts,uniform = schedule(cfg["seed"],2400)
    q = probs(z[:2400],1)
    draws = (np.array(uniform)[:,:,None] >= q.cumsum(1)[:,None,:2]).sum(2)
    a = dict(prompts=prompts,pre=z[:2400],raw=z[:256],refs=np.log(q[:256]),draws=draws,
             panel=np.broadcast_to(z[:128],(2401,128,3)),
             aux=np.broadcast_to(z[N:],(len(MARKS),len(AUX),3)))
    out = score(a,cfg,rows,s)
    assert out["T"] == 2400 and not out["established"] and abs(out["E"]-24) < .001
    assert out["equal_120_bonus_error"] == 0 and out["equal_120_false_pass"] > 0
    np.testing.assert_allclose(out["unfiltered_0_M"],out["unfiltered_0_bonus_error"],rtol=1e-13)
    a["draws"][0,0] = (draws[0,0]+1)%3
    try:
        score(a,cfg,rows,s)
    except AssertionError:
        pass
    else:
        raise AssertionError("corrupted draws accepted")
    print("Synthetic calibration roundtrip, evaluation grading and corrupted-draw rejection passed")
    cens = dict(out,T=2400,E=0,established=0)
    fast = dict(out,T=1800,E=1,established=1)
    result = analyze(dict(A=[fast]*12+[cens]*18, B=[cens]*30, D=[fast]*12+[cens]*18))
    r = result["A_vs_B"]
    assert r["positive_timing"] and r["mean_saving"] == 240 and not r["preservation"]
    assert r["left_only_right_only_both_neither"] == [12,0,0,18]
    assert not result["A_vs_D"]["positive_timing"]
    assert result["A_vs_D"]["p"] == 1
    json.dumps(result,allow_nan=False)
    print("Paired direction, magnitude, joint censoring and all-tie fixtures passed")


if __name__ == "__main__":
    assert __debug__
    main()
