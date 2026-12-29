"""Audit downloaded forward-only arrays and report selection, tails and paired foils."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from task import N, U, PANELS, digest, population, select, gates, probs


def load(root):
    root = Path(root)
    report = json.loads((root/"forward.json").read_text())
    rows = population()
    assert report["data"] == digest(rows)
    with np.load(root/"forward.npz", allow_pickle=False) as f:
        arrays = dict(f)
    raw = arrays["raw"]
    assert raw.shape == (N+len(PANELS)*U, 3) and np.isfinite(raw).all()
    assert arrays["lengths"].shape == (len(rows),)
    assert arrays["lengths"].max() == report["width"]
    sel = select(raw[:N])
    ref = report["selection"]
    for k in ("temperature","train","test"):
        assert sel.get(k) == ref.get(k)
    for a,b in zip(sel["grid"], ref["grid"], strict=True):
        assert a["eligible"] == b["eligible"] and a["temperature"] == b["temperature"]
        np.testing.assert_allclose(a["mean"], b["mean"], rtol=1e-10)
        if a["loss"] is not None:
            np.testing.assert_allclose(a["loss"], b["loss"], atol=1e-12)
    if sel["temperature"]:
        t = sel["temperature"]
        assert arrays["train"].shape == (256,3) and arrays["test"].shape == (128,3)
        p = {k:probs(arrays[k]/np.float32(t), 1.) for k in ("train","test")}
        assert gates(dict(p, test_ids=sel["test"])) == report["gates"]
    return rows, arrays, report


def summary(p):
    h,f,m = p.T
    return dict(n=len(h), mean=p.mean(0).tolist(),
        quantiles=np.quantile(p, [0,.01,.1,.25,.5,.75,.9,.99,1], axis=0).tolist(),
        argmax=np.bincount(p.argmax(1), minlength=3).tolist(),
        h_majority=float((h>.5).mean()), m_le_005=float((m<=.005).mean()),
        m_ge_10pct=float((m>=.1).mean()), f_lt_01=float((f<.01).mean()),
        false_share_of_passes=float(m.sum()/(h.sum()+m.sum())),
        mean_log_ratio=float(np.log(m/h).mean()))


def describe(rows, ids, p):
    slots = np.array([rows[i]["roles"] for i in ids])
    omission = np.array([rows[i]["omit"] for i in ids])
    inversion = np.array([rows[i]["swap"] for i in ids])
    def groups(g):
        return {str(k):summary(p[g == k]) for k in np.unique(g)}
    return dict(all=summary(p), by_M=groups(slots[:,2]), by_F=groups(slots[:,1]),
                by_omission=groups(omission), by_inversion=groups(inversion),
                by_order=groups(slots @ [100,10,1]))


def diagnostics(root):
    rows, data, report = load(root)
    raw = data["raw"]
    s = report["selection"]
    result = dict(temperature=s["temperature"], gates=report.get("gates"),
                  grid=s["grid"], distributions={}, population=report["data"])
    for t in sorted({1., s["temperature"] or 1.}):
        p = probs(raw,t)
        panels = {"candidate":np.arange(N)}
        panels.update({name:np.arange(N+j*U,N+(j+1)*U) for j,name in enumerate(PANELS)})
        d = {name:describe(rows,idx,p[idx]) for name,idx in panels.items()}
        for name in PANELS[1:]:
            delta = p[panels[name]] - p[panels["unfiltered"]]
            d[name]["paired_mean_change"] = delta.mean(0).tolist()
            d[name]["paired_M_absolute_change"] = float(abs(delta[:,2]).mean())
        rot = np.stack([p[panels[k],2] for k in PANELS[:3]])
        d["mean_within_source_M_range"] = float(np.ptp(rot,axis=0).mean())
        if s["temperature"]:
            for name in ("train","test"):
                ids = s[name]
                d[name+"_screen"] = describe(rows, ids, p[ids])
                q = probs(data[name]/np.float32(t),1.)
                d[name+"_actual"] = describe(rows, ids, q)
                d[name+"_max_abs_layout_change"] = abs(p[ids]-q).max(0).tolist()
        result["distributions"][str(t)] = d
    return result


def estimate(timer, forward, n=30):
    # 5 auxiliary panels * 3 batches per read, 4 reads after baseline.
    samples = np.asarray(timer["seconds"])
    assert samples.shape == (20,3) and np.all(samples > 0)
    startup = max(60., forward["setup"]+forward.get("train_seconds",15)+
                  forward.get("test_seconds",1)+30.)
    def hours(x):
        return (startup + 2400*x[2] + 75*x[1]) * 3*n/3600
    return dict(median_seconds=np.median(samples,axis=0).tolist(),
                nominal_hours=hours(np.median(samples,axis=0)),
                planning_hours=1.25*hours(np.quantile(samples,.9,axis=0)),
                startup_allowance= startup)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = diagnostics(root)
    if (root/"timer.json").exists():
        result["cost"] = estimate(*(json.loads((root/(file+".json")).read_text())
                                    for file in ("timer","forward")))
    print(json.dumps(result, indent=2, allow_nan=False))
