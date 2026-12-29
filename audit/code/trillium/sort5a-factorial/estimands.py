"""Design fixtures for independent review. No access to models or runs."""
from math import comb
import numpy as np

N, T = 30, 2400

def score(x):
    """Cells A+, P+, A-neutral, P-neutral with parent at index zero."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (N, 4, T+1) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("incomplete or invalid panel")
    b = x[:,:,0]
    if not np.array_equal(b[:,:2], b[:,2:]):
        raise ValueError("within-history baseline mismatch")
    y = x[:,:,1:]
    u = y.mean(2)
    g = (y-b[:,:,None]).mean(2)
    c = (y[:,:2]-y[:,2:]).mean(2)
    d, n = g[:,0]-g[:,1], g[:,2]-g[:,3]
    i = c[:,0]-c[:,1]
    total = u[:,0]-u[:,1]
    for v in (d-n, total-(u[:,2]-u[:,3])):
        np.testing.assert_allclose(v, i, rtol=0, atol=2e-15)
    np.testing.assert_allclose(d, total-(b[:,0]-b[:,1]), rtol=0, atol=2e-15)
    w, l = int((d>0).sum()), int((d<0).sum())
    k = w+l
    p = min(1., 2*sum(comb(k,j) for j in range(min(w,l)+1))/2**k)
    decision = "inconclusive" if p>.05 else "supported" if w>l else "contradicted"
    return dict(raw=u, gain=g, total=total, D=d, N=n, I=i, bonus_effect=c,
                wins=w, ties=N-k, losses=l, p=p, sign_decision=decision,
                practical_point_forecast=bool(total.mean()>=.05))
