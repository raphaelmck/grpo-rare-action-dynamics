"""Synthetic CPU fixtures for planned estimands. No archives or training."""
import numpy as np
from scipy.special import log_softmax
from scipy.stats import binomtest


def coordinates(z):
    h,f,m = np.moveaxis(log_softmax(z.astype(float),axis=-1),-1,0)
    u = np.logaddexp(m,f)
    out = np.stack([m-h,f-h,m-f,m,f,h,m-(h+f)/2,np.exp(m),np.exp(f),np.exp(h),
                    np.exp(u),np.exp(m-u),u-h,m-u],-1)
    return out.mean(-2)


def effects(a):
    ap,bp,az,bz = a
    dz,dp,ba,bb = az-bz,ap-bp,ap-az,bp-bz
    np.testing.assert_allclose(dp-dz,ba-bb,atol=1e-12)
    return np.stack((dz,dp,ba,bb,dp-dz))


def decision(d):
    assert np.isfinite(d).all()
    n = np.count_nonzero(d)
    w = np.count_nonzero(d>0)
    p = binomtest(w,n,.5).pvalue if n else 1.
    return (int(p<=.05)*int(np.sign(2*w-n)),p)


def check():
    for n,cut in [(30,21),(20,15),(10,9)]:
        for w in [cut-1,cut]:
            v = np.r_[np.ones(w),-np.ones(n-w),np.zeros(30-n)]
            assert decision(v)[0] == int(w>=cut)
            assert decision(-v)[0] == -int(w>=cut)
    assert decision(np.zeros(30)) == (0,1.)
    assert decision(np.r_[np.ones(21),-10*np.ones(9)])[0]==1
    rng = np.random.default_rng(2719003)
    z = rng.normal(size=(4,30,6,128,3)).astype(np.float32)
    z[:,:,1,0,2] = -1000
    v = coordinates(z)
    assert np.isfinite(v).all()
    np.testing.assert_allclose(v[...,0],(z[...,2].astype(float)-z[...,0]).mean(-1),atol=1e-12)
    np.testing.assert_allclose(v[...,10],v[...,7]+v[...,8],atol=1e-13)
    np.testing.assert_allclose(v[...,9]+v[...,10],1,atol=1e-13)
    a = effects(v.mean(2))
    np.testing.assert_allclose(a[...,0],a[...,12]+a[...,13],atol=1e-12)
    np.testing.assert_allclose(a[...,0]-a[...,1],a[...,2],atol=1e-12)
    np.testing.assert_allclose(a[...,6],a[...,0]-a[...,1]/2,atol=1e-12)
    idx = np.random.default_rng(2719002).integers(0,30,size=(1000,30))
    np.testing.assert_allclose(a[:,idx].mean(2),effects(v.mean(2)[:,idx].mean(2)),atol=1e-12)
    toy = np.array([[8,6,4],[5,4,3],[7,4,4],[6,3,2]])
    np.testing.assert_array_equal(effects(toy)[4],[2,1,-1])
    print("PASS sign cutoffs, reverse, ties, discordant mean, log stability, equal orders,",
          "partition, centered log, interaction direction and joint resampling")


if __name__ == "__main__":
    assert __debug__
    check()
