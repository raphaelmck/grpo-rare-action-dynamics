"""Operations on conditional probabilities in breadth-first order."""
import numpy as np
from tasks import roles, strings


def softmax(z):
    x = np.exp(z-z.max(axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)


def leaves(q, length):
    p = np.ones((*q.shape[:-2],1))
    start = 0
    for _ in range(length):
        end = start+p.shape[-1]
        p = (p[...,None]*q[...,start:end,:]).reshape(*p.shape[:-1],-1)
        start = end
    assert start == q.shape[-2]
    return p


def condition(p, width):
    levels = []
    while p.shape[-1] > 1:
        child = p.reshape(*p.shape[:-1],-1,width)
        p = child.sum(-1)
        levels.append(child/p[...,None])
    np.testing.assert_allclose(p,1,rtol=1e-12)
    return np.concatenate(levels[::-1],axis=-2)


def aggregate(p, r):
    return np.stack([(p*(r==k)).sum(-1) for k in range(3)],axis=-1)


def refs(base, r, length):
    p = leaves(base,length)
    h,f,m = aggregate(p,r).T
    refs = {"A":base}
    for key in ["B","P"]:
        factor = (h+m+.9*f)/(h+m)
        if key == "B":
            scale = np.where(r==0, (1+.9*f/h)[:,None],1.)
        else:
            scale = factor[:,None]
        target = p*np.where(r==1,.1,scale)
        q = condition(target,base.shape[-1])
        reconstructed = leaves(q,length)
        np.testing.assert_allclose(reconstructed,target,rtol=2e-12)
        np.testing.assert_allclose(aggregate(reconstructed,r)[:,1],.1*f,rtol=2e-12)
        if key=="P":
            np.testing.assert_allclose((reconstructed/p)[r!=1],
                np.broadcast_to(scale,p.shape)[r!=1],rtol=2e-12)
        refs[key] = q
    return refs


def load(path):
    with np.load(path) as a:
        task, xs, alpha = str(a["task"]),a["xs"],a["alphabets"]
        assert set(alpha)=={"0123456789"}
        r = roles(task,xs,alpha)
        return task,xs,r,a["z"].astype(float),a["h"]


if __name__=="__main__":
    import sys
    for path in sys.argv[1:]:
        task,xs,r,z,_ = load(path)
        length = len(xs[0])
        print(task, xs)
        for temp in (1,1.5,2,2.5,3,4,5):
            q = softmax(z/temp)
            p = leaves(q,length)
            refs(q,r,length)
            mass = aggregate(p,r)
            print(temp,"H F M",mass.mean(0).round(6),"H range",mass[:,0].min().round(5),mass[:,0].max().round(5))
            if temp==1:
                outputs=strings("0123456789",length)
                print("modes",[outputs[i] for i in p.argmax(1)])
