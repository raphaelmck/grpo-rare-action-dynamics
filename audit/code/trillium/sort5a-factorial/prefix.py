"""Review fixture for the proposed comparison of two complete paired receipts.
Each per-step receipt contains canonical byte strings, or their SHA-256 digests.
It is the future producer's responsibility to verify the bytes independently.
"""
def boundary(bonus, neutral, horizon=2400):
    if len(bonus)!=horizon or len(neutral)!=horizon:
        raise ValueError("incomplete")
    first=None
    for t,(a,b) in enumerate(zip(bonus,neutral),1):
        if a["stream"]!=b["stream"]:
            raise ValueError(("stream",t))
        if first is not None:
            continue
        for key in ("before","draws","k3"):
            if a[key]!=b[key]:
                raise ValueError((key,t))
        group=a["draws"]
        if len(group)!=8 or not set(group)<={0,1,2}:
            raise ValueError(("group",t))
        change=0<group.count(2)<8
        for key in ("adv","reward_score"):
            if (a[key]!=b[key])!=change:
                raise ValueError((key,t))
        if change:
            first=t
        elif a["after"]!=b["after"]:
            raise ValueError(("post-state",t))
    return first

def test():
    same=dict(stream="s",before="weights",draws=(2,)*8,k3="k",
              adv="a",reward_score="r",after="post")
    fm=dict(same,draws=(2,)*7+(1,))
    new=dict(fm,adv="a2",reward_score="r2")
    assert boundary([same],[same],1) is None
    assert boundary([same,new],[same,fm],2)==2
    assert boundary([new,dict(same,before="different")],[fm,same],2)==1
    for t,key in ((0,"after"),(1,"before"),(1,"k3"),(1,"draws"),(2,"stream")):
        x=[same,new,same]
        x[t]=dict(x[t],**{key:"error"})
        try:
            boundary(x,[same,fm,same],3)
        except ValueError:
            continue
        raise AssertionError((t,key))
    print("PASS first effective group, terminal contact, no contact, corrupt paired receipts")
