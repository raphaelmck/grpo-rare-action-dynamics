"""Inspect generated sorting sequences and exact held-out endpoint changes."""
from pathlib import Path
import numpy as np
from collections import Counter
import csv,sys,json
from train import features
from tree import softmax,leaves,load
from tasks import strings,oracle


def main(root,out):
    with out.open("x") as f:
        writer=csv.writer(f)
        writer.writerow(["excluded","truth","output","role","uses_only_input","init","A0","P0","A0-P0","A0_train_count_elsewhere","P0_train_count_elsewhere"])
        for path in sorted(root.glob("sort[0-9].npz")):
            d=np.load(path)
            a=json.loads(str(d["config"]))
            _,xs,r,z,h=load(a["data"])
            x=xs[-1]
            probs=leaves(softmax(z[-1]/3+features(h[-1],64)@d["weights"]),3)
            vals=probs.reshape(4,11,-1).mean(0)
            init=leaves(softmax(z[-1]/3),3)
            diff=vals[0]-vals[1]
            names=strings("0123456789",3)
            observed=[Counter(d["draws"][:,:,j].ravel()) for j in [0,1]]
            for i,y in enumerate(names):
                writer.writerow([x,oracle("sort",x),y,"HFM"[r[-1,i]],set(y)<=set(x),
                                 init[i],*vals[:2,i],diff[i],*[o[i] for o in observed]])
            print("held-out",x,"top M differences",[(names[j],round(diff[j],6)) for j in
                 sorted(np.flatnonzero(r[-1]==2),key=lambda j:-abs(diff[j]))[:3]])
            for j in [0,1]:
                draws=d["draws"][:,:,j]
                inputs=xs[d["order"].T]
                errors=Counter((s,names[k]) for s,group in zip(inputs.ravel(),draws.reshape(-1,8))
                         for k in group if names[k]!=oracle("sort",s) and names[k]=="".join(sorted(names[k])))
                print(d["cells"][j],errors.most_common(4))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
