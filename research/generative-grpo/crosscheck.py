"""Small leave-one-out integration fixture. No screening on model performance."""
import argparse
from pathlib import Path
import numpy as np
from train import run,CELLS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--seed",type=int,default=639501)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--temp",type=float,default=3.)
    p.add_argument("--tasks",nargs="+",default=["sort","reverse","copy"])
    args=p.parse_args()
    args.out.mkdir(exist_ok=False)
    for it,task in enumerate(args.tasks):
        with np.load(args.data/(task+".npz")) as f:
            n=len(f["xs"])
            for i in range(n):
                ids=[j for j in range(n) if j!=i]+[i]
                name=f"{task}{i}"
                tree=args.out/(name+"-tree.npz")
                np.savez(tree,**{k:f[k][ids] if f[k].ndim else f[k] for k in f.files})
                a=argparse.Namespace(data=tree,out=args.out/(name+".npz"),ntrain=n-1,
                    cells=CELLS,seed=args.seed+10000*it,steps=args.steps,blocks=args.blocks,
                    rank=args.rank,lr=args.lr,temp=args.temp,kappa=.1)
                run(a)

if __name__=="__main__":
    main()
