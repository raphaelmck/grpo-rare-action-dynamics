"""One matched branch, closed by default pending a separately frozen release."""
from pathlib import Path
import argparse, json, os, gzip
import torch
from restore_measure import Parent,load,digest,same
from measurement import compressed,read

ARMS=('AA','AB','BA','BB')

def assignment(index):
    assert 0<=index<80
    j,r=divmod(index,4)
    return 4*j+r//2,ARMS[r]

def authorize(folder):
    # This file is intentionally absent during preparation and technical calibration.
    release=json.loads((folder/'switch-release.json').read_text())
    assert release['authorized'] is True and release['checks_passed'] is True
    for name in ('switch-protocol.md','switch-predictions.md','switch-gates.json','code.sha256','post600.sha256'):
        assert digest(folder/name)==release['hashes'][name]
    from switch_forecasts import verify
    verify(folder)
    for line in (folder/'code.sha256').read_text().splitlines():
        h,k=line.split()
        assert digest(folder/k)==h
    assert (folder/'switch-predictions.md').stat().st_size>0
    return digest(folder/'switch-release.json')

def run(root,states,index,folder):
    release=authorize(folder)
    source,arm=assignment(index)
    postpath=states/str(source)/'post600.pt'
    checksum=digest(postpath)
    assert checksum=={k:h for h,k in (r.split() for r in (folder/'post600.sha256').read_text().splitlines())}[str(source)+'/post600.pt']
    p=Parent(root,source)
    assert p.cfg['task']=='max' and p.cfg['arm']==arm[0]
    p.restore(load(postpath),600)
    with torch.no_grad(): assert read(p.logits(p.ev)).mean(0).tolist()==p.parent['history'][-1]['eval']
    out=folder/'results'/str(index)
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(index=index,source=source,arm=arm,seed=p.cfg['seed'],post_sha=checksum,release=release)
    checkpoint=out/'resume.pt'
    rows=[]
    if checkpoint.exists():
        snap=load(checkpoint)
        assert snap['metadata']==metadata
        rows=snap['rows']
        p.restore(snap['state'],600+len(rows))
    for t in range(601+len(rows),2401):
        rows.append(p.step(t,arm[1],True))
        if t%300==0:
            state=p.snapshot(t)
            tmp=out/'resume.partial'
            torch.save(dict(metadata=metadata,rows=rows,state=state),tmp)
            same(load(tmp)['state'],state)
            tmp.replace(checkpoint)
            print('progress',index,t,flush=True)
    assert len(rows)==1800
    compressed(out/'run.json.gz',dict(**metadata,history=rows,job=os.environ['SLURM_JOB_ID'],
        letters=p.roles[p.ev,2].tolist(),torch=str(torch.__version__)))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('states',type=Path)
    a.add_argument('index',type=int)
    run(**vars(a.parse_args()),folder=Path.cwd())
