"""Validate all expected replay records and package only measurements and manifests."""
from pathlib import Path
import argparse,gzip,json,os,tarfile
from preserve_measure import digest

def collect(folder,natural):
    os.umask(0o077)
    stage='natural' if natural else 'fixed'
    files=[]
    lines=[]
    root=Path((folder/'durable.path').read_text().strip())
    assert root.resolve()==(Path.home()/'projects/allocation/researcher/measure1-preserved').resolve()
    for i in range(80):
        path=folder/'results'/str(i)
        post=digest(path/'post600.pt')
        lines.append(f'{post}  {i}/post600.pt\n')
        for mode in (['fixed','natural'] if natural else ['fixed']):
            inp=path/(mode+'.json.gz')
            run=json.loads(gzip.decompress(inp.read_bytes()))
            assert run['index']==i and run['post600']==post
            if mode=='fixed':
                assert [z['t'] for z in run['rows']]==[200,400,600]
            files.append(inp)
    manifest=folder/'post600.sha256'
    if manifest.exists(): assert manifest.read_text()==''.join(lines)
    else:
        with manifest.open('x') as out: out.writelines(lines)
    files.extend([manifest,folder/'code.sha256',folder/'durable.path',root/'preserved.sha256'])
    if natural: files.append(folder/'natural.sha256')
    target=folder/f'{stage}-records.tar'
    with tarfile.open(target.with_suffix('.partial'),'w') as archive:
        for path in files:
            name=str(path.relative_to(folder)) if path.is_relative_to(folder) else path.name
            archive.add(path,arcname=name,recursive=False)
    target.with_suffix('.partial').replace(target)
    print(digest(target),target.name,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--natural',action='store_true')
    collect(Path.cwd(),a.parse_args().natural)
