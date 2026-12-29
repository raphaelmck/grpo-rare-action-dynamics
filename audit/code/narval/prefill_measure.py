"""Copy later inventory entries concurrently. The sequential pass always verifies everything."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from preserve_measure import HOME,WORK,inventory,store

def main():
    os.umask(0o077)
    root=Path('durable.path').read_text().strip()
    root=Path(root).resolve()
    assert root==(Path.home()/'projects/allocation/researcher/measure1-preserved').resolve()
    assert root.stat().st_uid==os.getuid() and root.stat().st_mode & 0o077==0
    files=list(inventory(HOME/'measure1',WORK,Path('states.tsv')).items())
    assert len(files)==1513 and sum(p.stat().st_size for _,p in files)==31895511722
    # Visit disjoint tail entries in reverse order. Stop far ahead of the serial writer.
    def fill(j):
        name,path=files[j]
        dst=root/name
        assert dst.resolve().is_relative_to(root)
        if dst.exists() or (root/files[j-128][0]).exists(): return 0
        store(path,dst)
        return 1
    count=0
    with ThreadPoolExecutor(8) as pool:
        for i in range(len(files)-1,179,-32):
            n=sum(pool.map(fill,range(i,max(179,i-32),-1)))
            count+=n
            print('tail copies',count,'lowest index',i-31,flush=True)
            if not n: break
if __name__=='__main__': main()
