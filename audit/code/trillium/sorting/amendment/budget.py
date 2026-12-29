"""One H100 per task. Estimate costs from receipts without reading policy outcomes."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def audit(root):
    with (root/"accounting.txt").open() as f:
        (acct,)=list(csv.DictReader(f,delimiter="|"))
    assert acct["JobID"]==root.name and acct["State"]=="COMPLETED" and acct["ExitCode"]=="0:0"
    assert "gres/gpu=1" in acct["AllocTRES"].split(",")
    records=[]
    core=[]
    diag=[]
    summaries=[]
    for name in list(map(str,range(6)))+["repeat-"+str(i) for i in range(3)]:
        r=json.loads((root/(name+".json")).read_text())
        env=r["metadata"]["environment"]
        assert env["scheduler"]["SLURM_JOB_NAME"]==acct["JobName"]
        assert env["scheduler"]["SLURM_JOB_NODELIST"]==acct["NodeList"]
        records.append(r)
        with np.load(root/(name+".npz"),allow_pickle=False) as f:
            a=f["times"]
        if not name.startswith("repeat"):
            core.extend(a[:,0].tolist())
            scheduled=[6,12,24,48,72,96] if len(a)==96 else [6,12,24,48]
            diag.extend(a[np.array(scheduled)-1,1].tolist())
        summaries.append({k:r[k] for k in ("file","size","seconds","write_seconds",
                                           "peak_bytes","core_seconds","diagnostic_seconds","sha256")})
    elapsed=int(acct["ElapsedRaw"])
    assert elapsed<=1800 and sum(x["seconds"] for x in records)<=elapsed+1
    assert len(core)==480 and len(diag)==32
    # Charge 75 s per job for scheduler startup, model load, initial arrays,
    # post-run checks and compressed output. Cost at each observed percentile.
    def forecast(q):
        step=float(np.quantile(core,q))
        mark=float(np.quantile(diag,q))
        ab=75+4800*step+6*mark
        d=75+2400*step+4*mark
        return dict(step_seconds=step,landmark_seconds=mark,ab_seconds=ab,d_seconds=d,
                    base_hours=90*d/3600,extension_hours=60*(ab-d)/3600,
                    total_hours=(60*ab+30*d)/3600)
    return dict(job=root.name,elapsed_seconds=elapsed,H100_hours=elapsed/3600,
                max_bytes=max(x["peak_bytes"] for x in records),
                archive_bytes=sum(x["size"] for x in records),
                write_seconds=sum(x["write_seconds"] for x in records),
                runs=summaries,environment=records[0]["metadata"]["environment"],
                median=forecast(.5),p90=forecast(.9),
                p90_with_25pct_hours=1.25*forecast(.9)["total_hours"],
                planned_hours=(60*24+30*13)/60,ceiling_hours=(60*30+30*16)/60)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
