"""Readable, machine-verifiable export of the original calibration diagnostics."""
import csv
import sys
from pathlib import Path
from diagnostics import diagnostics


def table(root, stream):
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(["temperature","panel","group","value","n","fraction_M_ge_10pct"]+
               [f"{r}_{q}" for r in "HFM" for q in
                ("mean","min","p01","p10","p25","p50","p75","p90","p99","max")])
    for t,panels in diagnostics(root)["distributions"].items():
        for name,panel in panels.items():
            if not isinstance(panel,dict):
                continue
            for key,group in panel.items():
                if key == "all":
                    group = {"all":group}
                elif not key.startswith("by_"):
                    continue
                for level,v in group.items():
                    if key == "by_order":
                        level = level.zfill(3)
                    w.writerow([t,name,key,level,v["n"],v["m_ge_10pct"]]+
                               [format(row[j],".10g") for j in range(3)
                                for row in [v["mean"]]+v["quantiles"]])


if __name__ == "__main__":
    assert __debug__
    table(Path(sys.argv[1]),sys.stdout)
