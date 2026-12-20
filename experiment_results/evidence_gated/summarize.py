"""Readable per-generation and held-out exports from a completed run."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from common import read

def main(run,out):
    ledger = read(run/"train"/"ledger.json")
    v = read(run/"verified"/"verdict.json")
    freeze = read(run/"train"/"freeze.json")
    print("verdict",v["verdict"],v["failures"])
    print("validation",v["validation"],"vs start",v["versus_start"])
    print("strongest",v["strongest"],"worst shift",v["regressions"])
    print("by arm: validation, shifted MSE/adaptation/return")
    for k,s in v["shift_summary"].items(): print(k,v["validation_summary"].get(k),s)
    out.mkdir(exist_ok=True)
    keys=["arm","seed","generation","id","parent","status","dev","val","best_val_so_far","finalist","charged","wall_s","cpu_s","rss_KiB"]
    with (out/"generations.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,keys,lineterminator="\n"); w.writeheader()
        best={}
        for e in ledger:
            slot=e["arm"],e["seed"]
            row={k:e.get(k) for k in keys if k in e}
            if e["status"]=="scored": best[slot]=min(best.get(slot,float("inf")),e["val"])
            w.writerow(dict(row,best_val_so_far=best.get(slot),finalist=e["id"]==freeze["winners"][e["arm"]]))
    with (out/"shift.csv").open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n"); w.writerow(["region","metric","baseline","D","D_relative_gain_pct","CI_low_pct","CI_high_pct"])
        for r,group in v["shift"].items():
            for m,d in group.items(): w.writerow([r,m,d["baseline"],d["candidate"],d["improvement_pct"],*d["ci95_pct"]])
    for g in range(19):
        print("D generation",g,round(mean(e["val"] for e in ledger if e["arm"]=="D" and e["generation"]==g),6))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path); p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.run,a.out)
