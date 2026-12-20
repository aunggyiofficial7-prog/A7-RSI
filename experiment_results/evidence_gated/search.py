"""Development/validation only. No shift-file argument or test metric."""
import argparse
import itertools
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

import common as c
from learner import clip, fit_slow, online
from tasks import DEV, VAL, episodes

SEARCH = (41,43,47,53)
G = 18
CAP = 3_500_000
ARMS = ("B","C","D","L")

def metric(cfg, trials):
    by_seed = {}
    for seed, _, _, rows in trials:
        trace = online(cfg, tuple((r.x1,r.x2) for r in rows),
                       lambda t, p: (rows[t].feedback,rows[t].good))
        se = 0.
        for row, (pred, dx, state, gate, _) in zip(rows, trace, strict=True):
            if not all(math.isfinite(v) for v in (pred,dx,state,gate)) or abs(state)>4. or abs(dx)>.750000000001:
                raise ValueError("bound or finiteness failure")
            se += (pred-row.target)**2
        by_seed.setdefault(seed,[]).append(se/len(rows))
    return {k:statistics.mean(v) for k,v in by_seed.items()}

def pick(rows, criterion="val"):
    return min(rows, key=lambda e: (e[criterion],e["id"]))

def main(out):
    out.mkdir()
    (out/"candidates").mkdir(); (out/"events").mkdir()
    dev, val = tuple(episodes(DEV)), tuple(episodes(VAL))
    weights = fit_slow(dev)
    source = c.freeze_files()
    c.write(out/"search_start.json", {"files":source,"platform":[os.uname().sysname,os.uname().machine],"python":platform.python_version(),
          "dev_hash":c.digest(c.encode(dev)), "val_hash":c.digest(c.encode(val)),"slow":weights,
          "search_seeds":SEARCH,"forecast_cap":CAP,"generations":G})
    used, ledger, parentbest = 0, [], {}

    def one(arm, seed, gen, parent, mode, theta, change):
        nonlocal used
        cost = sum(len(rows) for _,_,_,rows in dev+val)
        if used+cost > CAP: raise RuntimeError("forecast budget")
        used += cost  # Charge even failed candidates, and log separately before evaluation.
        cfg = dict(mode=mode,theta=list(theta),slow=weights)
        manifest = dict(arm=arm,seed=seed,generation=gen,parent=parent,config=cfg,change=change,
                        mechanism=mode,hypothesis=c.HYP,references=c.REF,
                        falsification="PROTOCOL.md decision gates",source_digest=c.digest(c.encode(source)),
                        budget={"predictions":cost,"state_abs":4,"step_abs":0.75})
        ident = c.digest(c.encode(manifest))
        c.write(out/"candidates"/(ident+".json"),manifest)
        t, p = time.perf_counter(), time.process_time()
        e = dict(id=ident, arm=arm, seed=seed, generation=gen, parent=parent, charged=cost)
        try:
            d, v = metric(cfg,dev), metric(cfg,val)
            e.update(dev=statistics.mean(d.values()),val=statistics.mean(v.values()),dev_by_seed=d,val_by_seed=v,status="scored")
        except (ArithmeticError, ValueError) as err:
            e.update(status="failed",error=repr(err))
        e.update(wall_s=time.perf_counter()-t,cpu_s=time.process_time()-p,rss_KiB=c.rss())
        c.write(out/"events"/(ident+".json"),e)
        ledger.append(e)
        return e

    zero = (0.,)*4
    one("A",0,0,None,"gated",zero,"frozen generation zero")
    one("slow",0,0,None,"slow",zero,"no writable state")
    one("persist",0,0,None,"persist",zero,"bounded residual persistence")
    for i,(a,b,k) in enumerate(itertools.product((.15,.35,.60,.90),(0.,.08,.24),(.75,2.))):
        one("EWMA",0,i,None,"ewma",(a,b,k,0.),"fixed-rule grid")
    for seed in SEARCH:
        rng = random.Random(seed)
        mutations = [tuple(rng.gauss(0,1) for _ in range(4)) for _ in range(G)]
        for arm in ARMS:
            mode = "direct" if arm=="L" else "gated"
            first = one(arm,seed,0,None,mode,zero,"warm start")
            hist = [first]
            for gen, noise in enumerate(mutations,1):
                valid = [e for e in hist if e["status"]=="scored"]
                if not valid: raise RuntimeError("all parents failed")
                if arm=="B":
                    parent = pick(valid,"dev")
                elif arm=="C":
                    # Non-score-based rotation visits older parents in insertion order on odd rounds.
                    parent = valid[min((gen-1)//2,len(valid)-1) if gen%2 else -1]
                else:
                    top = sorted(valid,key=lambda e:(e["val"],e["id"]))[:3]
                    parent = top[(gen-1)%len(top)]
                prev = c.read(out/"candidates"/(parent["id"]+".json"))["config"]["theta"]
                scale = 1.10 if gen<=9 else .55
                theta = tuple(clip(w+scale*x,6.) for w,x in zip(prev,noise))
                hist.append(one(arm,seed,gen,parent["id"],mode,theta,
                                f"all four controller coordinates perturbed at scale {scale}"))
            parentbest[f"{arm}:{seed}"] = pick([e for e in hist if e["status"]=="scored"])["id"]
    winners = {arm:pick([e for e in ledger if e["arm"]==arm and e["status"]=="scored"])["id"]
               for arm in ("A","B","C","D","L","slow","persist","EWMA")}
    c.write(out/"ledger.json",ledger)
    c.write(out/"freeze.json", {"winners":winners,"per_search_seed":parentbest,"files":source,
          "ledger_hash":c.digest((out/"ledger.json").read_bytes()),"replay_tolerance":1e-10,"charged":used,
          "shift_seed_commitment":(c.HERE/"split_commitment.txt").read_text().strip()})
    print("FROZEN",c.digest((out/"freeze.json").read_bytes()), "charged",used,"proposals",len(ledger))

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    a=ap.parse_args()
    c.limits()
    main(a.out)
