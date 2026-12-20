"""Holdout custodian and independent score/replay process. Does not import search."""
import argparse
import hashlib
import json
import math
import random
import statistics as st
from pathlib import Path

import common as c
from learner import online
from tasks import DEV, VAL, REGIMES, episodes

METRICS = ("mse","adapt","return")
NAMES = ("A","B","C","D","L","slow","persist","EWMA")

def audit(folder):
    freeze = c.read(folder/"freeze.json")
    start = c.read(folder/"search_start.json")
    actual = c.freeze_files()
    if freeze["files"]!=actual or start["files"]!=actual:
        raise ValueError("code/protocol hash drift")
    raw = (folder/"ledger.json").read_bytes()
    if c.digest(raw)!=freeze["ledger_hash"]: raise ValueError("ledger tampered")
    ledger = json.loads(raw)
    known, results = {}, {}
    if set(freeze["winners"])!=set(NAMES) or len(ledger)!=331: raise ValueError("missing arms or trials")
    slots = {(arm,seed,gen) for arm in ("B","C","D","L") for seed in (41,43,47,53) for gen in range(19)}
    slots |= {("EWMA",0,i) for i in range(24)} | {(x,0,0) for x in ("A","slow","persist")}
    if sum(e["charged"] for e in ledger)!=freeze["charged"] or any(e["charged"]!=10368 for e in ledger) or freeze["charged"]>3500000:
        raise ValueError("resource ledger wrong")
    for e in ledger:
        ident = e["id"]
        mraw = (folder/"candidates"/(ident+".json")).read_bytes()
        if c.digest(mraw)!=ident or c.read(folder/"events"/(ident+".json"))!=e or ident in known:
            raise ValueError("archive event or identifier mismatch")
        m = json.loads(mraw)
        slot = (m["arm"],m["seed"],m["generation"])
        if slot not in slots or slot!=(e["arm"],e["seed"],e["generation"]): raise ValueError("duplicate or invalid slot")
        slots.remove(slot)
        p = m["parent"]
        needs_parent = m["arm"] in ("B","C","D","L") and m["generation"]>0
        if e["parent"]!=p or needs_parent != (p is not None): raise ValueError("missing parent")
        if p is not None and (p not in known or known[p]["status"]!="scored" or
            (known[p]["arm"],known[p]["seed"])!=slot[:2] or known[p]["generation"]>=slot[2]):
            raise ValueError("bad lineage")
        if m["source_digest"]!=c.digest(c.encode(actual)) or m["config"]["slow"]!=start["slow"]:
            raise ValueError("candidate version drift")
        known[ident] = e
        if e["status"]=="scored": results.setdefault(e["arm"],[]).append(e)
    if slots: raise ValueError("incomplete evaluation schedule")
    if len(list((folder/"events").glob("*.json")))!=len(known) or len(list((folder/"candidates").glob("*.json")))!=len(known):
        raise ValueError("unrecorded trials")
    for arm, ident in freeze["winners"].items():
        if min(results[arm],key=lambda e:(e["val"],e["id"]))["id"]!=ident: raise ValueError("selection mismatch")
    return freeze, known

def run_scores(cfg, dataset):
    raw = []
    for seed, regime, rep, rows in dataset:
        observed = tuple((x.x1,x.x2) for x in rows)
        permitted = tuple((x.feedback,x.good) for x in rows)
        predicted = list(online(cfg,observed,lambda t,p:permitted[t]))
        if len(predicted)!=len(rows): raise ValueError("missing prediction")
        squares = [(p[0]-r.target)**2 for p,r in zip(predicted,rows)]
        if any(not math.isfinite(x) for x in squares): raise ValueError("nonfinite score")
        raw.append(dict(seed=seed,regime=regime,episode=rep,mse=math.fsum(squares)/96,
          adapt=math.fsum(squares[24:30]+squares[72:78])/12,return_=math.fsum(squares[48:54])/6,
          max_step=max(abs(p[1]) for p in predicted),max_state=max(abs(p[2]) for p in predicted),
          low_gate=sum(p[3]<.1 for p in predicted), clipped=sum(p[4] for p in predicted)))
    for row in raw: row["return"] = row.pop("return_")
    return raw

def blocks(raw, regime, metric):
    out={}
    for e in raw:
        if regime=="all" or e["regime"]==regime: out.setdefault(e["seed"],[]).append(e[metric])
    return [st.mean(out[k]) for k in sorted(out)]

def compare(baseline, candidate):
    def diff(xs, ys):
        return 100.*(1. - st.mean(ys)/st.mean(xs))
    r = random.Random(8001)
    n=len(baseline)
    boot=[]
    for _ in range(5000):
        idx=r.choices(range(n),k=n)
        boot.append(diff([baseline[i] for i in idx],[candidate[i] for i in idx]))
    boot.sort()
    return {"baseline":st.mean(baseline),"candidate":st.mean(candidate),"improvement_pct":diff(baseline,candidate),
            "ci95_pct":[boot[124],boot[4874]]}

def main(folder, seal, dst):
    freeze, ledger = audit(folder)
    val = tuple(episodes(VAL))
    start = c.read(folder/"search_start.json")
    if c.digest(c.encode(val))!=start["val_hash"]: raise ValueError("validation changed")
    configs = {arm:c.read(folder/"candidates"/(ident+".json"))["config"] for arm,ident in freeze["winners"].items()}
    # Independently replay validation scores before opening the shifted seed file.
    vraw={k:run_scores(conf,val) for k,conf in configs.items()}
    for k, ident in freeze["winners"].items():
        per_seed = dict(zip(VAL,blocks(vraw[k],"all","mse")))
        if any(abs(score-ledger[ident]["val_by_seed"][str(seed)])>1e-10 for seed,score in per_seed.items()):
            raise ValueError("independent validation replay disagrees")
    strongest = min((k for k in NAMES if k!="D"), key=lambda k:(st.mean(blocks(vraw[k],"all","mse")),k))
    d_validation = blocks(vraw["D"],"all","mse")
    v = compare(blocks(vraw[strongest],"all","mse"),d_validation)
    own = compare(blocks(vraw["A"],"all","mse"),d_validation)
    dst.mkdir()
    raw_seeds = seal.read_bytes()
    if hashlib.sha256(raw_seeds).hexdigest()!=freeze["shift_seed_commitment"]:
        raise ValueError("shift seed commitment mismatch")
    seeds = json.loads(raw_seeds)
    if len(set(seeds))!=8 or set(seeds)&(set(DEV)|set(VAL)): raise ValueError("invalid shift seeds")
    shifted = tuple(episodes(seeds,shifted=True))
    configs.update(no_gate={**configs["D"],"mode":"no_gate"},no_state={**configs["D"],"mode":"slow"})
    charged = sum(len(rows) for _,_,_,rows in shifted)*len(configs)
    if charged>100000: raise ValueError("test budget exceeded")
    # Single forward pass per frozen config. Scoring only; no training follows.
    raw = {k:run_scores(conf,shifted) for k,conf in configs.items()}
    shift = {reg:{m:compare(blocks(raw[strongest],reg,m),blocks(raw["D"],reg,m)) for m in METRICS}
             for reg in ("all",*REGIMES)}
    regress = [{"regime":r,"metric":m,"regression_pct":-x["improvement_pct"]}
               for r, vals in shift.items() for m,x in vals.items() if x["improvement_pct"] < -2.]
    fail = []
    if v["improvement_pct"] < 5.: fail.append("validation improvement below +5% versus "+strongest)
    if v["ci95_pct"][0] <= 0.: fail.append("validation paired interval not strictly positive")
    if own["improvement_pct"]<5.: fail.append("validation improvement below +5% versus frozen start")
    if regress: fail.append("shift regression(s) exceed 2%")
    if any(e["max_state"]>4. or e["max_step"]>.750000000001 for rows in raw.values() for e in rows):
        fail.append("state or update bound exceeded")
    result = dict(verdict="FAIL" if fail else "PASS",failures=fail,strongest=strongest,validation=v,versus_start=own,
      shift=shift,regressions=regress,shift_hash=c.digest(c.encode(shifted)),shift_forecasts=charged,
      independent_validation_replays=len(vraw), failed_trials=sum(e["status"]!="scored" for e in ledger.values()),
      freeze_hash=c.digest((folder/"freeze.json").read_bytes()), rss_KiB=c.rss(),
      shift_summary={k:{m:st.mean(blocks(rs,"all",m)) for m in METRICS} for k,rs in raw.items()},
      validation_summary={k:st.mean(blocks(rs,"all","mse")) for k,rs in vraw.items()})
    c.write(dst/"validation_episodes.json",vraw); c.write(dst/"shift_episodes.json",raw)
    c.write(dst/"verdict.json",result)
    print(result["verdict"],"strongest",strongest,"replayed",len(vraw),"test predictions",charged)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path); ap.add_argument("seed_seal",type=Path); ap.add_argument("out",type=Path)
    a=ap.parse_args()
    c.limits()
    main(a.run,a.seed_seal,a.out)
