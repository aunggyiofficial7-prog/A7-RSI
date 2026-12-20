"""Versioned synthetic workload; only the verifier materializes shifted episodes."""
import random
from collections import namedtuple

DEV = (101, 103, 107, 109, 113, 127)
VAL = (211, 223, 227, 229, 233, 239)
REGIMES = ("step", "drift", "burst")
STEPS, REPLICATES = 96, 3
Row = namedtuple("Row", "x1 x2 target feedback good")

def episodes(seeds, shifted=False):
    for seed in seeds:
        for ri, regime in enumerate(REGIMES):
            for rep in range(REPLICATES):
                r = random.Random(seed * 100003 + ri * 101 + rep)
                width = 2.2 if shifted else 1.55
                a, c = (r.uniform(-width, width) for _ in range(2))
                b = -a + r.uniform(-0.40, 0.40)
                signs = [r.choice((-1, 1)) for _ in range(4)]
                slope = (0.065 if shifted else 0.045) if regime == "drift" else 0.0
                rows = []
                for t in range(STEPS):
                    phase, age = divmod(t, 24)
                    x1, x2 = r.uniform(-1, 1), r.uniform(-1, 1)
                    target = 1.2*x1 - 0.8*x2 + (a, b, a, c)[phase] + slope*signs[phase]*age
                    contam = r.random() < (0.21 if shifted else 0.12)
                    if regime == "burst" and (8 <= age < (15 if shifted else 13)):
                        contam = r.random() < (0.87 if shifted else 0.80)
                    if contam:
                        noise = r.choice((-1, 1))*r.uniform(1.25, 4.0 if shifted else 2.8)
                        good = r.random() < (0.32 if shifted else 0.17)
                    else:
                        noise = r.gauss(0.0, 0.20 if shifted else 0.12)
                        good = r.random() < (0.81 if shifted else 0.93)
                    rows.append(Row(x1, x2, target, target+noise, good))
                yield seed, regime, rep, tuple(rows)
