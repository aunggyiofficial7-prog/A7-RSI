"""Trusted candidate interpreter: fixed code, bounded numeric configs only."""
import math

def clip(x, bound):
    return min(bound, max(-bound, x))

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def fit_slow(data):
    xx = zz = xz = xy = zy = 0.
    for _, _, _, episode in data:
        for x,z,_,y,_ in episode:  # Only noisy feedback, never clean targets.
            xx += x*x; zz += z*z; xz += x*z; xy += x*y; zy += z*y
    det = xx*zz - xz*xz
    if det <= 0: raise ValueError("singular slow fit")
    return [(zz*xy-xz*zy)/det, (xx*zy-xz*xy)/det]

def online(config, features, feedback):
    # Predict and update are split to enforce predict-before-feedback.
    mode, (a,b,c,d), (wx,wz) = config["mode"], config["theta"], config["slow"]
    s = 0.
    for t, (x,z) in enumerate(features):
        pred = wx*x + wz*z + s
        value, good = feedback(t, pred)  # Interface exposes neither target nor next step.
        err = value - pred
        q = 1. if good else -1.
        mag = min(abs(err), 4.) / 2.
        g = 1.
        if mode in ("gated", "no_gate"):
            if mode == "gated":
                g = sigmoid(b*q - c*mag - d*abs(s)/4.)
            raw = g*sigmoid(a)*clip(err, 2.)
        elif mode == "direct":
            # Same four fitted params, same evidence. One directly estimated gain.
            raw = clip(0.5 + 0.5*math.tanh(a+b*q-c*mag-d*abs(s)/4.), 1.) * clip(err, 2.)
        elif mode == "ewma":
            raw = (a if good else b)*clip(err, c)
        elif mode == "persist":
            raw = err
        elif mode == "slow":
            raw = 0.
        else:
            raise ValueError("unknown candidate mode")
        nxt = clip(s + clip(raw,.75), 4.)
        yield pred, nxt-s, nxt, g, abs(raw) > .75
        s = nxt
