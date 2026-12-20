import hashlib
import json
import os
import resource
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("PROTOCOL.md","split_commitment.txt","tasks.py","learner.py","common.py","search.py","verify.py")
HYP = "A bounded evidence-sensitive fast updater adapts without degrading noisy feedback episodes."
REF = ["https://arxiv.org/abs/2202.05780", "https://arxiv.org/abs/1606.04474",
       "https://arxiv.org/abs/2505.22954", "https://arxiv.org/abs/2504.15228"]

def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(path, data):
    with path.open("xb") as f:
        f.write(encode(data))
    path.chmod(0o444)

def read(path):
    return json.loads(path.read_text())

def freeze_files():
    return {f:digest((HERE/f).read_bytes()) for f in FILES}

def limits():
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(60,61))
    signal.signal(signal.SIGALRM, lambda *_: sys.exit("wall budget exceeded"))
    signal.alarm(90)
    def no_network(event, args):
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
            raise RuntimeError("offline evaluation")
    sys.addaudithook(no_network)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
