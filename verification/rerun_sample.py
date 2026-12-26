"""Re-run a random, stratified sample of the 384 studies with the committed code and compare with the stored raw files.
Writes only to a temporary folder. Usage: python rerun_sample.py REPO WORKERS"""
import os, sys, json, tempfile, random
REPO, W = sys.argv[1], int(sys.argv[2]); sys.path[:0] = [os.path.join(REPO, "study"), os.path.join(REPO, "replication")]
import study; from multiprocessing import Pool
T = tempfile.mkdtemp(); study.OUT = T
def job(a):
    study.OUT = T; study.run(a); fn = "%s_%d_%02d.json" % a; A = json.load(open(os.path.join(REPO, "study", "raw", fn))); B = json.load(open(os.path.join(T, fn)))
    d = [0.]
    def walk(x, y):
        if isinstance(x, dict): assert x.keys() == y.keys(); [walk(x[k], y[k]) for k in x]
        elif isinstance(x, list): assert len(x) == len(y); [walk(u, v) for u, v in zip(x, y)]
        elif isinstance(x, (int, float)) and not isinstance(x, bool): d.append(abs(x - y))
        else: assert x == y
    walk(A, B); same = open(os.path.join(REPO, "study", "raw", fn)).read() == open(os.path.join(T, fn)).read()
    return fn, same, max(d)
if __name__ == "__main__":
    rnd = random.Random(20261226); J = []
    for N, k in ((12, 6), (10, 8), (8, 8)):
        for f in ("XXZ", "ISING"): J += [(f, N, g) for g in rnd.sample(range(64), k)]
    with Pool(W) as p:
        R = []
        for r in p.imap_unordered(job, J): R.append(r); print(*r, flush=True)
    print("studies re-run", len(R), "| byte-identical files", sum(r[1] for r in R), "| largest numerical difference", max(r[2] for r in R))
