"""Instrumented execution of study/study.py. Nothing in the repository is modified: results go to a temporary folder.
Records every ground state, objective call, head fit, scoring call and measured copy, in order of execution."""
import os, sys, json, tempfile, hashlib, collections
REPO = sys.argv[1]
sys.path[:0] = [os.path.join(REPO, "study"), os.path.join(REPO, "replication")]
import numpy as np, replicate as rep, study
LOG = []; STAGE = ["dev-states"]
def wrap(mod, name, fn): setattr(mod, name, fn)
o_ground, o_draw, o_obj, o_score, o_traj, o_probs = rep.ground, rep.draw, rep.objective, rep.score, study.trajectories, rep.probs
def ground(fam, N, g): LOG.append(("ground", STAGE[0], float(g))); return o_ground(fam, N, g)
def draw(P, shape, rng): LOG.append(("copies", STAGE[0], len(P) * int(np.prod(shape)), id(rng))); return o_draw(P, shape, rng)
def objective(m, Str, ytr, Sva, yva, rng):
    LOG.append(("objective", m.n, len(Str), len(Sva), hashlib.sha1(Str.tobytes()).hexdigest()[:8], hashlib.sha1(Sva.tobytes()).hexdigest()[:8])); return o_obj(m, Str, ytr, Sva, yva, rng)
def score(h, X, y): LOG.append(("score", STAGE[0], X.shape[0], X.shape[1])); return o_score(h, X, y)
def traj(S, p, q, pf, shape, rng, **k): LOG.append(("copies", "trajectory", len(S) * int(np.prod(shape)), id(rng))); return o_traj(S, p, q, pf, shape, rng, **k)
class Head(rep.Head):
    def __init__(s, X, y, C): LOG.append(("fit", STAGE[0], X.shape[0], X.shape[1])); super().__init__(X, y, C)
for m in (rep, study):
    wrap(m, "ground", ground); wrap(m, "draw", draw); wrap(m, "objective", objective); wrap(m, "score", score); wrap(m, "Head", Head)
study.trajectories = traj
real_rng = np.random.default_rng
def rng_spy(seed=None): LOG.append(("rng", list(map(int, seed)) if isinstance(seed, (list, tuple)) else seed)); return real_rng(seed)
np.random.default_rng = rng_spy
study.OUT = tempfile.mkdtemp()
def run(fam, N, grid):
    LOG.clear(); STAGE[0] = "run"; study.run((fam, N, grid)); L = list(LOG)
    g = [i for i, e in enumerate(L) if e[0] == "ground"]; dev, fin = g[:32], g[32:]; obj = [i for i, e in enumerate(L) if e[0] == "objective"]
    fits_after = [i for i, e in enumerate(L) if e[0] == "fit" and i > fin[-1]]
    print(f"\n=== {fam} N={N} grid={grid}"); q = [e[1] for e in L if e[0] == "rng"]; print("seeded generators, in order:", [x for x in q if isinstance(x, list)], "| unseeded ones created by scipy.eigsh and never used, because a start vector is given:", sum(x is None for x in q))
    print("ground states: development", len(dev), "final", len(fin), "| final parameters equal any development parameter:", bool({L[i][2] for i in dev} & {L[i][2] for i in fin}))
    print("order: dev states at log", (dev[0], dev[-1]), "| objectives", (obj[0], obj[-1]), "| FINAL STATES", (fin[0], fin[-1]), "| first final head fit", fits_after[0])
    print("  selection finished before final states were generated:", obj[-1] < fin[0], "| final heads fitted after final states were generated:", fits_after[0] > fin[-1])
    c = collections.Counter(e[1] for e in L if e[0] == "objective"); print("objective calls:", dict(c), "| states per objective (train, validate):", {(e[2], e[3]) for e in L if e[0] == "objective"}, "| distinct (train, validate) sets:", len({(e[4], e[5]) for e in L if e[0] == "objective"}))
    sel = sum(e[2] for e in L[:fin[0]] if e[0] == "copies"); print("selection copies in total:", sel, "| per objective:", sel // len(obj), "| M2 and QRNN each:", 64 * sel // len(obj), "| wide search:", (c["M2"] - 64) * sel // len(obj))
    # final stage: per method five runs, each a development draw followed by a fresh final draw
    F = [e for e in L[fin[-1]:] if e[0] in ("copies", "fit", "score")]; seq = []; cur = None
    for e in F:
        if e[0] == "copies": seq.append(["copies", e[2]])
        elif seq and seq[-1][0] == e[0]: seq[-1][1] += 1
        else: seq.append([e[0], 1])
    print("final stage, first method, sequence of (event, amount):", seq[:14])
    return L
if __name__ == "__main__":
    for a in (("XXZ", 8, 0), ("ISING", 12, 20)): L = run(*a)
    # per-method totals in the final stage, from the sample() calls themselves
    np.random.default_rng = real_rng; tot = collections.defaultdict(lambda: [0, 0]); S = np.abs(real_rng(0).normal(size=(32, 256))); S /= np.linalg.norm(S, axis=1, keepdims=True)
    for n, p in (("M2", np.zeros(5)), ("QR", np.zeros(1)), ("XOR split", None), ("XOR shared", None), ("XOR physics", None), ("Full Z", None), ("XZ", .25), ("XZ", .5), ("XZ", .75)):
        m = rep.Method(n, 8, p); r = []
        for k, E, cuts in ((24, 8, rep.BS), (32, 12, rep.BS), (16, 4, (4, 8, 16)), (8, 4, (4, 8, 16))): LOG.clear(); X = m.sample(m.prep(S[:k]), E, cuts, real_rng(1)); r.append(sum(e[2] for e in LOG if e[0] == "copies"))
        print(f"{n:12s} {'' if p is None or n != 'XZ' else p}: final training per run {r[0]}, x5 = {5*r[0]} | reporting per run {r[1]}, x5 = {5*r[1]} | one objective {r[2]} + {r[3]} = {r[2]+r[3]} | features {X.shape[-1]}")
