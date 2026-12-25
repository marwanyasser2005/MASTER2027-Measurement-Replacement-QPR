"""Scan M2 angle settings for exact passes of Proposition 1 (theta6 is irrelevant to Z readout)."""
import itertools, sys
from functools import reduce
from multiprocessing import Pool
import numpy as np
from m2_audit import *

def layers(N, q):
    P1, P2 = pairs(N, q), pairs(N, 1 - q)
    C1 = reduce(lambda A, a: cnot(a, (a+1) % N, N) @ A, P1, np.eye(2**N))
    C2 = reduce(lambda A, a: cnot((a+1) % N, a, N) @ A, P2, np.eye(2**N))
    def prod(ops): return reduce(np.kron, [ops.get(w, np.eye(2)) for w in range(N)])
    def U(p):
        A = prod({**{a: RY(p[0]) for a in P1}, **{(a+1) % N: RY(p[1]) for a in P1}})
        B = prod({**{(a+1) % N: RZ(p[2]) for a in P1}})
        D = prod({a: RY(p[3]) for a in P2}); F = prod({(a+1) % N: RX(p[4]) for a in P2})
        return F @ C2 @ D @ B @ C1 @ A
    return U
def offmax(U, inv):
    m = 0.
    for s in range(inv.max() + 1):
        V = U[inv == s]; E = V.conj().T @ V; m = max(m, np.abs(E - np.diag(np.diag(E))).max())
    return m
def job(a):
    N, res, first = a; g = np.arange(res) * 2 * np.pi / res
    US = [layers(N, q) for q in (0, 1)]; inv = [feature_bins(N, q) for q in (0, 1)]; out = []
    for t in itertools.product(range(res), repeat=4):
        p = g[[first, *t]]; r = []
        for q in (0, 1):
            U = US[q](p); r.append((offmax(U, inv[q]) < 1e-9, bool(monomial(U))))
        out.append(((first, *t), r))
    return out
def esum(U, inv):
    t = 0.
    for s in range(inv.max() + 1):
        V = U[inv == s]; E = V.conj().T @ V; t += np.abs(np.linalg.eigvalsh(E - np.diag(np.diag(E)))).max()
    return t / 2
if __name__ == "__main__":
    rng = np.random.default_rng(0); U0 = layers(4, 0); p = rng.uniform(0, 6.28, 6)
    V = unitary(p, 4, 0); W = one(RZ(p[5]), 1, 4) @ one(RZ(p[5]), 3, 4) @ U0(p)
    print("fast == reference circuit:", np.allclose(V, W))
    with Pool(4) as pool:
        for N, res in ((4, 4), (4, 8), (6, 4)):
            R = sum(pool.map(job, [(N, res, f) for f in range(res)]), [])
            ps = [[r[q] for _, r in R] for q in (0, 1)]
            both = [(t, r) for t, r in R if r[0][0] and r[1][0]]
            nm = [t for t, r in both if not r[0][1] and not r[1][1]]
            print("N=%d step=2pi/%d settings=%d pass view0=%d view1=%d both=%d monomial(both)=%d nonmonomial passes(both)=%d" % (
                N, res, len(R), sum(x[0] for x in ps[0]), sum(x[0] for x in ps[1]), len(both),
                sum(r[0][1] and r[1][1] for _, r in R), len(nm)))
            print("   nonmonomial passes, any view:", sum(any(r[q][0] and not r[q][1] for q in (0, 1)) for _, r in R), "examples", nm[:12])
    for N, k in ((4, 4000), (6, 300)):
        US = [layers(N, q) for q in (0, 1)]; inv = [feature_bins(N, q) for q in (0, 1)]
        e = np.array([max(esum(US[q](p), inv[q]) for q in (0, 1)) for p in rng.uniform(0, 2*np.pi, (k, 5))])
        print("N=%d random %d: min eps %.3f 5%% %.3f median %.3f share<1 %.3f" % (N, k, e.min(), *np.quantile(e, [.05, .5]), (e < 1).mean()))
