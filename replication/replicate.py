"""Independent re-implementation of the grid benchmark (Tables I and II, Fig. 2d) from the
description in the paper. Not the original code: seeds, optimizer details and library
versions differ, so agreement is expected only within sampling uncertainty.
Usage: python replicate.py [grids] [base_seed]   -> results.json
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(v, "1")
import json, sys, time, warnings
from functools import lru_cache
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")
W = {4: .40, 8: .35, 16: .25}; BS = (4, 8, 16, 32, 64); CS = (.1, 1., 10.)

@lru_cache(None)
def spins(N): return 1 - 2 * ((np.arange(2**N)[:, None] >> np.arange(N - 1, -1, -1)) & 1)
def ground(fam, N, g):
    z = spins(N); D = 2**N; ix = np.arange(D); zz = (z * np.roll(z, -1, 1)).sum(1).astype(float)
    r, c, v = [], [], []
    if fam == "XXZ":                                       # zero-magnetization sector
        keep = np.where(z.sum(1) == 0)[0]; pos = -np.ones(D, int); pos[keep] = np.arange(len(keep))
        for i in range(N):
            m = (1 << (N-1-i)) | (1 << (N-1-(i+1) % N)); s = keep[z[keep, i] != z[keep, (i+1) % N]]
            r.append(pos[s]); c.append(pos[s ^ m]); v.append(np.full(len(s), 2.))
        H = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (len(keep),)*2) + sp.diags(g * zz[keep])
    else:
        keep = ix
        for i in range(N): r.append(ix); c.append(ix ^ (1 << i)); v.append(np.full(D, -g))
        H = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (D, D)) + sp.diags(-zz)
    x = eigsh(H, k=1, which="SA", v0=np.ones(H.shape[0]) + 1e-3*np.cos(np.arange(H.shape[0])))[1][:, 0]
    out = np.zeros(D); out[keep] = x; return out / np.linalg.norm(out)
def pairs(N, q): return [(a, (a+1) % N) for a in range(q, N, 2)]
def one(S, g, w, N):
    T = S.reshape(len(S), 2**w, 2, -1); return np.einsum("ab,xibj->xiaj", g, T).reshape(len(S), -1)
@lru_cache(None)
def cn(N, c, t):
    i = np.arange(2**N); return i ^ (((i >> (N-1-c)) & 1) << (N-1-t))
def RY(a): c, s = np.cos(a/2), np.sin(a/2); return np.array([[c, -s], [s, c]])
def RX(a): c, s = np.cos(a/2), np.sin(a/2); return np.array([[c, -1j*s], [-1j*s, c]])
def RZ(a): return np.diag([np.exp(-.5j*a), np.exp(.5j*a)])
def probs(S, arch, p, q):
    N = int(np.log2(S.shape[1])); S = S.astype(complex)
    if arch == "M2":
        for a, b in pairs(N, q): S = one(one(S, RY(p[0]), a, N), RY(p[1]), b, N)[:, cn(N, a, b)]; S = one(S, RZ(p[2]), b, N)
        for a, b in pairs(N, 1-q): S = one(S, RY(p[3]), a, N)[:, cn(N, b, a)]; S = one(S, RX(p[4]), b, N)
    elif arch == "QR":
        for k in range(N-1):
            a, b = (k, k+1) if q == 0 else (N-1-k, N-2-k)
            S = one(S, RY(p[0]), a, N)[:, cn(N, a, b)][:, cn(N, b, a)]
    elif arch == "X":
        for w in range(N): S = one(S, np.array([[1, 1], [1, -1]])/2**.5, w, N)
    P = np.abs(S)**2; return P / P.sum(1, keepdims=True)
@lru_cache(None)
def F6(N, q):
    z = spins(N); a, b = map(list, zip(*pairs(N, q)))
    return np.stack([z[:, a].mean(1), z[:, b].mean(1), (z[:, a]*z[:, b]).mean(1), z.mean(1), (z*(-1.)**np.arange(N)).mean(1), (z*np.roll(z, -1, 1)).mean(1)], 1)
@lru_cache(None)
def F5(N): f = F6(N, 0)[:, 3:]; return np.concatenate([f, f[:, :2]**2], 1)
@lru_cache(None)
def XOR(N, q):                                             # outcome map of zero-angle M2
    i = np.arange(2**N)
    for a, b in pairs(N, q): i = cn(N, a, b)[i]
    for a, b in pairs(N, 1-q): i = cn(N, b, a)[i]
    return i
def draw(P, shape, rng):                                   # outcomes: states x shape
    return np.stack([np.minimum(np.searchsorted(np.cumsum(p), rng.random(shape)), len(p)-1) for p in P])
def pre(T, y, cuts): c = np.cumsum(T[y], 2); return np.stack([c[:, :, k-1] / k for k in cuts], 2)
class Method:
    """sample(states, episodes, copies) -> features[state, episode, budget index, feature]"""
    def __init__(s, name, N, p=None): s.n, s.N, s.p = name, N, p
    def prep(s, S):
        if s.n in ("M2", "QR"): return [probs(S, s.n, s.p, q) for q in (0, 1)]
        Z = probs(S, "Z", None, 0); return [Z, probs(S, "X", None, 0)] if s.n == "XZ" else [Z]
    def sample(s, P, E, cuts, rng):
        N, M = s.N, max(cuts); h = [k//2 for k in cuts]
        if s.n in ("M2", "QR"): return np.concatenate([pre(F6(N, q), draw(P[q], (E, M//2), rng), h) for q in (0, 1)], -1)
        if s.n == "XOR split": return np.concatenate([pre(F6(N, q)[XOR(N, q)], draw(P[0], (E, M//2), rng), h) for q in (0, 1)], -1)
        if s.n == "XZ":
            kz = [max(1, int(round(s.p*k))) for k in cuts]; kx = [k-j for k, j in zip(cuts, kz)]
            return np.concatenate([pre(F5(N), draw(P[0], (E, max(kz)), rng), kz), pre(F5(N), draw(P[1], (E, max(kx)), rng), kx)], -1)
        y = draw(P[0], (E, M), rng)
        T = {"Full Z": lambda: F5(N), "XOR shared": lambda: np.concatenate([F6(N, q)[XOR(N, q)] for q in (0, 1)], 1),
             "XOR physics": lambda: np.concatenate([F6(N, q)[XOR(N, q)] for q in (0, 1)] + [F5(N)[:, 3:]], 1)}[s.n]()
        return pre(T, y, cuts)
class Head:
    def __init__(s, X, y, C):
        s.m = X.mean(0); d = X.std(0); s.s = np.where(d < 1e-12, 1, d); s.c = LogisticRegression(C=C, max_iter=500).fit((X-s.m)/s.s, y)
    def __call__(s, X): return s.c.predict((X-s.m)/s.s)
def score(h, X, y):                                        # X: state x report x feature
    return np.mean([f1_score(y, h(X[:, r]), average="macro") for r in range(X.shape[1])])
def flat(X, y): return X.reshape(-1, X.shape[-1]), np.repeat(y, X.shape[1])
def objective(m, Str, ytr, Sva, yva, rng):
    cuts = (4, 8, 16); A = m.sample(m.prep(Str), 4, cuts, rng); V = m.sample(m.prep(Sva), 4, cuts, rng); best = (-1, None)
    for C in CS:
        v = sum(W[b] * score(Head(*flat(A[:, :, i], ytr), C), V[:, :, i], yva) for i, b in enumerate(cuts))
        if v > best[0]: best = (v, C)
    return best
def search(arch, N, d, data, rng):                         # 4 starts x 16 evaluations, start 0 at zero
    best = (-1, None, None)
    for st in range(4):
        x = np.zeros(d) if st == 0 else rng.uniform(-np.pi, np.pi, d); step = np.pi/4; k = 0; sg = 1; fails = 0
        fx, C = objective(Method(arch, N, x), *data, rng); n = 1
        if fx > best[0]: best = (fx, x.copy(), C)
        while n < 16:
            t = x.copy(); t[k] += sg*step; ft, Ct = objective(Method(arch, N, t), *data, rng); n += 1
            if ft > fx: x, fx, fails = t, ft, 0; best = max(best, (ft, t.copy(), Ct), key=lambda u: u[0])
            else:
                fails += 1
                if sg == 1: sg = -1; continue
            sg = 1; k = (k+1) % d
            if fails >= 2*d: step /= 2; fails = 0
    return best
def noisy(y, N, rng, circ_q=None, p=0.):                    # shared faults, optional faulty circuit
    fl = lambda r: ((rng.random(y.shape + (N,)) < r) * (1 << np.arange(N))).sum(-1)
    y = y ^ fl(.01)
    if circ_q is None: return y ^ fl(.02)
    for lay, prs in enumerate((pairs(N, circ_q), pairs(N, 1-circ_q))):
        for a, b in prs:
            c, t = (a, b) if lay == 0 else (b, a); y = cn(N, c, t)[y]
            e = rng.random(y.shape) < p; k = rng.integers(1, 16, y.shape); xa, xb = np.isin(k // 4, (1, 2)), np.isin(k % 4, (1, 2))
            y = y ^ (e & xa) * (1 << (N-1-c)) ^ (e & xb) * (1 << (N-1-t))
    return y ^ fl(.02)
def study(a):
    fam, N, grid, seed = a; rng = np.random.default_rng([seed, N, grid, fam == "XXZ"])
    g = np.concatenate([rng.uniform(.35, .70, 16), rng.uniform(1.30, 1.65, 16)]); y = np.repeat([0, 1], 16); S = np.stack([ground(fam, N, x) for x in g])
    idx = np.concatenate([rng.permutation(16), 16 + rng.permutation(16)]).reshape(2, 16)
    tr, va = idx[:, :8].ravel(), idx[:, 8:12].ravel(); outer = np.concatenate([tr, va])
    data = (S[tr], y[tr], S[va], y[va]); M = {}
    for arch, d in (("M2", 5), ("QR", 1)): f, p, C = search(arch, N, d, data, rng); M[arch] = (Method(arch, N, p), C)
    for n in ("XOR split", "XOR shared", "XOR physics", "Full Z"): m = Method(n, N); M[n] = (m, objective(m, *data, rng)[1])
    o = [(objective(Method("XZ", N, f), *data, rng), f) for f in (.25, .5, .75)]; o = max(o, key=lambda u: u[0][0]); M["XZ"] = (Method("XZ", N, o[1]), o[0][1])
    r2 = np.random.default_rng([seed+1, N, grid, fam == "XXZ"])   # final states only after heads are fixed
    dist = np.exp(r2.uniform(np.log(.015), np.log(.25), 32)); yf = np.repeat([0, 1], 16); Sf = np.stack([ground(fam, N, x) for x in np.where(yf == 0, 1-dist, 1+dist)])
    out = {}; heads = []
    for n, (m, C) in M.items():
        Po, Pf = m.prep(S[outer]), m.prep(Sf); R = []
        for run in range(5):
            A = m.sample(Po, 8, BS, rng); H = [Head(*flat(A[:, :, i], y[outer]), C) for i in range(5)]
            if n == "XOR split": heads.append(H[2])
            V = m.sample(Pf, 12, BS, rng); R.append([score(H[i], V[:, :, i], yf) for i in range(5)])
        R = np.mean(R, 0); out[n] = dict(F=R.tolist(), Slow=float(.4*R[0]+.35*R[1]+.25*R[2]), C=C, p=None if m.p is None else np.asarray(m.p).tolist())
        if n in ("M2", "Full Z"):                            # unlimited-copy reference
            T = [F6(N, 0), F6(N, 1)] if n == "M2" else [F5(N)]
            e = lambda P: np.concatenate([q @ t for q, t in zip(P, T)], 1); out[n]["exact"] = float(f1_score(yf, Head(e(Po), y[outer], C)(e(Pf)), average="macro"))
    if N == 12:                                             # Fig. 2(d): 16 copies, frozen clean split-XOR heads
        P = probs(Sf, "Z", None, 0); G = {}
        for name, p in (("direct", None), ("0.0", 0.), ("0.01", .01), ("0.05", .05)):
            v = []
            for H in heads:
                X = []
                for q in (0, 1):
                    k = draw(P, (12, 8), rng); w = noisy(k, N, rng, None if p is None else q, p or 0.); X.append(F6(N, q)[XOR(N, q)[w] if p is None else w].mean(2))
                v.append(score(H, np.concatenate(X, -1), yf))
            G[name] = float(np.mean(v))
        out["noise"] = G
    return dict(family=fam, N=N, grid=grid, res=out)
if __name__ == "__main__":
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 8; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2027; t = time.time()
    J = [(f, N, g, seed) for N in (12, 8) for f in ("XXZ", "ISING") for g in range(G)]
    with Pool(os.cpu_count()) as p: R = p.map(study, J, chunksize=1)
    json.dump(R, open(f"results_seed{seed}.json", "w"), indent=1); print("studies", len(R), "seconds", round(time.time()-t))
