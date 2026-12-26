"""Main study. See PLAN.md. Usage: python study.py [workers]  (finished studies are kept and skipped)"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replication"))
from replicate import *
SEED, GRIDS, PS = 3001, 64, (0., .005, .01, .02, .05); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

def trajectories(S, p, q, pf, shape, rng, prep=.01, ro=.02):
    """One noisy M2 trajectory per copy. S: states x dim (real); returns outcomes states x shape."""
    n, D = S.shape; N = int(np.log2(D)); R = int(np.prod(shape)); pw = 1 << np.arange(N); ix = np.arange(D)
    flips = lambda r: ((rng.random((n*R, N)) < r) * pw).sum(1)
    X = np.repeat(S, R, 0); X = np.take_along_axis(X, ix[None] ^ flips(prep)[:, None], 1).astype(np.complex64)
    def fault(X, a, b):
        e = np.where(rng.random(len(X)) < pf)[0]; k = rng.integers(1, 16, len(e)); ma, mb = 1 << (N-1-a), 1 << (N-1-b)
        for j in range(1, 16):
            r = e[k == j]
            if len(r) == 0: continue
            pa, pb = j // 4, j % 4; Y = X[r]                                   # 0 I, 1 X, 2 Y, 3 Z (phases are irrelevant)
            z = (ma if pa in (2, 3) else 0, mb if pb in (2, 3) else 0); s = np.ones(D, np.float32)
            for m in z:
                if m: s = s * np.where(ix & m, -1, 1)
            X[r] = (Y * s)[:, ix ^ ((ma if pa in (1, 2) else 0) | (mb if pb in (1, 2) else 0))]
        return X
    g = lambda U: U.astype(np.complex64)
    for a, b in pairs(N, q):
        X = one(one(X, g(RY(p[0])), a, N), g(RY(p[1])), b, N)[:, cn(N, a, b)]; X = fault(X, a, b); X = one(X, g(RZ(p[2])), b, N)
    for a, b in pairs(N, 1-q):
        X = one(X, g(RY(p[3])), a, N)[:, cn(N, b, a)]; X = fault(X, b, a); X = one(X, g(RX(p[4])), b, N)
    c = np.cumsum(np.abs(X)**2, 1, dtype=np.float64); y = (c < (rng.random(len(c)) * c[:, -1])[:, None]).sum(1)
    return (np.minimum(y, D-1) ^ flips(ro)).reshape(n, *shape)

def wide_search(N, data, rng):
    a = search("M2", N, 5, data, rng, 8, 32); return a[1], a[2]
def search(arch, N, d, data, rng, starts=4, ev=16):
    best = (-1, None, None)
    for st in range(starts):
        x = np.zeros(d) if st == 0 else rng.uniform(-np.pi, np.pi, d); step = np.pi/4; k = 0; sg = 1; fails = 0
        fx, C = objective(Method(arch, N, x), *data, rng); n = 1
        if fx > best[0]: best = (fx, x.copy(), C)
        while n < ev:
            t = x.copy(); t[k] += sg*step; ft, Ct = objective(Method(arch, N, t), *data, rng); n += 1
            if ft > fx:
                x, fx, fails = t, ft, 0
                if ft > best[0]: best = (ft, t.copy(), Ct)
            else:
                fails += 1
                if sg == 1: sg = -1; continue
            sg = 1; k = (k+1) % d
            if fails >= 2*d: step /= 2; fails = 0
    return best

def run(a):
    fam, N, grid = a; fn = os.path.join(OUT, f"{fam}_{N}_{grid:02d}.json")
    if os.path.exists(fn): return
    rng = np.random.default_rng([SEED, N, grid, fam == "XXZ"])
    g = np.concatenate([rng.uniform(.35, .70, 16), rng.uniform(1.30, 1.65, 16)]); y = np.repeat([0, 1], 16); S = np.stack([ground(fam, N, x) for x in g])
    idx = np.concatenate([rng.permutation(16), 16 + rng.permutation(16)]).reshape(2, 16)
    tr, va = idx[:, :8].ravel(), idx[:, 8:12].ravel(); outer = np.concatenate([tr, va]); data = (S[tr], y[tr], S[va], y[va]); M = {}
    for arch, d in (("M2", 5), ("QR", 1)): f, p, C = search(arch, N, d, data, rng); M[arch] = (Method(arch, N, p), C)
    for n in ("XOR split", "XOR shared", "XOR physics", "Full Z"): m = Method(n, N); M[n] = (m, objective(m, *data, rng)[1])
    o = max([(objective(Method("XZ", N, f), *data, rng), f) for f in (.25, .5, .75)], key=lambda u: u[0][0]); M["XZ"] = (Method("XZ", N, o[1]), o[0][1])
    if N == 12: p, C = wide_search(N, data, np.random.default_rng([SEED, N, grid, fam == "XXZ", 7])); M["M2 wide"] = (Method("M2", N, p), C)
    r2 = np.random.default_rng([SEED+1, N, grid, fam == "XXZ"])
    dist = np.exp(r2.uniform(np.log(.015), np.log(.25), 32)); yf = np.repeat([0, 1], 16); Sf = np.stack([ground(fam, N, x) for x in np.where(yf == 0, 1-dist, 1+dist)])
    out, heads = {}, {}
    for n, (m, C) in M.items():
        Po, Pf = m.prep(S[outer]), m.prep(Sf); R = []; heads[n] = []
        for r in range(5):
            A = m.sample(Po, 8, BS, rng); H = [Head(*flat(A[:, :, i], y[outer]), C) for i in range(5)]; heads[n].append(H[2])
            V = m.sample(Pf, 12, BS, rng); R.append([score(H[i], V[:, :, i], yf) for i in range(5)])
        R = np.mean(R, 0); out[n] = dict(F=R.tolist(), Slow=float(.4*R[0]+.35*R[1]+.25*R[2]), C=C, p=None if m.p is None else np.asarray(m.p).tolist())
        if n in ("M2", "Full Z"):
            T = [F6(N, 0), F6(N, 1)] if n == "M2" else [F5(N)]; e = lambda P: np.concatenate([q @ t for q, t in zip(P, T)], 1)
            out[n]["exact"] = float(f1_score(yf, Head(e(Po), y[outer], C)(e(Pf)), average="macro"))
    P = probs(Sf, "Z", None, 0); sc = lambda n, X: float(np.mean([score(h, X, yf) for h in heads[n]])); nz = {}
    if N == 12:                                                                # zero-angle panel, bit trajectories
        f = lambda p: np.concatenate([F6(N, q)[XOR(N, q)[noisy(draw(P, (12, 8), rng), N, rng)] if p is None else noisy(draw(P, (12, 8), rng), N, rng, q, p)].mean(2) for q in (0, 1)], -1)
        nz["direct XOR"] = sc("XOR split", f(None)); nz["zero M2"] = [sc("XOR split", f(p)) for p in PS]
    if N == 8 or (N == 12 and grid < 16):                                      # selected circuits, state-vector trajectories
        nz["direct Full Z"] = sc("Full Z", F5(N)[noisy(draw(P, (12, 16), rng), N, rng)].mean(2)); ang = M["M2"][0].p
        nz["selected M2"] = [sc("M2", np.concatenate([F6(N, q)[trajectories(Sf, ang, q, p, (12, 8), rng)].mean(2) for q in (0, 1)], -1)) for p in PS]
        nz["clean"] = {k: out[k]["F"][2] for k in ("M2", "Full Z")}
    json.dump(dict(family=fam, N=N, grid=grid, res=out, noise=nz), open(fn+".tmp", "w")); os.replace(fn+".tmp", fn)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time(); J = [(f, N, g) for g in range(GRIDS) for N in (12, 10, 8) for f in ("XXZ", "ISING")]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()) as p:
        for i, _ in enumerate(p.imap_unordered(run, J, chunksize=1), 1):
            if i % 24 == 0: print(i, "of", len(J), "studies,", round(time.time()-t), "s", flush=True)
    print("done", round(time.time()-t), "s")
