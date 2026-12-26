"""Proposition 2, checked with code that shares nothing with analysis/ except the comparison in part 5.
Backward evolution O -> U^dag O U is done exactly: Pauli strings with coefficients that are integer polynomials in c_k = cos(theta_k), s_k = sin(theta_k).
Usage: python verification/proposition_2.py REPO"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"          # small matrices, one thread is fastest
import itertools, os, sys, time
import numpy as np
REPO = sys.argv[1]; T0 = time.time(); NS = (4, 6, 8, 10, 12, 14, 16)
M = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1])}
def table():                                                      # images of the 16 two-qubit Pauli strings under CNOT (control first)
    G = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]); t = {}
    for a, b in itertools.product("IXYZ", repeat=2):
        O = G.T @ np.kron(M[a], M[b]) @ G
        for c, d in itertools.product("IXYZ", repeat=2):
            v = np.trace(np.kron(M[c], M[d]) @ O).real / 4
            if abs(v) > .5: t[a, b] = (c, d, round(v))
    return t
CX = table()
mul = lambda p, k, s=1: {tuple(e + (i == k) for i, e in enumerate(m)): s * v for m, v in p.items()}      # polynomial times one variable
def add(D, S, p):
    q = D.setdefault(S, {})
    for m, v in p.items():
        q[m] = q.get(m, 0) + v
        if q[m] == 0: del q[m]
    if not q: del D[S]
def rot(D, ax, k, w):                                             # rotation by theta_k about ax on qubit w. Variables: 0..4 = c1..c5, 5..9 = s1..s5
    R = {"Y": {"Z": ("X", -1), "X": ("Z", 1)}, "X": {"Z": ("Y", 1), "Y": ("Z", -1)}, "Z": {"X": ("Y", -1), "Y": ("X", 1)}}[ax]; E = {}
    for S, p in D.items():
        if S[w] in R: o, g = R[S[w]]; add(E, S, mul(p, k)); add(E, S[:w] + (o,) + S[w+1:], mul(p, k + 5, g))
        else: add(E, S, p)
    return E
def cnot(D, c, t):
    E = {}
    for S, p in D.items(): a, b, g = CX[S[c], S[t]]; L = list(S); L[c], L[t] = a, b; add(E, tuple(L), {m: g * v for m, v in p.items()})
    return E
pairs = lambda N, q: [(a, (a + 1) % N) for a in range(q, N, 2)]
def m2(N, q): return [g for a, b in pairs(N, q) for g in (("Y", 0, a), ("Y", 1, b), (a, b), ("Z", 2, b))] + [g for a, b in pairs(N, 1 - q) for g in (("Y", 3, a), (b, a), ("X", 4, b))]
def qrnn(N, q):
    st = [(k, k + 1) if q == 0 else (N - 1 - k, N - 2 - k) for k in range(N - 1)]; return [g for a, b in st for g in (("Y", 0, a), (a, b), (b, a))]
ONE = {(0,) * 10: 1}; Zs = lambda N, *w: tuple("Z" if i in w else "I" for i in range(N))
def image(circ, N, i):
    D = {Zs(N, i): ONE}
    for g in reversed(circ): D = cnot(D, *g) if len(g) == 2 else rot(D, *g)
    return D
def prod(N, fac, pre):                                            # product of single-qubit sums. fac: {qubit: [(pauli, variable or None, sign)]}
    D = {("I",) * N: {tuple(int(i in pre[0]) for i in range(10)): pre[1]}}
    for w, terms in fac.items():
        E = {}
        for S, p in D.items():
            for P, k, g in terms: add(E, S[:w] + (P,) + S[w+1:], {m: g * v for m, v in p.items()} if k is None else mul(p, k, g))
        D = E
    return D
def total(*Ds):
    E = {}
    for D in Ds:
        for S, p in D.items(): add(E, S, p)
    return E
C1, C2, C3, C4, C5, S1, S2, S3, S4, S5 = range(10); zA = [("Z", C1, 1), ("X", S1, -1)]; zB = [("Z", C2, 1), ("X", S2, -1)]; xB = [("X", C2, 1), ("Z", S2, 1)]; Y = [("Y", None, 1)]
def closed(N, q):                                                 # Lemma 2 of the supplement
    F = {}; B = dict(pairs(N, q))
    for a, b in pairs(N, q):
        a2 = (b + 1) % N; b2 = B[a2]                              # (b, a2) is a second-layer pair, (a2, b2) the next first-layer pair
        F[b] = total(prod(N, {a: zA, b: zB, a2: zA}, ((C4,), 1)), prod(N, {b: xB, a2: zA}, ((S4, C3), -1)), prod(N, {a: zA, b: Y, a2: zA}, ((S4, S3), 1)))
        F[a2] = total(prod(N, {a2: zA}, ((C5,), 1)), prod(N, {a2: Y, b2: xB, b: xB}, ((S5, C4, C3), 1)), prod(N, {a2: Y, b2: xB, a: zA, b: Y}, ((S5, C4, S3), -1)), prod(N, {a2: Y, b2: xB, a: zA, b: zB}, ((S5, S4), 1)))
    return F
off = lambda D: {S: p for S, p in D.items() if set(S) & {"X", "Y"}}
PAT = list(itertools.product((0, 1, 2), repeat=5))                # for each angle: 0 sin = 0, 1 cos = 0, 2 neither
zero = lambda m, t: any((e and k < 5 and t[k] == 1) or (e and k >= 5 and t[k - 5] == 0) for k, e in enumerate(m))
fam = lambda t: all(t[i] == 0 for i in (0, 1, 3, 4)) or (t[1] == t[3] == 1 and all(t[i] == 0 for i in (0, 2, 4)))
print("== 1. M2: images of all Z_i equal the closed forms, term by term. 2. No cancellation. 3. All 243 zero patterns of (cos, sin)")
for N in NS:
    for q in (0, 1):
        F = closed(N, q); G = m2(N, q); I = {i: image(G, N, i) for i in range(N)}; assert all(I[i] == F[i] for i in range(N))
        A = [a for a, _ in pairs(N, q)]; B = [b for _, b in pairs(N, q)]
        for a in A:                                               # strings with Y on a come from the image of Z_a alone
            assert all(S[a] != "Y" for i in A if i != a for S in I[i]); assert all(S[a] == "Y" for S, p in off(I[a]).items() if any(m[S5] for m in p)); assert all((S[a] == "Y") == any(m[S5] for m in p) for S, p in I[a].items())
        for b in B: assert all(S[b] == "I" for i in B if i != b for S in I[i])                        # only the image of Z_b acts on b
        SA, SB = total(*(I[a] for a in A)), total(*(I[b] for b in B)); assert all(len(p) == 1 for D in (SA, SB) for p in off(D).values())       # every coefficient is one monomial
        assert len(off(SA)) == sum(len(off(I[a])) for a in A) and len(off(SB)) == sum(len(off(I[b])) for b in B)                              # nothing merged
        ok = lambda D, t: all(zero(next(iter(p)), t) for p in off(D).values()); good = [t for t in PAT if ok(SA, t) and ok(SB, t)]; assert good == [t for t in PAT if fam(t)]
        for t in good: assert all(all(zero(m, t) for m in p) for i in range(N) for p in off(I[i]).values())                                    # then every single Z_i has a diagonal image
    print(f"N={N:2d}: closed forms exact | off-diagonal strings: first sum {len(off(SA))}, second sum {len(off(SB))}, none merge | sums diagonal in {len(good)} of 243 patterns, exactly families (a) and (b) | {time.time()-T0:.0f} s")
print("== 4. QRNN")
def reduce(p):                                                    # polynomial in c = x0, s = x5 modulo c^2 + s^2 = 1 -> {(power of c, 0 or 1 of s)}
    r = {}
    for m, v in p.items():
        c, s = m[0], m[5]; todo = [(c, s, v)]
        while todo:
            c, s, v = todo.pop()
            if s >= 2: todo += [(c, s - 2, v), (c + 2, s - 2, -v)]
            else: r[c, s] = r.get((c, s), 0) + v
    return {k: v for k, v in r.items() if v}
for N in (4, 6, 8, 10, 12):
    for q in (0, 1):
        G = qrnn(N, q); o = list(range(N)) if q == 0 else list(range(N))[::-1]; first, last = o[0], o[-1]
        assert all(image(G, N, o[k]) == {Zs(N, o[k + 1]): ONE} for k in range(N - 1)); assert last in [b for _, b in pairs(N, q)]
        L = image(G, N, last); assert all(S[first] in "ZX" and all(S[i] in "IZ" for i in o[1:]) for S in L)
        blk = {"Z": {}, "X": {}}                                  # basis pattern: middle qubits 1, last qubit 0
        for S, p in L.items():
            g = (-1) ** sum(S[i] == "Z" for i in o[1:-1])
            for m, v in p.items(): blk[S[first]][m] = blk[S[first]].get(m, 0) + g * v
        assert reduce(blk["Z"]) == {(1, 0): 1} and reduce(blk["X"]) == {(0, 1): -1}
    print(f"N={N:2d}: images are single Z except on the last scanned qubit, whose block is exactly cos Z - sin X ({len(L)} strings)")
print("== 5. The circuits above are the circuits of the study (replication/replicate.py), and direct test of the bin effects")
sys.path.insert(0, os.path.join(REPO, "replication")); from replicate import probs, F6
def emb(N, d): o = np.eye(1); [o := np.kron(o, d.get(w, M["I"])) for w in range(N)]; return o
def dense(circ, N, th):
    U = np.eye(2**N, dtype=complex); x = np.arange(2**N); b = lambda w: (x >> (N - 1 - w)) & 1
    for g in circ:
        if len(g) == 2: P = np.zeros((2**N,) * 2); P[x ^ (b(g[0]) << (N - 1 - g[1])), x] = 1; U = P @ U
        else: U = emb(N, {g[2]: np.cos(th[g[1]]/2) * M["I"] - 1j*np.sin(th[g[1]]/2) * M[g[0]]}) @ U
    return U
rng = np.random.default_rng(0); worst = 0; res = {"in": 0., "out": 9.}; n = 0; PI = np.pi
def resid(U, N, q):
    inv = np.unique(F6(N, q).round(9), axis=0, return_inverse=True)[1].ravel(); r = 0
    for s in range(inv.max() + 1): e = U[inv == s].conj().T @ U[inv == s]; r = max(r, np.abs(e - np.diag(np.diag(e))).max())
    return r
mono = lambda U: bool(((np.abs(U) > 1e-9).sum(0) == 1).all())
for N in (4, 6):
    for q in (0, 1):
        for _ in range(12):
            th = rng.uniform(-3, 3, 5); S = np.eye(2**N); worst = max(worst, np.abs(np.abs(dense(m2(N, q), N, th).T)**2 - probs(S, "M2", th, q)).max(), np.abs(np.abs(dense(qrnn(N, q), N, th).T)**2 - probs(S, "QR", th, q)).max())
        for k in range(40):
            z = rng.integers(-3, 4, 5) * PI; a = z.copy(); a[2] = rng.uniform(-3, 3); b = z.copy(); b[[1, 3]] += PI/2
            for th in (a, b): U = dense(m2(N, q), N, th); res["in"] = max(res["in"], resid(U, N, q)); assert mono(U)
            U = dense(qrnn(N, q), N, z); res["in"] = max(res["in"], resid(U, N, q)); assert mono(U)
            for th in (a, b):                                     # leave the families by 0.05 in one angle that matters
                i = rng.choice([0, 1, 3, 4]); t = th.copy(); t[i] += .05; U = dense(m2(N, q), N, t); res["out"] = min(res["out"], resid(U, N, q)); assert not mono(U)
            t = z.copy(); t[0] += .05; U = dense(qrnn(N, q), N, t); res["out"] = min(res["out"], resid(U, N, q)); n += 5
print(f"largest difference of outcome probabilities {worst:.1e} | {n} settings: largest off-diagonal effect entry inside the families {res['in']:.1e}, smallest 0.05 rad outside {res['out']:.1e}")
print(f"all checks passed, {time.time()-T0:.0f} s")
