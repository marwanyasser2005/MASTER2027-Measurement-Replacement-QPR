"""Tolerance-free check of the pi/4 grid at N=4. Every matrix entry lies in Z[zeta16]/2^m. We evaluate all entries modulo a prime
under all eight embeddings zeta16 -> r. Entries of E_s times 2^16 have integer coefficients of size at most 2^16 < p/2, so an entry
vanishes exactly if and only if all eight residues vanish."""
import numpy as np, itertools, time
def prime():
    q = (1 << 28) // 16
    while True:
        p = 16*q+1
        if all(p % d for d in range(3, int(p**.5)+1, 2)): return p
        q += 1
p = prime(); g = next(x for x in range(2, 1000) if pow(x, (p-1)//2, p) == p-1); z0 = pow(g, (p-1)//16, p); R = [pow(z0, k, p) for k in range(1, 16, 2)]; assert all(pow(r, 8, p) == p-1 for r in R)
print("prime", p, "| primitive 16th roots", len(set(R)))
N = 4; D = 16; bits = np.array(list(itertools.product([0, 1], repeat=N))); zz = 1-2*bits; pw = 1 << np.arange(N)[::-1]
pr = lambda q: [(a, (a+1) % N) for a in range(q, N, 2)]
mm = lambda A, B: np.matmul(A, B) % p
def kron(ops):
    o = np.ones((1, 1), np.int64)
    for a in ops: o = np.kron(o, a) % p
    return o
def cx(c, t): b = bits.copy(); b[:, t] ^= b[:, c]; M = np.zeros((D, D), np.int64); M[b@pw, np.arange(D)] = 1; return M
def build(r, q):                                              # 2^8 U for all (k1,...,k5), theta = k pi/4
    pwr = lambda e: pow(r, e % 16, p); C = lambda k: (pwr(k)+pwr(-k)) % p; S = lambda k: pwr(12)*(pwr(k)-pwr(-k)) % p
    ry = lambda k: np.array([[C(k), -S(k) % p], [S(k), C(k)]], np.int64); mi = pwr(12); rx = lambda k: np.array([[C(k), mi*S(k) % p], [mi*S(k) % p, C(k)]], np.int64); rz = lambda k: np.array([[pwr(-k), 0], [0, pwr(k)]], np.int64); I = np.eye(2, dtype=np.int64)
    P1, P2 = pr(q), pr(1-q); C1 = C2 = np.eye(D, dtype=np.int64)
    for a, b in P1: C1 = mm(cx(a, b), C1)
    for a, b in P2: C2 = mm(cx(b, a), C2)
    A = np.array([[kron([ry(k1) if w in [x for x, _ in P1] else ry(k2) for w in range(N)]) for k2 in range(8)] for k1 in range(8)])
    B = np.array([kron([rz(k) if w in [y for _, y in P1] else I for w in range(N)]) for k in range(8)]); E = np.array([kron([ry(k) if w in [x for x, _ in P2] else I for w in range(N)]) for k in range(8)]); F = np.array([kron([rx(k) if w in [y for _, y in P2] else I for w in range(N)]) for k in range(8)])
    T = mm(mm(F, C2)[:, None], E[None]); T = mm(T[:, :, None], mm(B, C1)[None, None])               # k5,k4,k3
    return mm(T[None, None], A[:, :, None, None, None])                                             # k1,k2,k5,k4,k3
t = time.time(); PASS = []; MONO = []
for q in (0, 1):
    a = [x for x, _ in pr(q)]; b = [y for _, y in pr(q)]
    f = np.stack([zz[:, a].sum(1), zz[:, b].sum(1), (zz[:, a]*zz[:, b]).sum(1), zz.sum(1), (zz*(-1)**np.arange(N)).sum(1), (zz*np.roll(zz, -1, 1)).sum(1)], 1); inv = np.unique(f, axis=0, return_inverse=True)[1].ravel()
    ok = np.ones((8,)*5, bool); nz = np.zeros((8,)*5+(D, D), bool); U = {r: build(r, q) for r in R}; off = ~np.eye(D, dtype=bool)
    for r in R:
        V, W = U[r], U[pow(r, p-2, p)]; nz |= V != 0
        for s in range(inv.max()+1): G = np.matmul(np.swapaxes(W[..., inv == s, :], -1, -2), V[..., inv == s, :]) % p; ok &= ~(G[..., off] != 0).any(-1)
    mono = (nz.sum(-2) == 1).all(-1); PASS.append(ok); MONO.append(mono); print(f"view {q}: bins {inv.max()+1} | exact passes {ok.sum()} of {ok.size} | monomial {mono.sum()} | passes that are monomial {(ok & mono).sum()}")
k1, k2, k5, k4, k3 = np.indices((8,)*5); m4 = lambda k: k % 4 == 0; h = lambda k: k % 4 == 2; fam1 = m4(k1) & m4(k2) & m4(k4) & m4(k5); fam2 = h(k2) & h(k4) & m4(k1) & m4(k3) & m4(k5)
print("both views:", (PASS[0] & PASS[1]).sum(), "| family 1:", fam1.sum(), "| family 2:", fam2.sum(), "| exact pass set equals the two families:", all(np.array_equal(P, fam1 | fam2) for P in PASS), "| monomial set equals the pass set:", all(np.array_equal(P, M) for P, M in zip(PASS, MONO)), "| %.0f s" % (time.time()-t))
