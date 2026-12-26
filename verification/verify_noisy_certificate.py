"""Eq. (5) without dense 2^N x 2^N matrices. For monomial circuits with independent bit flips and Pauli faults every channel is a
product of small classical maps, so each row K(s|.) = c_s R Ch R^-1 is obtained by local operations on a vector of length 2^N."""
import numpy as np, itertools, time
def bits(N): return (np.arange(2**N)[:, None] >> np.arange(N-1, -1, -1)) & 1
pairs = lambda N, q: [(a, (a+1) % N) for a in range(q, N, 2)]
def binsof(N, q):
    z = 1-2*bits(N); a, b = map(list, zip(*pairs(N, q))); f = np.stack([z[:, a].sum(1), z[:, b].sum(1), (z[:, a]*z[:, b]).sum(1), z.sum(1), (z*(-1)**np.arange(N)).sum(1), (z*np.roll(z, -1, 1)).sum(1)], 1)
    u, i = np.unique(f, axis=0, return_inverse=True); return u, i.ravel()
def loc(V, m, w, N): T = V.reshape(len(V), 2**w, 2, -1); return np.einsum("xibj,ba->xiaj", T, m).reshape(len(V), -1)      # row vectors times a one-qubit matrix
def cnidx(N, c, t): i = np.arange(2**N); return i ^ (((i >> (N-1-c)) & 1) << (N-1-t))
def fault(V, a, b, p, N):
    i = np.arange(2**N); A, B = 1 << (N-1-a), 1 << (N-1-b); return (1-p+3*p/15)*V + 4*p/15*(V[:, i ^ A]+V[:, i ^ B]+V[:, i ^ A ^ B])
def K(N, q, r, p, fam=1):
    """fam 1: zero angles. fam 2: theta2 = theta4 = pi/2, i.e. outcome b = z_b xor z_{b+1} xor 1 (gate faults not modelled)."""
    u, inv = binsof(N, q); C = np.zeros((len(u), 2**N)); C[inv, np.arange(2**N)] = 1; F = np.array([[1-r, r], [r, 1-r]]); Fi = np.linalg.inv(F); V = C
    for w in range(N): V = loc(V, F, w, N)
    if fam == 1:
        for a, b in reversed(pairs(N, 1-q)): V = fault(V, b, a, p, N)[:, cnidx(N, b, a)]
        for a, b in reversed(pairs(N, q)): V = fault(V, a, b, p, N)[:, cnidx(N, a, b)]
    else:
        assert p == 0; B = bits(N); Y = B.copy()
        for _, b in pairs(N, q): Y[:, b] = B[:, b] ^ B[:, (b+1) % N] ^ 1
        V = V[:, Y@(1 << np.arange(N)[::-1])]
    for w in range(N): V = loc(V, Fi, w, N)
    return u, V
def dense(N, q, r):                                              # reference for small N
    P = np.eye(2**N)
    for a, b in pairs(N, q): P = np.eye(2**N)[:, cnidx(N, a, b)] @ P
    for a, b in pairs(N, 1-q): P = np.eye(2**N)[:, cnidx(N, b, a)] @ P
    R = np.eye(1)
    for _ in range(N): R = np.kron(R, [[1-r, r], [r, 1-r]])
    u, inv = binsof(N, q); C = np.zeros((len(u), 2**N)); C[inv, np.arange(2**N)] = 1; return C@R@P@np.linalg.inv(R)
print("agreement with dense matrices, N=4,6,8:", max(np.abs(dense(N, q, .02)-K(N, q, .02, 0.)[1]).max() for N in (4, 6, 8) for q in (0, 1)))
print("\nReadout noise only (p=0). Smallest entry of K; stochastic feasibility needs >= 0. 'mean' is the largest |sum_s g(s)K(s|z)| for g = mean second-qubit Z; a stochastic K cannot exceed 1")
print(" N view bins |" + "".join("   r=%.3f min K, mean (theory)   |" % r for r in (.005, .01, .02, .05)))
for fam in (1, 2):
    print(" family", fam)
    for N in (4, 6, 8, 10, 12):
        for q in (0, 1):
            o = []
            for r in (.005, .01, .02, .05): u, V = K(N, q, r, 0., fam); m = np.abs((u[:, 1]/(N/2))@V).max(); assert np.allclose(V.sum(0), 1); o.append("%+.5f  %.5f (%.5f)" % (V.min(), m, (1-2*r)**(-2 if fam == 1 else -1)))
            print("%3d  %d  %4d | " % (N, q, len(u)) + " | ".join(o))
print("\nConditions of Fig. 2(d): N=12, readout 0.02, shared preparation flips 0.01 (they cancel), CNOT Pauli faults p")
for N in (4, 8, 12):
    for p in (0., .005, .01, .02, .05):
        o = []
        for q in (0, 1): u, V = K(N, q, .02, p); o.append("view %d min K %+.5f, negative entries %d of %d, mean %.4f (theory %.4f)" % (q, V.min(), (V < -1e-12).sum(), V.size, np.abs((u[:, 1]/(N/2))@V).max(), (1-16*p/15)**3/.96**2))
        print("N=%d p=%.3f | " % (N, p) + " | ".join(o))
print("\nSmallest gate-fault rate at which K becomes nonnegative (N=12 and smaller, readout 0.02)")
for N in (4, 6, 8, 10, 12):
    lo, hi = 0., .9
    if K(N, 0, .02, hi)[1].min() < -1e-12: print(N, "still infeasible at", hi); continue
    for _ in range(18):
        mid = (lo+hi)/2; bad = min(K(N, q, .02, mid)[1].min() for q in ((0,) if N > 8 else (0, 1))) < -1e-12; lo, hi = (mid, hi) if bad else (lo, mid)
    print("N=%d: feasible from p = %.4f" % (N, hi))
