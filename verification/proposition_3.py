"""Proposition 3 and its scope: readout flips, shared preparation flips, ideal gates, and what changes with gate faults.
Usage: python verification/proposition_3.py REPO"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"          # small matrices, one thread is fastest
import itertools, os, sys, time
import numpy as np
from fractions import Fraction as Fr
sys.argv[1:] = [sys.argv[1]]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import proposition_2 as P2                      # circuit definitions, checked there against the study code
from proposition_2 import pairs, m2, qrnn, dense, F6
T0 = time.time(); PI = np.pi; rng = np.random.default_rng(1)
bits = lambda N: (np.arange(2**N)[:, None] >> np.arange(N - 1, -1, -1)) & 1
def kron(m, N): o = np.eye(1); [o := np.kron(o, m) for _ in range(N)]; return o
flip = lambda r, N: kron(np.array([[1 - r, r], [r, 1 - r]]), N)
def binned(N, q): return np.unique(F6(N, q).round(9), axis=0, return_inverse=True)[1].ravel()
def g_of(N, q): return (1 - 2 * bits(N))[:, [b for _, b in pairs(N, q)]].mean(1)                      # feature g: mean Z of the second pair qubits
print("== 1. Readout flips scale a product of w operators Z by lambda^w, lambda = 1 - 2r (exact fractions, N = 4)")
r = Fr(1, 50); W = [[1]]
for _ in range(4): W = [[a * b for a in ra for b in rb] for ra in W for rb in ((1 - r, r), (r, 1 - r))]
for k in range(16): z = [(-1) ** bin(k & y).count("1") for y in range(16)]; assert all(sum(W[y][x] * z[y] for y in range(16)) == (1 - 2 * r) ** bin(k).count("1") * z[x] for x in range(16))
print("holds for all 16 products, so the map on diagonal operators is invertible for r != 1/2")
print("== 2. Passing settings: the only candidate K, and h(z) = sum_s g(s) K(s|z)"); w3 = []
def candidate(U, N, q, r, prep=0.):
    A = flip(r, N) @ flip(prep, N); Q = flip(r, N) @ np.abs(U)**2 @ flip(prep, N); inv = binned(N, q); C = np.zeros((inv.max() + 1, 2**N)); C[inv, np.arange(2**N)] = 1; g = np.zeros(inv.max() + 1); g[inv] = g_of(N, q)
    K = C @ Q @ np.linalg.inv(A); assert np.allclose(K.sum(0), 1); return K, g @ K
for N in (4, 6, 8):
    for q in (0, 1):
        for r in (.005, .02, .1, .3, .45):
            l = 1 - 2 * r; k = rng.integers(-2, 3, 5) * PI; a = k.copy(); a[2] = rng.uniform(-3, 3); b = k.copy(); b[[1, 3]] += PI/2
            for th, w in ((a, 3), (b, 2)):
                K, h = candidate(dense(m2(N, q), N, th), N, q, r); assert abs(abs(h[0]) - l ** (1 - w)) < 1e-9 * l ** (1 - w) and K.min() < 0; w3.append(abs(h[0]))
            for t in (0, 1, 2, -1):                               # QRNN at t*pi. Basis input: all bits 0, except the first scanned qubit if cos(theta) = -1
                K, h = candidate(dense(qrnn(N, q), N, [t * PI] * 5), N, q, r); x = 0 if t % 2 == 0 else 1 << (N - 1 if q == 0 else 0); e = 1 + 2 / N * (l ** (1 - N) - 1); assert abs(h[x] - e) < 1e-8 * e and e > 1 and K.min() < 0
print("M2 families (a), (b): |h(0...0)| = lambda^(1-w) with w = 3, 2. QRNN: h = 1 + (2/N)(lambda^(1-N) - 1) at the stated basis input. All > 1, min K < 0. N = 4, 6, 8, both views, r from 0.005 to 0.45")
for r in (.005, .01, .02, .05): l = 1 - 2 * r; print(f"   r={r:<5} (a) {l**-2:.4f}  (b) {1/l:.4f}  QRNN N=4 {1+.5*(l**-3-1):.4f}  N=8 {1+.25*(l**-7-1):.4f}  N=12 {1+(l**-11-1)/6:.4f}")
print("== 3. Settings that do not pass: noisy effects stay nondiagonal"); low = 9
for N in (4, 6):
    for q in (0, 1):
        for _ in range(60):
            th = rng.uniform(-3, 3, 5) if _ % 2 else rng.integers(-2, 3, 5) * PI + np.eye(5)[rng.choice([0, 1, 3, 4])] * rng.choice([.02, -.05])
            for c in (m2(N, q), qrnn(N, q)):
                if c == qrnn(N, q) and abs(np.sin(th[0])) < 1e-9: continue
                U = dense(c, N, th); z = 1 - 2 * bits(N); o = []
                for S in ([a for a, _ in pairs(N, q)], [b for _, b in pairs(N, q)]): O = U.conj().T @ np.diag(flip(.02, N) @ z[:, S].mean(1)) @ U; I = U.conj().T @ np.diag(z[:, S].mean(1)) @ U; assert np.allclose(O, .96 * I); o.append(np.abs(O - np.diag(np.diag(O))).max())
                low = min(low, max(o))
print(f"noisy pair means equal lambda times the ideal ones, largest off-diagonal entry never below {low:.4f} in the sample (0.02 rad outside the families or random)")
print("== 4. Shared preparation flips change nothing"); d = 0
for N in (4, 6):
    for q in (0, 1):
        for th in (np.zeros(5), np.array([0, PI/2, 0, PI/2, 0])): U = dense(m2(N, q), N, th); d = max(d, np.abs(candidate(U, N, q, .02)[0] - candidate(U, N, q, .02, .01)[0]).max())
def prep(O, N, p):                                                # dual of independent X faults with probability p on every qubit
    for w in range(N): i = np.arange(2**N) ^ (1 << (N - 1 - w)); O = (1 - p) * O + p * O[np.ix_(i, i)]
    return O
ev = []
for k in range(16):
    for x in range(16):
        P = np.zeros((16, 16)); i = np.arange(16); P[i ^ x, i] = [(-1) ** bin(k & j).count("1") for j in i]; ev.append((prep(P, 4, .01) * P).sum() / 16 - .98 ** bin(k).count("1"))
print(f"K with and without preparation flips differs by at most {d:.1e} | the preparation map scales each of the 256 Pauli strings (N = 4) by (1-2p)^(number of Y and Z), error {np.abs(ev).max():.1e}, so it is invertible for p != 1/2")
print("== 5. Gate faults: outside Proposition 3")
anti = lambda s, t: sum(a != "I" and b != "I" and a != b for a, b in zip(s, t)) % 2; L2 = ["".join(p) for p in itertools.product("IXYZ", repeat=2)][1:]; assert {sum(anti(s, t) for t in L2) for s in L2} == {8}
print("each nonidentity two-qubit Pauli string anticommutes with 8 and commutes with 7 of the 15 fault operators: factor f = 1 - p + p(7-8)/15 = 1 - 16p/15")
def wht(v):
    v = v.astype(float).copy(); n = len(v); h = 1
    while h < n: v = v.reshape(-1, 2, h); v = np.stack([v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]], 1).reshape(-1); h *= 2
    return v
def kmin(N, q, r, p):                                             # zero-angle M2 by characteristic functions: s given z depends on y + L z with quasi-weights
    f = 1 - 16 * p / 15; S = np.arange(2**N); b = lambda v, w: (v >> (N - 1 - w)) & 1; T = S.copy(); m = np.zeros(2**N, int)
    for a, c in reversed([(a, c) for a, c in pairs(N, q)] + [(c, a) for a, c in pairs(N, 1 - q)]): m += (b(T, a) | b(T, c)); T = T ^ (b(T, c) << (N - 1 - a))
    pc = np.array([bin(x).count("1") for x in range(2**N)]); chi = (1 - 2 * r) ** (pc[S] - pc[T]).astype(float) * f ** m; X = S.copy()
    for a, c in pairs(N, q): X = X ^ (b(X, a) << (N - 1 - c))
    for a, c in pairs(N, 1 - q): X = X ^ (b(X, c) << (N - 1 - a))
    inv = binned(N, q); lo = 9
    for s in range(inv.max() + 1): lo = min(lo, wht(chi * wht((inv == s) * 1.)).min() / 2**N)          # columns are indexed by L z, a permutation of z
    return lo
for N in (4, 6, 8): K, _ = candidate(dense(m2(N, 0), N, np.zeros(5)), N, 0, .02); assert abs(K.min() - kmin(N, 0, .02, 0)) < 1e-10
print("smallest entry of K at N = 12, r = 0.02:", {p: round(kmin(12, 0, .02, p), 4) for p in (0, .005, .01, .02, .05, .068, .069, .08)})
def thr(N, q, r):
    a, b = 0., 15 / 16
    for _ in range(26): c = (a + b) / 2; a, b = (a, c) if kmin(N, q, r, c) >= -1e-13 else (c, b)
    return b
lam = .96; print("analytic lower bound of the threshold for every N, r = 0.02: p >= (15/16)(1 - lambda^(2/3)) = %.4f" % (15 / 16 * (1 - lam ** (2 / 3))))
TH = {(N, q): thr(N, q, .02) for N, q in ((4, 0), (4, 1), (6, 0), (6, 1), (8, 0), (8, 1), (10, 0), (10, 1), (12, 0))}; print("threshold p* in percent, r = 0.02, (N, view):", {k: round(100 * v, 4) for k, v in TH.items()}); assert all(15 / 16 * (1 - lam ** (2 / 3)) < v < .0686 for v in TH.values())
print("== 6. Feasibility is monotone in p: K_(p') = K_p D with a stochastic D"); f = lambda p: 1 - 16 * p / 15
def faulty(N, q, p):                                              # outcome channel of zero-angle M2 with gate faults, as an explicit stochastic matrix
    T = np.eye(2**N); x = np.arange(2**N); b = lambda w: (x >> (N - 1 - w)) & 1
    for c, t in [(a, c) for a, c in pairs(N, q)] + [(c, a) for a, c in pairs(N, 1 - q)]:
        G = np.zeros((2**N,) * 2); G[x ^ (b(c) << (N - 1 - t)), x] = 1; mc, mt = 1 << (N - 1 - c), 1 << (N - 1 - t); I = lambda m: np.eye(2**N)[x ^ m]; T = ((1 - p + 3 * p / 15) * I(0) + 4 * p / 15 * (I(mc) + I(mt) + I(mc | mt))) @ G @ T
    return T
for N, p, p2 in ((4, .02, .05), (6, .07, .12)):
    d = 15 / 16 * (1 - f(p2) / f(p)); L = faulty(N, 0, 0.); E = np.linalg.inv(L) @ faulty(N, 0, d); inv = binned(N, 0); C = np.zeros((inv.max() + 1, 2**N)); C[inv, np.arange(2**N)] = 1; A = flip(.02, N); Kp = lambda v: C @ A @ faulty(N, 0, v) @ np.linalg.inv(A)
    assert E.min() > -1e-14 and np.allclose(E.sum(0), 1) and np.allclose(faulty(N, 0, p2), faulty(N, 0, p) @ E) and np.allclose(Kp(p2), Kp(p) @ E); print(f"N={N}: p={p} -> p'={p2} equals extra input flips with a stochastic D | min K {Kp(p).min():+.4f} -> {Kp(p2).min():+.4f}")
print(f"all checks passed, {time.time()-T0:.0f} s")
