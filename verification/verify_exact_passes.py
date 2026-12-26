"""Exact classification of the settings that pass Proposition 1, by symbolic Pauli propagation.

If every bin effect E_s is diagonal, then U^dag F U is diagonal for every feature F, because F = sum_s f(s) Pi_s.
We propagate the two pair sums A = sum_a Z_a and B = sum_b Z_b exactly, with the angles as symbols, and list all
off-diagonal Pauli coefficients. Coefficients are integer polynomials in c_k = cos(theta_k), s_k = sin(theta_k)."""
import itertools, collections, sys
import numpy as np
P = {("X", "Y"): (1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "X"): (1j, "Y"), ("Y", "X"): (-1j, "Z"), ("Z", "Y"): (-1j, "X"), ("X", "Z"): (-1j, "Y")}
def pmul(a, b):
    if a == "I": return 1, b
    if b == "I": return 1, a
    if a == b: return 1, "I"
    return P[a, b]
def add(D, k, m, v):
    D[k][m] += v
    if D[k][m] == 0: del D[k][m]
def rot(O, ax, q, var):                          # R^dag O R, R = exp(-i theta ax/2): anticommuting Q -> cos Q + i sin (ax Q)
    N = collections.defaultdict(lambda: collections.defaultdict(int))
    for k, poly in O.items():
        if k[q] in ("I", ax):
            for m, v in poly.items(): add(N, k, m, v)
        else:
            f, r = pmul(ax, k[q]); g = 1j*f; assert g.imag == 0; g = int(g.real); k2 = k[:q] + r + k[q+1:]
            for m, v in poly.items(): add(N, k, tuple(sorted(m + ("c%d" % var,))), v); add(N, k2, tuple(sorted(m + ("s%d" % var,))), g*v)
    return {k: v for k, v in N.items() if v}
CN = {}                                          # CNOT^dag (Pc Pt) CNOT computed from matrices, sign included
M = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}; cx = np.eye(4)[[0, 1, 3, 2]]
for a, b in itertools.product("IXYZ", repeat=2):
    T = cx @ np.kron(M[a], M[b]) @ cx
    for c, d in itertools.product("IXYZ", repeat=2):
        t = np.trace(np.kron(M[c], M[d]) @ T).real/4
        if abs(t) > .5: CN[a, b] = (c, d, int(round(t)))
def cnot(O, c, t):
    N = collections.defaultdict(lambda: collections.defaultdict(int))
    for k, poly in O.items():
        a, b, s = CN[k[c], k[t]]; k2 = list(k); k2[c], k2[t] = a, b
        for m, v in poly.items(): add(N, "".join(k2), m, s*v)
    return {k: v for k, v in N.items() if v}
pairs = lambda N, q: [(a, (a+1) % N) for a in range(q, N, 2)]
def m2_gates(N, q):                              # time order, exactly as in Section II-B
    g = []
    for a, b in pairs(N, q): g += [("Y", a, 1), ("Y", b, 2), ("cx", a, b), ("Z", b, 3)]
    for a, b in pairs(N, 1-q): g += [("Y", a, 4), ("cx", b, a), ("X", b, 5), ("Z", a, 6)]
    return g
def qr_gates(N, q):
    g = []
    for k in range(N-1):
        a, b = (k, k+1) if q == 0 else (N-1-k, N-2-k); g += [("Y", a, 1), ("cx", a, b), ("cx", b, a)]
    return g
def evolve(O, gates):
    for g in reversed(gates): O = cnot(O, g[1], g[2]) if g[0] == "cx" else rot(O, g[0], g[1], g[2])
    return O
Z = lambda N, S: {"".join("Z" if i == j else "I" for j in range(N)): {(): 1} for i in S}
show = lambda poly: " + ".join(("" if v == 1 else "-" if v == -1 else str(v)+" ") + ("1" if not m else " ".join(m)) for m, v in sorted(poly.items())).replace("+ -", "- ")
offd = lambda O: {k: v for k, v in O.items() if set(k) & {"X", "Y"}}
if __name__ == "__main__":
    print("M2: distinct off-diagonal coefficients (up to sign) of the evolved pair sums")
    ref = None
    for N in (4, 6, 8, 10, 12):
        for q in (0, 1):
            A = offd(evolve(Z(N, [a for a, _ in pairs(N, q)]), m2_gates(N, q))); B = offd(evolve(Z(N, [b for _, b in pairs(N, q)]), m2_gates(N, q)))
            fa = sorted({tuple(sorted((m, abs(v)) for m, v in p.items())) for p in A.values()}); fb = sorted({tuple(sorted((m, abs(v)) for m, v in p.items())) for p in B.values()}); f = (fa, fb)
            if ref is None:
                ref = f; print("  N=4, first-qubit sum A: strings", len(A)); [print("     ", k, "->", show(v)) for k, v in sorted(A.items())]; print("  N=4, second-qubit sum B: strings", len(B)); [print("     ", k, "->", show(v)) for k, v in sorted(B.items())]
            print("  N=%d view %d: off-diagonal strings A %d, B %d, coefficient set equal to N=4: %s, every coefficient a single monomial: %s" % (N, q, len(A), len(B), f == ref, all(len(p) == 1 for p in [*A.values(), *B.values()])))
    print("\nQRNN: images of the single-qubit Z operators")
    for N in (4, 6, 8):
        for q in (0, 1):
            tr = [i for i in range(N) if offd(evolve(Z(N, [i]), qr_gates(N, q)))]; O = evolve(Z(N, [tr[0]]), qr_gates(N, q)); print("  N=%d view %d: qubits with an off-diagonal image: %s | images of the others: %s" % (N, q, tr, sorted({k for i in range(N) if i not in tr for k in evolve(Z(N, [i]), qr_gates(N, q))})))
            th = np.linspace(0, 2*np.pi, 100001); w = np.zeros_like(th)
            for p in offd(O).values(): w = np.maximum(w, np.abs(sum(v*np.prod([np.cos(th) if x[0] == "c" else np.sin(th) for x in m], 0) if m else v for m, v in p.items())))
            z = th[w < 1e-9]; print("     largest off-diagonal coefficient vanishes only at theta/pi =", np.round(z/np.pi, 6), "| lower bound max|coef|/|sin(theta)| over the grid: %.4f" % np.min(w[np.abs(np.sin(th)) > 1e-9]/np.abs(np.sin(th[np.abs(np.sin(th)) > 1e-9]))))
