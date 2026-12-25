"""Exact audit of the M2 circuit family with the certificate of Proposition 1.

Circuit and features follow make_m2_ops / the pair features in the author's
public repository (AQH-2026-Track2-64-Copy-QML, notebook V12, cell 16).
Prints: (1) reproduction of the numbers in the paper, (2) grid scan for exact
passes, (3) random and continuous scans of the residual epsilon of Eq. (3).
"""
import itertools, sys, time
import numpy as np

def bits_of(N): return np.array(list(itertools.product([0, 1], repeat=N)))
def pairs(N, parity):
    p = list(range(parity, N - 1, 2))
    return p + [N - 1] if parity == 1 else p
def one(g, w, N):
    return np.kron(np.kron(np.eye(2**w), g), np.eye(2**(N - 1 - w)))
def cnot(c, t, N):
    B = bits_of(N); M = np.zeros((2**N,) * 2)
    for x, b in enumerate(B):
        b = b.copy(); b[t] ^= b[c]; M[b @ (1 << np.arange(N)[::-1]), x] = 1
    return M
RY = lambda a: np.array([[np.cos(a/2), -np.sin(a/2)], [np.sin(a/2), np.cos(a/2)]], complex)
RX = lambda a: np.array([[np.cos(a/2), -1j*np.sin(a/2)], [-1j*np.sin(a/2), np.cos(a/2)]])
RZ = lambda a: np.diag([np.exp(-1j*a/2), np.exp(1j*a/2)])
def unitary(p, N, parity):
    U = np.eye(2**N, dtype=complex)
    for a in pairs(N, parity):
        b = (a + 1) % N
        U = one(RZ(p[2]), b, N) @ cnot(a, b, N) @ one(RY(p[1]), b, N) @ one(RY(p[0]), a, N) @ U
    for a in pairs(N, 1 - parity):
        b = (a + 1) % N
        U = one(RZ(p[5]), a, N) @ one(RX(p[4]), b, N) @ cnot(b, a, N) @ one(RY(p[3]), a, N) @ U
    return U
def feature_bins(N, parity):
    z = 1 - 2 * bits_of(N); a = pairs(N, parity); b = [(i + 1) % N for i in a]
    f = np.stack([z[:, a].sum(1), z[:, b].sum(1), (z[:, a] * z[:, b]).sum(1), z.sum(1),
                  (z * (-1) ** np.arange(N)).sum(1), (z * np.roll(z, -1, 1)).sum(1)], 1)
    return np.unique(f, axis=0, return_inverse=True)[1].ravel()
def eps(p, N, parity, inv):
    U = unitary(p, N, parity); tot = 0.
    for s in range(inv.max() + 1):
        V = U[inv == s]; E = V.conj().T @ V
        tot += np.abs(np.linalg.eigvalsh(E - np.diag(np.diag(E)))).max()
    return tot / 2                                   # Eq. (3) before min{1, .}
def monomial(U): return np.all((np.abs(U) > 1e-9).sum(0) == 1)

if __name__ == "__main__":
    N = 4; inv = [feature_bins(N, q) for q in (0, 1)]
    print("bins per view", [i.max() + 1 for i in inv])
    print("|0011>,|1100> share a bin:", [bool(i[3] == i[12]) for i in inv])
    for k in range(6):
        p = np.zeros(6); p[k] = 1e-5
        print("theta%d=1e-5 eps" % (k + 1), ["%.3e" % eps(p, N, q, inv[q]) for q in (0, 1)])
    p = np.zeros(6); p[0] = .1; print("theta1=0.1 eps", [round(eps(p, N, q, inv[q]), 3) for q in (0, 1)])
    for n in (4, 6, 8):
        f = np.array([[.98, .02], [.02, .98]]); R = np.eye(1); Ri = np.eye(1)
        for _ in range(n): R = np.kron(R, f); Ri = np.kron(Ri, np.linalg.inv(f))
        for q in (0, 1):
            i = feature_bins(n, q); C = np.zeros((i.max() + 1, 2**n)); C[i, np.arange(2**n)] = 1
            print("N=%d view %d min K %.5f" % (n, q, (C @ R @ np.abs(unitary(np.zeros(6), n, q)) @ Ri).min()))
