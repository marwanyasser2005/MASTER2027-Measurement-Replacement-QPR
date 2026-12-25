"""Readout-noise certificate, Eq. (5), beyond zero angles (N=4, bit flip r per qubit)."""
import itertools
import numpy as np
from m2_audit import *
from m2_scan import layers, offmax
def flip(r, n):
    R = np.eye(1)
    for _ in range(n): R = np.kron(R, [[1-r, r], [r, 1-r]])
    return R
g = np.arange(8) * np.pi / 4
def passes():
    for t3 in range(8):
        for t in itertools.product((0, 4), repeat=4): yield g[[t[0], t[1], t3, t[2], t[3]]]
    for t in itertools.product((2, 6), (2, 6), (0, 4), (0, 4), (0, 4)): yield g[[t[2], t[0], t[3], t[1], t[4]]]
for N in (4, 6):
    US = [layers(N, q) for q in (0, 1)]; INV = [feature_bins(N, q) for q in (0, 1)]
    C = [np.eye(i.max() + 1)[i].T for i in INV]
    for r in (.005, .01, .02, .05):
        R = flip(r, N); Ri = np.linalg.inv(R); a = []; b = []
        for k, p in enumerate(passes()):
            m = [(C[q] @ R @ np.abs(US[q](p))**2 @ Ri).min() for q in (0, 1)]
            (a if k < 128 else b).append(m)
        print("N=%d r=%.3f min K: theta-in-piZ family [%.5f, %.5f]  pi/2 family [%.5f, %.5f]" % (N, r, np.min(a), np.max(a), np.min(b), np.max(b)))
N = 4; US = [layers(N, q) for q in (0, 1)]; INV = [feature_bins(N, q) for q in (0, 1)]; C = [np.eye(i.max()+1)[i].T for i in INV]
rng = np.random.default_rng(1); G = C[0] @ flip(.02, N), C[1] @ flip(.02, N); o = []
for p in rng.uniform(0, 2*np.pi, (4000, 5)):
    v = []
    for q in (0, 1):
        U = US[q](p); t = 0
        for w in G[q]:
            E = (U.conj().T * w) @ U; t += np.abs(np.linalg.eigvalsh(E - np.diag(np.diag(E)))).max()
        v.append(t / 2)
    o.append(min(v))
print("random settings, r=0.02: min noisy residual %.3f, median %.3f" % (min(o), np.median(o)))
